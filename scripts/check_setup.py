"""Smoke test for the synthesis toolchain.

Synthesizes a short phrase with numpy/scipy, writes and re-reads it with
soundfile, writes the same phrase as MIDI with mido, renders that MIDI with
FluidSynth, and inspects the results with sox. Pass --play to also hear the
synthesized phrase through sounddevice.

    uv run scripts/check_setup.py [--play]
"""

import argparse
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import mido
import numpy as np
import scipy
import sounddevice as sd
import soundfile as sf
from scipy import signal

SR = 48_000
OUT = Path(__file__).resolve().parent.parent / "out"
SOUNDFONT = Path("/opt/homebrew/share/fluid-synth/sf2/VintageDreamsWaves-v2.sf2")

# (midi note, start beat, length in beats)
PHRASE = [(57, 0, 1), (60, 1, 1), (64, 2, 1), (69, 3, 1), (67, 4, 2), (64, 6, 2)]
BPM = 120


def midi_to_hz(note: int) -> float:
    return 440.0 * 2 ** ((note - 69) / 12)


def adsr(n: int, a=0.01, d=0.1, s=0.6, r=0.2) -> np.ndarray:
    a_n, d_n, r_n = int(a * SR), int(d * SR), int(r * SR)
    s_n = max(n - a_n - d_n - r_n, 0)
    return np.concatenate([
        np.linspace(0, 1, a_n, endpoint=False),
        np.linspace(1, s, d_n, endpoint=False),
        np.full(s_n, s),
        np.linspace(s, 0, r_n),
    ])[:n]


def saw_voice(freq: float, dur: float) -> np.ndarray:
    """Subtractive voice: band-limited-ish saw through a resonant lowpass."""
    t = np.arange(int(dur * SR)) / SR
    detune = [0.997, 1.0, 1.003]
    raw = sum(signal.sawtooth(2 * np.pi * freq * k * t) for k in detune) / len(detune)
    b, a = signal.butter(4, min(freq * 6, SR / 2 - 1), btype="low", fs=SR)
    return signal.lfilter(b, a, raw) * adsr(len(t))


def fm_bell(freq: float, dur: float) -> np.ndarray:
    """Two-operator FM with a decaying modulation index."""
    t = np.arange(int(dur * SR)) / SR
    index = 4.0 * np.exp(-t * 3)
    mod = np.sin(2 * np.pi * freq * 3.5 * t)
    return np.sin(2 * np.pi * freq * t + index * mod) * np.exp(-t * 2.5)


def render_phrase() -> np.ndarray:
    beat = 60 / BPM
    total = (max(s + l for _, s, l in PHRASE) + 1) * beat
    out = np.zeros((int(total * SR), 2))
    for note, start, length in PHRASE:
        f = midi_to_hz(note)
        dur = length * beat
        tone = 0.6 * saw_voice(f, dur) + 0.4 * fm_bell(f * 2, dur)
        i = int(start * beat * SR)
        pan = (note - 57) / 12  # spread notes left-to-right
        out[i:i + len(tone), 0] += tone * np.cos(pan * np.pi / 2)
        out[i:i + len(tone), 1] += tone * np.sin(pan * np.pi / 2)
    return 0.8 * out / np.max(np.abs(out))


def write_midi(path: Path) -> None:
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(BPM)))
    events = []
    for note, start, length in PHRASE:
        events.append((start * 480, "note_on", note))
        events.append(((start + length) * 480, "note_off", note))
    now = 0
    for tick, kind, note in sorted(events, key=lambda e: (e[0], e[1] == "note_on")):
        track.append(mido.Message(kind, note=note, velocity=90, time=tick - now))
        now = tick
    mid.save(path)


def step(name: str) -> None:
    print(f"\n== {name}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--play", action="store_true", help="play the synthesized phrase")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    ok = True

    step("versions")
    print(f"python {sys.version.split()[0]}, numpy {np.__version__}, scipy {scipy.__version__}")
    print(f"soundfile {sf.__version__} (libsndfile {sf.__libsndfile_version__})")
    print(f"sounddevice {sd.__version__} ({sd.get_portaudio_version()[1]})")
    print(f"mido {version('mido')}")

    step("synthesize + write/read WAV (numpy, scipy, soundfile)")
    audio = render_phrase()
    wav = OUT / "check_synth.wav"
    sf.write(wav, audio, SR, subtype="PCM_24")
    back, sr = sf.read(wav)
    err = np.max(np.abs(back - audio))
    print(f"wrote {wav.name}: {len(audio) / SR:.2f}s stereo @ {sr} Hz, round-trip max err {err:.2e}")
    ok &= sr == SR and back.shape == audio.shape and err < 1e-6

    step("audio devices (sounddevice / portaudio)")
    try:
        dev = sd.query_devices(kind="output")
        print(f"default output: {dev['name']} ({dev['max_output_channels']} ch)")
        if args.play:
            sd.play(audio, SR, blocking=True)
            print("played phrase")
    except sd.PortAudioError as e:
        print(f"no output device available: {e}")

    step("MIDI write + FluidSynth render (mido, fluid-synth)")
    mid_path = OUT / "check_phrase.mid"
    write_midi(mid_path)
    print(f"wrote {mid_path.name}: {mido.MidiFile(mid_path).length:.2f}s")
    fs_wav = OUT / "check_fluidsynth.wav"
    if shutil.which("fluidsynth") and SOUNDFONT.exists():
        subprocess.run(
            ["fluidsynth", "-ni", "-q", "-r", str(SR), "-F", str(fs_wav), str(SOUNDFONT), str(mid_path)],
            check=True,
        )
        info = sf.info(fs_wav)
        print(f"rendered {fs_wav.name}: {info.duration:.2f}s @ {info.samplerate} Hz")
        ok &= info.duration > 0
    else:
        print("fluidsynth or soundfont missing")
        ok = False

    step("inspect with sox")
    if shutil.which("sox"):
        for f in (wav, fs_wav):
            stats = subprocess.run(["sox", str(f), "-n", "stat"], capture_output=True, text=True).stderr
            peak = next(l for l in stats.splitlines() if l.startswith("Maximum amplitude"))
            print(f"{f.name}: {peak.split(':')[1].strip()} peak")
        spec = OUT / "check_synth_spectrogram.png"
        subprocess.run(["sox", str(wav), "-n", "spectrogram", "-o", str(spec)], check=True)
        print(f"wrote {spec.name}")
    else:
        print("sox missing")
        ok = False

    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
