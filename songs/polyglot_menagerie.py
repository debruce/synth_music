"""Polyglot Menagerie: a ~4 minute piece in the spirit of mid-80s
Fairlight-era electronic music (chopped 'vocal samples', funky synth bass,
gated drums, found-object percussion, animal calls). Every sound, including
the voices, is synthesized from scratch.

    uv run songs/polyglot_menagerie.py [--play]
"""

import argparse
import subprocess
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf

from synth_music import dsp
from synth_music import instruments as ins
from synth_music.dsp import SR, Mixer, fairlight

OUT = Path(__file__).resolve().parent.parent / "out"
NAME = "polyglot_menagerie"

BPM = 116
BEAT = 60 / BPM
BAR = 4 * BEAT
S16 = BEAT / 4
SWING = 0.10
N_BARS = 112
TAIL = 7.0

# chord name -> (bass root midi, pad voicing)
CHORDS = {
    "Dm": (38, [57, 62, 65, 69]),
    "Bb": (34, [58, 62, 65, 70]),
    "C": (36, [55, 60, 64, 67]),
    "Gm": (43, [55, 58, 62, 67]),
    "A": (33, [57, 61, 64, 69]),
    "Gm7": (43, [53, 58, 62, 67]),
    "Fmaj7": (41, [57, 60, 64, 65]),
}
PROG_A = ["Dm", "Dm", "Bb", "C", "Dm", "Dm", "Gm", "A"]
PROG_B = ["Gm7", "Gm7", "C", "C", "Fmaj7", "Fmaj7", "A", "A"]

# element -> list of [start, end) bar ranges
SECTIONS = {
    "pad": [(0, 96), (104, 112)],
    "arp": [(8, 48), (64, 110)],
    "hats": [(8, 48), (60, 108)],
    "drums": [(16, 48), (64, 108)],
    "bass": [(12, 48), (64, 108)],
    "bass_long": [(48, 64)],
    "perc": [(10, 56), (64, 108)],
    "hook": [(16, 32), (40, 48), (80, 96), (104, 112)],
    "lead": [(32, 48), (80, 96)],
    "chant": [(64, 80), (96, 104)],
    "speech": [(0, 10), (48, 58), (96, 104)],
    "animals": [(0, 16), (48, 60), (96, 112)],
}
BOOMS = [16, 64, 80, 96]
RISERS = [14, 46, 62, 78, 94]


def on(name: str, bar: int) -> bool:
    return any(a <= bar < b for a, b in SECTIONS[name])


def at(bar: float, step: float = 0.0) -> float:
    """Time in seconds of a 16th-note step within a bar, with swing."""
    swing = SWING * S16 if int(step) % 2 == 1 else 0.0
    return bar * BAR + step * S16 + swing


def chord(bar: int) -> str:
    return (PROG_B if 48 <= bar < 80 else PROG_A)[bar % 8]


# ------------------------------------------------------------ cached sounds

@lru_cache(maxsize=None)
def drum(name: str, variant: int, *args):
    return {"kick": ins.kick, "snare": ins.snare, "clap": ins.clap,
            "hat": lambda: ins.hat(False), "ohat": lambda: ins.hat(True),
            "tom": ins.tom, "clank": ins.clank}[name](*args)


@lru_cache(maxsize=None)
def sampled_voice(syls: str, midis: tuple, dur: float, shift=1.0, rate=14_000, **kw):
    """A formant voice run through the 'Fairlight' (8-bit, low rate)."""
    v = ins.voice(syls, list(midis), dur, formant_shift=shift, **kw)
    return fairlight(v, rate, 8)


def var() -> int:
    return int(dsp.rng().integers(4))


# ---------------------------------------------------------------- elements

def place_drums(mix: Mixer, bar: int):
    fill = bar % 8 == 7
    odd = bar % 2 == 1
    kicks = [0, 6, 8, 11, 14] if odd else [0, 6, 8]
    for s in kicks:
        mix.add(drum("kick", var()), at(bar, s), 0.55)
    for s in (4, 12):
        if fill and s == 12:
            continue
        mix.add(drum("snare", var()), at(bar, s), 0.45, 0.05, hall=0.05, gate=0.5)
        if odd and s == 12:
            mix.add(drum("clap", var()), at(bar, s), 0.35, -0.15, hall=0.15)
    if fill:
        for s, m in zip((12, 13, 14, 15), (52, 48, 45, 40)):
            mix.add(drum("tom", var(), m), at(bar, s), 0.4, 0.6 - (s - 12) * 0.4, gate=0.3)
    else:
        mix.add(drum("snare", var()), at(bar, 15), 0.1, 0.1, gate=0.2)  # ghost


def place_hats(mix: Mixer, bar: int, sparse=False):
    for s in range(16):
        if sparse and s % 2 == 0:
            continue
        if s in (2, 10):
            mix.add(drum("ohat", var()), at(bar, s), 0.45, 0.3, hall=0.1)
        else:
            vel = 0.75 if s % 4 == 2 else (0.5 if s % 2 else 0.35)
            mix.add(drum("hat", var()), at(bar, s), vel, 0.3)


CLANK_PAT = [(3, 79, 1.41), (7, 72, 2.76), (10, 84, 1.41), (13, 67, 3.5)]


def place_perc(mix: Mixer, bar: int):
    sparse = bar < 16 or 48 <= bar < 56
    for i, (s, m, ratio) in enumerate(CLANK_PAT):
        if sparse and i % 2:
            continue
        m2 = m + (5 if bar % 4 == 3 and i == 3 else 0)
        mix.add(drum("clank", 0, m2, ratio), at(bar, s), 0.3,
                -0.6 if i % 2 else 0.55, hall=0.25, delay=0.15)


BASS_PAT = [(0, 0, 3, 1.0), (3, 12, 1, 0.3), (4, 0, 1, 0.0), (6, 0, 2, 0.6),
            (8, 12, 1, 1.0), (9, 0, 1, 0.0), (10, 7, 2, 0.4), (12, 0, 1, 0.0),
            (13, 12, 1, 0.8), (14, 10, 1, 0.3), (15, 12, 1, 0.5)]


@lru_cache(maxsize=None)
def bass_note(midi, length, accent):
    return ins.bass(midi, length * S16 * 0.85, accent)


def place_bass(mix: Mixer, bar: int):
    root = CHORDS[chord(bar)][0]
    light = bar < 16
    for s, semi, ln, acc in BASS_PAT:
        if light and s not in (0, 6, 8, 10):
            continue
        mix.add(bass_note(root + semi, ln, acc), at(bar, s), 0.45)


def place_bass_long(mix: Mixer, bar: int):
    root = CHORDS[chord(bar)][0]
    mix.add(bass_note(root, 10, 0.2), at(bar, 0), 0.4)
    mix.add(bass_note(root + 12, 3, 0.5), at(bar, 11), 0.3)


def place_pads(mix: Mixer):
    bar = 0
    while bar < N_BARS:
        if not on("pad", bar):
            bar += 1
            continue
        name, span = chord(bar), 1
        while bar + span < N_BARS and on("pad", bar + span) and chord(bar + span) == name:
            span += 1
        bright = 0.7 if bar < 16 or 48 <= bar < 64 else 1.0
        dur = span * BAR + (2 * BAR if bar + span == N_BARS else 0)
        mix.add(ins.pad(CHORDS[name][1], dur, bright), at(bar), 0.7, hall=0.35)
        bar += span


ARP_SEQ = [0, 2, 1, 3, 2, 4, 3, 5, 4, 6, 5, 7, 6, 4, 3, 1]


@lru_cache(maxsize=None)
def arp_note(midi, bright):
    return ins.pluck(midi, S16 * 0.6, bright)


def place_arp(mix: Mixer, bar: int):
    notes = CHORDS[chord(bar)][1]
    tones = [n + 12 for n in notes] + [n + 24 for n in notes]
    bright = round(0.5 + 0.4 * np.sin(bar / 8 * np.pi), 1)
    fade = 1.0 if bar < 104 else (110 - bar) / 6
    sparse = bar < 12
    for s, idx in enumerate(ARP_SEQ):
        if sparse and s % 2:
            continue
        mix.add(arp_note(tones[idx], bright), at(bar, s), 0.2 * fade,
                0.35 if s % 2 else -0.35, hall=0.1, delay=0.35)


# hook: (step, syllable, chord-tone index into 2-octave tone list, length in 16ths)
HOOK_A = [(0, "ya", 7, 2), (3, "ya", 7, 1), (6, "o", 6, 2), (8, "ka", 4, 1),
          (9, "ka", 4, 1), (10, "ka", 4, 1), (11, "ni", 7, 3)]
HOOK_B = [(0, "wa", 7, 2), (2, "la", 6, 2), (4, "ki", 5, 3), (10, "ho", 6, 2),
          (12, "mi", 4, 4)]


def place_hook(mix: Mixer, bar: int):
    notes = CHORDS[chord(bar)][1]
    tones = [n + 12 for n in notes] + [n + 24 for n in notes]
    pattern = HOOK_A if bar % 2 == 0 else HOOK_B
    gain = 0.5 if bar < 104 else 0.5 * (112 - bar) / 8
    for s, syl, idx, ln in pattern:
        v = sampled_voice(syl, (tones[idx],), ln * S16 * 0.9, 1.1)
        mix.add(v, at(bar, s), gain, 0.15, hall=0.2, delay=0.18)
    if bar % 4 == 3:  # sampler stutter into the next phrase
        v = sampled_voice("ka-ni", (tones[4], tones[7]), S16 * 1.5, 1.1)
        mix.add(ins.stutter(v, S16 * 0.5, 3, S16), at(bar, 12), gain * 0.8, -0.3,
                hall=0.2, delay=0.25)


# (beat, length in beats, midi) over the 8-bar PROG_A cycle
LEAD = [(0, 1.5, 74), (1.5, 0.5, 72), (2, 1, 69), (3, 1, 72), (4, 3, 74), (7, 1, 76),
        (8, 1.5, 77), (9.5, 0.5, 76), (10, 1, 74), (11, 1, 70), (12, 2, 72), (14, 1, 76),
        (15, 1, 79), (16, 1.5, 77), (17.5, 0.5, 76), (18, 2, 74), (20, 1, 72), (21, 1, 74),
        (22, 2, 69), (24, 2, 70), (26, 1, 74), (27, 1, 79), (28, 3, 76), (31, 1, 73)]


def place_lead(mix: Mixer, start_bar: int, octave=0):
    prev = None
    for beat, ln, m in LEAD:
        m += octave
        mix.add(ins.lead(m, ln * BEAT * 0.95, prev), start_bar * BAR + beat * BEAT, 0.3,
                -0.1, hall=0.3, delay=0.22)
        prev = m


CHANT_CALL = "o-ma-ya"
CHANT_ANSWER = "he"


def place_chant(mix: Mixer, bar: int):
    notes = CHORDS[chord(bar)][1]
    if bar % 2 == 0:
        for k, m in enumerate(notes[:3]):
            v = sampled_voice(CHANT_CALL, (m - 12, m - 12, m - 10), BEAT * 0.9, 0.92,
                              rate=12_000, vibrato=0.08)
            mix.add(v, at(bar, 0), 0.3, -0.5 + 0.5 * k, hall=0.35)
    else:
        for k, m in enumerate(notes[1:3]):
            v = sampled_voice(CHANT_ANSWER, (m,), S16 * 2.5, 1.05, rate=12_000)
            mix.add(v, at(bar, 8), 0.35, 0.4 - 0.8 * k, hall=0.3, delay=0.3)
            mix.add(v, at(bar, 11), 0.25, -0.4 + 0.8 * k, hall=0.3)


SYL_POOL = ["ka", "ni", "wa", "so", "mi", "ta", "lo", "ve", "shi", "ma", "ru", "do",
            "ya", "be", "ko", "na", "zu", "pe", "ho", "li", "ga", "te", "yo", "ai", "ei"]


def speech_snippet() -> np.ndarray:
    """A few words of gibberish 'found radio' speech with natural intonation."""
    r = dsp.rng()
    k = int(r.integers(5, 11))
    syls = "-".join(r.choice(SYL_POOL, k))
    female = r.random() < 0.5
    base = 60 if female else 49
    contour = base + 4 * np.sin(np.linspace(0, 2.5, k)) - np.linspace(0, 4, k) + r.normal(0, 1, k)
    durs = r.uniform(0.09, 0.17, k)
    v = ins.voice(syls, contour, durs, vibrato=0.0, glide=0.06,
                  formant_shift=1.15 if female else 0.95, breath=0.12)
    v = dsp.butter(fairlight(v, 10_000, 8), [300, 3400], "band", 2)
    return v / (np.max(np.abs(v)) + 1e-9)


def place_speech(mix: Mixer, start: int, end: int, count: int):
    r = dsp.rng()
    for _ in range(count):
        t = at(r.uniform(start, end - 0.5))
        mix.add(speech_snippet(), t, 0.45, r.uniform(-0.8, 0.8), hall=0.3, delay=0.3)


def laugh() -> np.ndarray:
    k = 6
    return fairlight(ins.voice("-".join(["ha"] * k), np.linspace(70, 63, k), 0.1,
                               vibrato=0.0, breath=0.2), 12_000, 8)


def place_animals(mix: Mixer, start: int, end: int, count: int):
    r = dsp.rng()
    for _ in range(count):
        mix.add(ins.chirp(int(r.integers(88, 102)), int(r.integers(2, 6))),
                at(r.uniform(start, end)), 0.12, r.uniform(-0.9, 0.9), hall=0.5, delay=0.2)
    whoop = fairlight(ins.voice("u-a-u", [60, 74, 67], [0.15, 0.25, 0.2],
                                glide=0.12, vibrato=0.3), 12_000, 8)
    mix.add(whoop, at(r.uniform(start, end)), 0.25, r.uniform(-0.6, 0.6), hall=0.5, delay=0.3)


# -------------------------------------------------------------------- song

def build() -> np.ndarray:
    dsp.seed(1984)
    mix = Mixer(N_BARS * BAR + TAIL)

    place_pads(mix)
    for bar in range(N_BARS):
        if on("drums", bar):
            place_drums(mix, bar)
        if on("hats", bar):
            place_hats(mix, bar, sparse=bar < 16 or 60 <= bar < 64)
        if on("perc", bar):
            place_perc(mix, bar)
        if on("bass", bar):
            place_bass(mix, bar)
        if on("bass_long", bar):
            place_bass_long(mix, bar)
        if on("arp", bar):
            place_arp(mix, bar)
        if on("hook", bar):
            place_hook(mix, bar)
        if on("chant", bar):
            place_chant(mix, bar)
    for a, b in SECTIONS["lead"]:
        for start in range(a, b, 8):
            place_lead(mix, start, 12 if start >= 88 else 0)
    for a, b in SECTIONS["speech"]:
        place_speech(mix, a, b, count=(b - a) // 2)
    for a, b in SECTIONS["animals"]:
        place_animals(mix, a, b, count=(b - a) // 2)

    # build-up into the second half: four-on-the-floor kick and a snare roll
    for bar in range(58, 64):
        for beat in range(4):
            mix.add(drum("kick", var()), at(bar, beat * 4), 0.5)
    for i, s in enumerate(range(0, 24, 2)):  # 8ths from bar 62, then 16ths
        mix.add(drum("snare", var()), at(62, s), 0.15 + 0.025 * i, gate=0.6)
    for s in range(8, 16):
        mix.add(drum("snare", var()), at(63, s), 0.5, gate=0.8)

    for bar in RISERS:
        mix.add(ins.sweep_riser(2 * BAR), at(bar), 0.3, hall=0.3)
        rev = sampled_voice("ya", (74,), 1.2, 1.1)[::-1]
        mix.add(rev, at(bar + 2) - len(rev) / SR, 0.2, 0.2, hall=0.6)
    for bar in BOOMS:
        mix.add(ins.boom(), at(bar), 0.45, hall=0.3)

    for bar in (100, 102):
        mix.add(laugh(), at(bar, 6), 0.4, 0.5 if bar == 100 else -0.5, hall=0.3, delay=0.35)

    # last word
    final = sampled_voice("ya-o", (74, 69), 0.5, 1.1)
    mix.add(final, at(N_BARS), 0.35, 0.0, hall=0.5, delay=0.45)

    return mix.render(delay_time=3 * S16, hall_rt60=3.2)


def master(x: np.ndarray) -> np.ndarray:
    x = dsp.butter(x, 25, "high", 2)
    x = x / np.percentile(np.abs(x), 99.95)
    x = dsp.soft_clip(x * 0.9, 1.3)
    fade = np.ones(len(x))
    k = int(3.0 * SR)
    fade[-k:] = np.linspace(1, 0, k) ** 2
    x = x * fade[:, None]
    return (0.95 * x / np.max(np.abs(x))).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--play", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    audio = master(build())
    OUT.mkdir(exist_ok=True)
    wav = OUT / f"{NAME}.wav"
    sf.write(wav, audio, SR, subtype="PCM_24")
    mp3 = OUT / f"{NAME}.mp3"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-b:a", "256k", str(mp3)],
                   check=True)

    rms = 20 * np.log10(np.sqrt(np.mean(audio**2)))
    print(f"rendered {int(len(audio) / SR // 60)}:{len(audio) / SR % 60:04.1f} in {time.time() - t0:.0f}s, "
          f"RMS {rms:.1f} dBFS -> {wav.name}, {mp3.name}")
    if args.play:
        subprocess.run(["play", "-q", str(wav)])


if __name__ == "__main__":
    main()
