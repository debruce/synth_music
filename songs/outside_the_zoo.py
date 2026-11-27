"""Outside the Zoo: Fairlight-era sample collage (chopped formant voices,
radio speech, found-object percussion, animal calls) fused with early-80s
legato jazz-rock guitar: unresolved maj7#11 / m11 / altered harmony,
volume-swelled clean chords, a fretless-style bass, a live-feel kit with
ride and tom fills, a 7/8 section, and long outside-leaning solos.

    uv run songs/outside_the_zoo.py [--play]
"""

import argparse
import json
import subprocess
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf

from synth_music import dsp, improv
from synth_music import instruments as ins
from synth_music.dsp import SR, Mixer
from synth_music.theory import parse, root_midi, voicing
from synth_music.timeline import Timeline
from synth_music.voices import laugh, sampled_voice, speech_snippet, whoop

OUT = Path(__file__).resolve().parent.parent / "out"
NAME = "outside_the_zoo"

BPM = 126
PROG_A = ["Eb:maj7#11", "D:m11", "B:maj7#11", "Bb:m11", "G:maj7#5", "F#:m11", "Ab:maj7#11", "G:7alt"]
PROG_B = ["C:m11", "C:m11", "Ab:maj7#11", "Ab:maj7#11", "E:maj7#11", "E:maj7#11", "D:susb9", "Db:maj7#11"]
PROG_END = PROG_A[:7] + ["Eb:maj7#11"]

FORM = [
    ("intro", PROG_A, 8, 16),
    ("head", PROG_A, 16, 16),
    ("zoo", PROG_B, 8, 14),
    ("head2", PROG_A, 8, 16),
    ("solo", PROG_A, 24, 16),
    ("solo7", PROG_B, 16, 14),
    ("break", PROG_A, 8, 16),
    ("build", PROG_B, 8, 14),
    ("trade", PROG_A, 16, 16),
    ("headout", PROG_A, 8, 16),
    ("outro", PROG_END, 8, 16),
]
TL = Timeline(BPM, FORM)
BEAT, S16 = TL.beat, TL.s16
TAIL = 6.0

# section -> elements playing in it
ELEMENTS = {
    "intro": {"swells", "speech", "animals"},
    "head": {"swells", "kit", "fretless", "clank"},
    "zoo": {"swells", "edrums", "synthbass", "hook", "clank", "speech"},
    "head2": {"swells", "kit", "fretless", "clank"},
    "solo": {"swells", "kit", "fretless", "clank"},
    "solo7": {"swells", "edrums", "synthbass", "clank"},
    "break": {"swells", "choir", "pedal", "speech", "animals"},
    "build": {"swells", "edrums", "synthbass", "stutter", "clank"},
    "trade": {"swells", "kit", "fretless", "clank"},
    "headout": {"swells", "kit", "fretless", "clank"},
    "outro": {"swells", "speech", "animals"},
}
SWELL_GAIN = {"intro": 0.55, "break": 0.5, "outro": 0.55, "zoo": 0.3, "solo": 0.24, "solo7": 0.22,
              "build": 0.3, "trade": 0.24}


def has(bar: int, element: str) -> bool:
    return element in ELEMENTS[TL.bars[bar].section]


def var() -> int:
    return int(dsp.rng().integers(3))


@lru_cache(maxsize=None)
def hit(name: str, variant: int, *args):
    return {"kick": ins.kick, "snare": ins.snare, "clap": ins.clap, "tom": ins.tom,
            "hat": lambda: ins.hat(False), "ohat": lambda: ins.hat(True),
            "ride": lambda: ins.ride(False), "bell": lambda: ins.ride(True),
            "crash": ins.crash, "clank": ins.clank}[name](*args)


# --------------------------------------------------------------- harmony

@lru_cache(maxsize=None)
def swell(chord: str, dur: float):
    return ins.swell_chord(voicing(chord, 50), dur, attack=min(0.6, dur / 3))


def place_swells(mix: Mixer, bar: int):
    b = TL.bars[bar]
    gain = SWELL_GAIN.get(b.section, 0.3)
    dur = round(TL.bar_dur(bar) * 0.98, 3)
    mix.add(swell(b.chord, dur), b.start, gain, hall=0.4, delay=0.15,
            event={"kind": "swell", "notes": voicing(b.chord, 50), "attack": min(0.6, dur / 3)})


def place_choir(mix: Mixer, bar: int):
    """Sampled voices singing the guitar voicing."""
    b = TL.bars[bar]
    notes = voicing(b.chord, 50)
    for k, m in enumerate(notes[1:]):
        v = sampled_voice("o" if k % 2 else "a", (m + 12,), round(TL.bar_dur(bar), 3),
                          1.0, 12_000, vibrato=0.12)
        mix.add(dsp.fade_edges(v, 0.15), b.start, 0.11, -0.7 + 0.45 * k, hall=0.5,
                event={"kind": "choir", "midi": m + 12})


# ---------------------------------------------------------------- drums

def place_kit(mix: Mixer, bar: int):
    """Live-feel jazz-rock kit: ride 8ths, hat foot, ghosted snare, tom fills."""
    b = TL.bars[bar]
    r = dsp.rng()
    fill = b.i % 4 == 3
    prev = TL.bars[bar - 1] if bar else None
    if b.i == 0 or (prev and prev.i % 4 == 3 and has(bar - 1, "kit")):
        mix.add(hit("crash", 0), b.start, 0.22, -0.5, hall=0.3, event={"kind": "crash"})
    for s in range(0, 16, 2):
        bell = s == 0 and b.i % 2 == 0
        mix.add(hit("bell" if bell else "ride", var()), TL.at(bar, s),
                0.2 if s % 4 == 0 else 0.13, 0.45, hall=0.12,
                event={"kind": "bell" if bell else "ride"})
    for s in (4, 12):
        mix.add(hit("hat", var()), TL.at(bar, s), 0.2, 0.3, event={"kind": "hat", "kit": "kit"})
    for s in ([0, 7, 10] if b.i % 2 == 0 else [0, 3, 10, 14]):
        mix.add(hit("kick", var()), TL.at(bar, s), 0.55, event={"kind": "kick", "kit": "kit"})
    for s in (4, 12):
        if not (fill and s == 12):
            mix.add(hit("snare", var()), TL.at(bar, s), 0.42, 0.05, hall=0.18, gate=0.12,
                    event={"kind": "snare", "kit": "kit"})
    for s in (2, 6, 9, 11, 14, 15):
        if r.random() < 0.35 and not (fill and s >= 12):
            mix.add(hit("snare", var()), TL.at(bar, s), 0.07, 0.05, hall=0.1,
                    event={"kind": "snare", "kit": "kit"})
    if fill:  # sextuplet tom run over the last beat
        for k, m in enumerate((55, 52, 50, 47, 45, 43)):
            mix.add(hit("tom", var(), m), TL.at(bar, 12 + k * 4 / 6), 0.36,
                    0.6 - 0.24 * k, hall=0.2, event={"kind": "tom", "midi": m})


def place_edrums(mix: Mixer, bar: int):
    """Electronic 7/8 groove (4+4+6 sixteenths) with gated snare."""
    b = TL.bars[bar]
    building = b.section == "build"
    density = b.i / 7 if building else 1.0
    kicks = [0, 6, 8] if density > 0.3 else [0, 8]
    for s in kicks:
        mix.add(hit("kick", var()), TL.at(bar, s), 0.55, event={"kind": "kick", "kit": "e"})
    if density > 0.5:
        for s in (4, 11):
            mix.add(hit("snare", var()), TL.at(bar, s), 0.42, 0.05, hall=0.05, gate=0.5,
                    event={"kind": "snare", "kit": "e"})
        if b.i % 2:
            mix.add(hit("clap", var()), TL.at(bar, 11), 0.3, -0.2, hall=0.15,
                    event={"kind": "clap"})
    for s in range(0, 14, 2):
        mix.add(hit("ohat" if s == 2 else "hat", var()), TL.at(bar, s),
                0.35 if s == 2 else (0.55 if s % 4 == 0 else 0.4), 0.3,
                event={"kind": "ohat" if s == 2 else "hat", "kit": "e"})
    if building and b.i == 6:
        for s in range(0, 14, 2):
            mix.add(hit("snare", var()), TL.at(bar, s), 0.15 + 0.03 * s, gate=0.5,
                    event={"kind": "snare", "kit": "e"})
    if building and b.i == 7:
        for s in range(14):
            mix.add(hit("snare", var()), TL.at(bar, s), 0.25 + 0.025 * s, gate=0.6,
                    event={"kind": "snare", "kit": "e"})


CLANKS = {16: [(3, 79, 1.41), (7, 72, 2.76), (10, 84, 1.41), (13, 67, 3.5)],
          14: [(3, 79, 1.41), (6, 72, 2.76), (10, 84, 1.41), (13, 67, 3.5)]}


def place_clank(mix: Mixer, bar: int):
    b = TL.bars[bar]
    light = b.section.startswith("head")
    for k, (s, m, ratio) in enumerate(CLANKS[b.steps]):
        if light and k % 2:
            continue
        mix.add(hit("clank", 0, m, ratio), TL.at(bar, s), 0.22 if light else 0.28,
                -0.6 if k % 2 else 0.55, hall=0.25, delay=0.15,
                event={"kind": "clank", "midi": m})


# ----------------------------------------------------------------- bass

class Bass:
    prev: float | None = None


def fretless_bar(mix: Mixer, bar: int, pedal=False):
    b = TL.bars[bar]
    r = root_midi(b.chord, 33)
    nxt = root_midi(TL.bars[bar + 1].chord, 33) if bar + 1 < len(TL.bars) else r
    seventh = 10 if parse(b.chord)[1] in ("m11", "7alt", "susb9") else 11
    approach = nxt - 1 if nxt > r else nxt + 1
    if pedal:
        line = [(0, 3.8, r)]
    elif b.i % 2 == 0:
        line = [(0, 1.5, r), (1.5, 1, r + 7), (2.5, 0.5, r + 12), (3, 0.5, r + seventh),
                (3.5, 0.5, approach)]
    else:
        line = [(0, 2.5, r), (2.5, 0.5, r + 7), (3, 0.5, r + 12), (3.5, 0.5, approach)]
    for beat, ln, m in line:
        mix.add(ins.fretless(m, ln * BEAT * 0.95, Bass.prev), b.start + beat * BEAT, 0.42,
                event={"kind": "fretless", "midi": m, "note": ln * BEAT * 0.95})
        Bass.prev = m


BASS7 = [(0, 0, 3, 1.0), (3, 12, 1, 0.3), (4, 0, 2, 0.5), (6, 7, 1, 0.2), (8, 0, 2, 1.0),
         (10, 12, 1, 0.6), (11, 10, 1, 0.3), (12, 12, 2, 0.7)]


@lru_cache(maxsize=None)
def synth_bass(midi, length, accent):
    return ins.bass(midi, length * S16 * 0.85, accent)


def synthbass_bar(mix: Mixer, bar: int):
    b = TL.bars[bar]
    r = root_midi(b.chord, 31)
    for s, semi, ln, acc in BASS7:
        mix.add(synth_bass(r + semi, ln, acc), TL.at(bar, s), 0.45,
                event={"kind": "synthbass", "midi": r + semi, "accent": acc})
    Bass.prev = r


# ---------------------------------------------------------------- voices

HOOK = [[(0, "ya", 4, 2), (2, "ya", 4, 1), (4, "o", 3, 2), (8, "ka", 2, 1), (9, "ka", 2, 1),
         (10, "ni", 4, 4)],
        [(0, "wa", 4, 2), (2, "la", 3, 2), (4, "ki", 2, 2), (8, "ho", 3, 2), (10, "mi", 1, 4)]]


def place_hook(mix: Mixer, bar: int):
    b = TL.bars[bar]
    tones = [m + 12 for m in voicing(b.chord, 50)]
    for s, syl, idx, ln in HOOK[b.i % 2]:
        v = sampled_voice(syl, (tones[idx],), round(ln * S16 * 0.9, 3), 1.1)
        mix.add(v, TL.at(bar, s), 0.45, 0.15, hall=0.2, delay=0.2,
                event={"kind": "voice", "midi": tones[idx], "syl": syl})


def place_stutter(mix: Mixer, bar: int):
    b = TL.bars[bar]
    tones = [m + 12 for m in voicing(b.chord, 50)]
    v = sampled_voice("ka-ni", (tones[2], tones[4]), round(S16 * 1.5, 3), 1.1)
    reps = 2 + b.i // 2
    mix.add(ins.stutter(v, S16 * 0.5, reps, S16), TL.at(bar, 0), 0.45, 0.3 if b.i % 2 else -0.3,
            hall=0.25, delay=0.3)
    for k in range(reps + 1):  # each retrigger, then the whole sample
        mix.mark(TL.at(bar, k), S16 * (0.5 if k < reps else 1.5), kind="voice",
                 midi=tones[2], syl="ka-ni", gain=0.45)
    if b.i % 2:
        place_hook(mix, bar)


SCAT = ["da", "ba", "di", "ka", "ni", "ya", "do", "be", "la", "ti"]


def scat_line(mix: Mixer, notes):
    """Sampled voices singing an improvised line, one syllable per note."""
    for k, (t, d, m, _) in enumerate(notes):
        v = sampled_voice(SCAT[k % len(SCAT)], (m,), round(max(d, 0.07) * 0.92, 3), 1.1)
        mix.add(v, t, 0.6, -0.2 + 0.4 * (k % 2), hall=0.25, delay=0.12,
                event={"kind": "voice", "midi": m, "syl": SCAT[k % len(SCAT)]})


def place_speech(mix: Mixer, section: str, count: int):
    r = dsp.rng()
    a, b = TL.span(section)
    for _ in range(count):
        mix.add(speech_snippet(), r.uniform(a, b - 1.5), 0.45, r.uniform(-0.8, 0.8),
                hall=0.3, delay=0.3, event={"kind": "speech"})


def place_animals(mix: Mixer, section: str, count: int):
    r = dsp.rng()
    a, b = TL.span(section)
    for _ in range(count):
        m = int(r.integers(88, 102))
        mix.add(ins.chirp(m, int(r.integers(2, 6))),
                r.uniform(a, b - 1), 0.12, r.uniform(-0.9, 0.9), hall=0.5, delay=0.2,
                event={"kind": "chirp", "midi": m})
    mix.add(whoop(), r.uniform(a, b - 1), 0.25, r.uniform(-0.6, 0.6), hall=0.5, delay=0.3,
            event={"kind": "whoop"})


# ------------------------------------------------------------ lead guitar

# The theme: (beat, length in beats, midi, flags) over one pass of PROG_A.
HEAD = [(0, 2, 81, ""), (2, 0.5, 79, ""), (2.5, 1.5, 74, ""),
        (4, 2, 76, "slide"), (6, 1, 72, ""), (7, 1, 77, ""),
        (8, 3, 77, "dip"), (11, 1, 78, ""),
        (12, 2, 80, "slide"), (14, 1, 77, ""), (15, 1, 75, ""),
        (16, 3, 78, ""), (19, 1, 75, ""),
        (20, 2, 73, "slide"), (22, 1, 71, ""), (23, 1, 68, ""),
        (24, 3, 74, "dip"), (27, 1, 72, ""),
        (28, 2, 71, ""), (30, 1, 68, ""), (31, 1, 70, "")]


def head_notes(start_bar: int, fill_last_bar=False) -> list[improv.Note]:
    t0 = TL.bars[start_bar].start
    notes = [(t0 + b * BEAT, ln * BEAT * 0.98, m, fl) for b, ln, m, fl in HEAD
             if not (fill_last_bar and b >= 28)]
    if fill_last_bar:
        a = TL.at(start_bar + 7)
        notes += improv.solo(TL.chord_at, a, a + TL.bar_dur(start_bar + 7), BEAT,
                             lambda t: 0.95, dsp.rng(), lo=62, hi=86, pitch=72)
    return notes


def place_guitar(mix: Mixer, notes, gain=0.5):
    t0 = notes[0][0]
    line = ins.guitar_line([(t - t0, d, m, fl) for t, d, m, fl in notes])
    mix.add(line, t0, gain, -0.08, hall=0.28, delay=0.25)
    prev_end = -1.0
    for t, d, m, fl in notes:
        legato = t - prev_end < 0.03
        mix.mark(t, d, kind="guitar", midi=m, flags=fl, picked=not legato, gain=gain)
        prev_end = t + d


def solo_notes() -> list[improv.Note]:
    a, _ = TL.span("solo")
    _, b = TL.span("solo7")
    ramp = lambda t: 0.25 + 0.75 * (t - a) / (b - a)
    return improv.solo(TL.chord_at, a + BEAT, b - BEAT, BEAT, ramp, dsp.rng(),
                       lo=58, hi=88, pitch=69)


def trade(mix: Mixer):
    """Guitar and sampled voices trade 2-bar phrases."""
    bars = TL.section("trade")
    guitar = []
    for k in range(0, len(bars), 2):
        a = bars[k].start
        b = a + 2 * TL.bar_dur(bars[k].index)
        if k % 4 == 0:
            guitar += improv.solo(TL.chord_at, a, b - BEAT / 2, BEAT, lambda t: 0.75,
                                  dsp.rng(), lo=60, hi=88, pitch=76)
        else:
            scat_line(mix, improv.solo(TL.chord_at, a, b - BEAT / 2, BEAT, lambda t: 0.4,
                                       dsp.rng(), lo=62, hi=79, pitch=70))
    place_guitar(mix, guitar)


# ------------------------------------------------------------------ song

def build() -> np.ndarray:
    dsp.seed(1982)
    Bass.prev = None
    mix = Mixer(TL.end + TAIL)

    for bar, b in enumerate(TL.bars):
        if has(bar, "swells"):
            place_swells(mix, bar)
        if has(bar, "choir"):
            place_choir(mix, bar)
        if has(bar, "kit"):
            place_kit(mix, bar)
        if has(bar, "edrums"):
            place_edrums(mix, bar)
        if has(bar, "clank"):
            place_clank(mix, bar)
        if has(bar, "fretless"):
            fretless_bar(mix, bar)
        if has(bar, "pedal"):
            fretless_bar(mix, bar, pedal=True)
        if has(bar, "synthbass"):
            synthbass_bar(mix, bar)
        if has(bar, "hook"):
            place_hook(mix, bar)
        if has(bar, "stutter"):
            place_stutter(mix, bar)

    # lead guitar
    head = TL.section("head")[0].index
    place_guitar(mix, head_notes(head) + head_notes(head + 8, fill_last_bar=True))
    place_guitar(mix, head_notes(TL.section("head2")[0].index, fill_last_bar=True))
    place_guitar(mix, solo_notes())
    trade(mix)
    out = TL.section("headout")[0].index
    place_guitar(mix, head_notes(out))
    for beat, ln, m, _ in HEAD:  # sampled voices double the long theme notes
        if ln >= 2:
            v = sampled_voice("o", (m - 12,), round(ln * BEAT, 3), 1.0, 12_000)
            mix.add(dsp.fade_edges(v, 0.05), TL.at(out) + beat * BEAT, 0.22, 0.4,
                    hall=0.4, delay=0.2, event={"kind": "voice", "midi": m - 12, "syl": "o"})
    a, _ = TL.span("outro")
    place_guitar(mix, [(a, 4 * TL.bar_dur(TL.section("outro")[0].index), 81, "dip")], 0.4)

    # collage layers
    for section, n in (("intro", 4), ("zoo", 3), ("break", 4), ("outro", 3)):
        place_speech(mix, section, n)
    for section, n in (("intro", 4), ("break", 3), ("outro", 4)):
        place_animals(mix, section, n)
    za, _ = TL.span("zoo")
    mix.add(laugh(), za + 6 * TL.bar_dur(0) / 2, 0.4, 0.5, hall=0.3, delay=0.35,
            event={"kind": "laugh"})

    # transitions
    for section in ("head", "solo7", "trade"):
        a, _ = TL.span(section)
        mix.add(ins.sweep_riser(2 * TL.bar_dur(0)), a - 2 * TL.bar_dur(0), 0.3, hall=0.3,
                event={"kind": "riser"})
    for section in ("head", "zoo", "solo", "trade"):
        mix.add(ins.boom(), TL.span(section)[0], 0.45, hall=0.3, event={"kind": "boom"})

    final = sampled_voice("ya-o", (74, 69), 0.5, 1.1)
    mix.add(final, TL.end - TL.bar_dur(0), 0.35, 0.0, hall=0.5, delay=0.45)
    for k, m in enumerate((74, 69)):
        mix.mark(TL.end - TL.bar_dur(0) + 0.5 * k, 0.5, kind="voice", midi=m, syl="ya-o", gain=0.35)

    build.events = mix.events
    return mix.render(delay_time=3 * S16, hall_rt60=3.5)


def mmss(secs: float) -> str:
    m, s = divmod(round(secs, 1), 60)
    return f"{int(m)}:{s:04.1f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--play", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    audio = dsp.master(build())
    OUT.mkdir(exist_ok=True)
    wav = OUT / f"{NAME}.wav"
    sf.write(wav, audio, SR, subtype="PCM_24")
    mp3 = OUT / f"{NAME}.mp3"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-b:a", "256k", str(mp3)],
                   check=True)

    events = sorted(build.events, key=lambda e: e["t"])
    bars = [{"t": round(b.start, 4), "steps": b.steps, "section": b.section, "i": b.i,
             "chord": b.chord} for b in TL.bars]
    (OUT / f"{NAME}_events.json").write_text(json.dumps(
        {"bpm": BPM, "duration": len(audio) / SR, "bars": bars, "events": events}))
    rms = 20 * np.log10(np.sqrt(np.mean(audio**2)))
    print(f"rendered {mmss(len(audio) / SR)} in {time.time() - t0:.0f}s, "
          f"RMS {rms:.1f} dBFS -> {wav.name}, {mp3.name}")
    for name, *_ in FORM:
        a, b = TL.span(name)
        print(f"  {name:8s} {mmss(a)}-{mmss(b)}")
    if args.play:
        subprocess.run(["play", "-q", str(wav)])


if __name__ == "__main__":
    main()
