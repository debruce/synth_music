"""Algorithmic legato soloing in a fusion style: fast scalar and intervallic
runs in odd tuplets, side-slipping 'outside' moments, and phrases that land
on a sustained colour tone."""

from collections.abc import Callable

import numpy as np

from .theory import color_tones, scale_notes

# (start sec, duration sec, midi, flags) — flags may contain 'slide', 'dip'
Note = tuple[float, float, int, str]


def _step(mode: str, k: int, direction: int, rng: np.random.Generator) -> int:
    if mode == "intervallic":  # stacked skips: up a 4th-ish, back a step
        return direction * (3 if k % 2 == 0 else -1)
    if mode == "cascade":  # descending 4-note cells that leap back up
        return direction * (4 if k % 4 == 3 else -1)
    return direction * int(rng.choice([1, 1, 1, 2, 2, 3]))


def solo(chord_at: Callable[[float], str], start: float, end: float, beat: float,
         intensity: Callable[[float], float], rng: np.random.Generator,
         lo=60, hi=91, pitch=74) -> list[Note]:
    notes: list[Note] = []
    grid = beat / 4
    t = start
    direction = 1
    while t < end - beat:
        x = intensity(t)
        top = int(hi - 8 + 8 * x)

        for _ in range(1 + int(rng.random() < x) + int(rng.random() < x * 0.5)):
            sub = int(rng.choice([5, 6, 6, 7, 4] if x > 0.6 else [3, 4, 4, 5, 6]))
            count = sub * int(rng.integers(1, 2 + int(3 * x)))
            outside = 1 if x > 0.5 and rng.random() < 0.25 else 0
            mode = rng.choice(["step", "intervallic", "cascade"], p=[0.5, 0.25, 0.25])
            dur = beat / sub
            for k in range(count):
                if t + dur > end:
                    break
                sc = scale_notes(chord_at(t), lo, top, shift=outside)
                idx = int(np.argmin(np.abs(sc - pitch)))
                if mode == "step" and rng.random() < 0.2:
                    direction = -direction
                idx += _step(mode, k, direction, rng)
                if idx >= len(sc) or idx < 0:
                    direction = -direction
                    idx = int(np.clip(idx, 0, len(sc) - 1)) + 2 * direction
                    idx = int(np.clip(idx, 0, len(sc) - 1))
                pitch = int(sc[idx])
                notes.append((t, dur, pitch, ""))
                t += dur
            if t >= end - beat:
                break

        # land on the nearest colour tone of whatever chord we're over
        colors = color_tones(chord_at(t))
        cands = [m for m in range(pitch - 5, pitch + 6) if m % 12 in colors and lo <= m <= top]
        if cands:
            pitch = min(cands, key=lambda m: abs(m - pitch))
        length = min(beat * float(rng.choice([1, 1.5, 2, 3])), end - t)
        if length > grid:
            flags = ("slide" if rng.random() < 0.3 else "") + (" dip" if rng.random() < 0.3 else "")
            notes.append((t, length * 0.97, pitch, flags))
            t += length

        rest = beat * float(rng.choice([0.5, 1, 1.5, 2])) * (1.3 - x)
        t = start + np.ceil((t + rest - start) / grid) * grid
    return notes
