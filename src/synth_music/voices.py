"""'Sampled' voices: formant voices run through the Fairlight emulation, plus
generators for gibberish speech, laughs and animal calls."""

from functools import lru_cache

import numpy as np

from . import dsp
from . import instruments as ins
from .dsp import fairlight

SYL_POOL = ["ka", "ni", "wa", "so", "mi", "ta", "lo", "ve", "shi", "ma", "ru", "do",
            "ya", "be", "ko", "na", "zu", "pe", "ho", "li", "ga", "te", "yo", "ai", "ei"]


@lru_cache(maxsize=None)
def sampled_voice(syls: str, midis: tuple, dur, shift=1.0, rate=14_000, **kw):
    """A formant voice run through the 'Fairlight' (8-bit, low rate)."""
    v = ins.voice(syls, list(midis), dur, formant_shift=shift, **kw)
    return fairlight(v, rate, 8)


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


def laugh() -> np.ndarray:
    k = 6
    return fairlight(ins.voice("-".join(["ha"] * k), np.linspace(70, 63, k), 0.1,
                               vibrato=0.0, breath=0.2), 12_000, 8)


def whoop() -> np.ndarray:
    return fairlight(ins.voice("u-a-u", [60, 74, 67], [0.15, 0.25, 0.2],
                               glide=0.12, vibrato=0.3), 12_000, 8)
