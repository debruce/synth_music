"""Instrument voices. Each function renders one note/hit as a mono array."""

import numpy as np
from numba import njit
from scipy import signal

from .dsp import (
    SR, adsr, butter, chorus, decay, fade_edges, midi_hz, noise, pulse, rng,
    saw, sine, svf, times,
)

# ---------------------------------------------------------------------- drums


def kick(punch=1.0) -> np.ndarray:
    t = times(0.5)
    f = 42 + 120 * np.exp(-t * 30) * punch
    body = sine(f) * np.exp(-t * 6)
    click = butter(noise(len(t)), 3000, "high") * np.exp(-t * 400) * 0.4
    return np.tanh(1.8 * (body + click))


def snare(tone=190.0) -> np.ndarray:
    t = times(0.35)
    body = sine(tone * (1 + 0.3 * np.exp(-t * 60))) * np.exp(-t * 25)
    rattle = svf(noise(len(t)), 3500, 0.8, "bp") * np.exp(-t * 14)
    return 0.6 * body + 1.2 * rattle


def clap() -> np.ndarray:
    t = times(0.3)
    env = np.exp(-t * 18)
    for off in (0.0, 0.011, 0.023):
        env = np.maximum(env * 0.9, np.where(t >= off, np.exp(-(t - off) * 180), 0))
    return svf(noise(len(t)), 1300, 1.5, "bp") * env * 1.6


def hat(open_=False) -> np.ndarray:
    dur, rate = (0.35, 9) if open_ else (0.06, 70)
    t = times(dur)
    metal = sum(pulse(np.full(len(t), f), 0.5) for f in (317, 421, 563, 741, 853, 1019))
    x = butter(0.5 * metal / 6 + noise(len(t)), 7000, "high", 2)
    return x * decay(dur, rate) * 0.7


def tom(midi: float) -> np.ndarray:
    t = times(0.45)
    f = midi_hz(midi) * (1 + 0.5 * np.exp(-t * 25))
    return np.tanh(1.3 * sine(f) * np.exp(-t * 8)) + 0.1 * noise(len(t)) * np.exp(-t * 60)


def clank(midi: float, ratio=1.41, bright=1.0) -> np.ndarray:
    """Inharmonic FM hit: the 'found object' percussion of the era."""
    t = times(0.5)
    f = midi_hz(midi)
    index = bright * 6 * np.exp(-t * 25)
    mod = np.sin(2 * np.pi * f * ratio * t)
    return np.sin(2 * np.pi * f * t + index * mod) * np.exp(-t * 11)


def boom() -> np.ndarray:
    """Deep impact for section downbeats."""
    t = times(2.5)
    body = sine(30 + 60 * np.exp(-t * 4)) * np.exp(-t * 1.6)
    hiss = butter(noise(len(t)), 800, "low") * np.exp(-t * 3) * 0.4
    return np.tanh(1.5 * (body + hiss))


# ------------------------------------------------------------------- tonal


def bass(midi: float, dur: float, accent=0.0) -> np.ndarray:
    env = adsr(dur, 0.002, 0.15, 0.55, 0.04)
    n = len(env)
    t = np.arange(n) / SR
    f = np.full(n, midi_hz(midi))
    osc = 0.6 * pulse(f, 0.35) + 0.4 * saw(f * 1.004)
    cutoff = 140 + (900 + 2200 * accent) * np.exp(-t * (22 - 8 * accent))
    x = svf(osc, cutoff, 3.5 + 3 * accent, "lp")
    sub = sine(f / 2 if midi > 40 else f) * 0.5
    return np.tanh(1.6 * (x + sub)) * env


def pluck(midi: float, dur: float, bright=1.0) -> np.ndarray:
    env = adsr(dur, 0.001, 0.12, 0.0, 0.08)
    n = len(env)
    t = np.arange(n) / SR
    f = np.full(n, midi_hz(midi))
    osc = pulse(f, 0.25) + 0.5 * pulse(f * 2.003, 0.5)
    cutoff = 400 + 5000 * bright * np.exp(-t * 30)
    return svf(osc, cutoff, 2.0, "lp") * env


def pad(midis: list[float], dur: float, bright=1.0) -> np.ndarray:
    """Slow detuned-saw string pad, returned in stereo via chorus."""
    env = adsr(dur, min(1.2, dur / 3), 1.0, 0.85, 1.8)
    n = len(env)
    t = np.arange(n) / SR
    x = np.zeros(n)
    for m in midis:
        f = midi_hz(m)
        for det in (-0.12, 0.0, 0.11):
            x += saw(np.full(n, f * 2 ** (det / 12)))
    x /= 3 * len(midis)
    lfo = 0.5 + 0.5 * np.sin(2 * np.pi * 0.15 * t + rng().random() * 6)
    x = svf(x, (700 + 1600 * lfo) * bright, 0.9, "lp")
    return chorus(x * env, depth_ms=3.5, rate=0.3, mix=0.5)


def lead(midi: float, dur: float, prev_midi: float | None = None, glide=0.06) -> np.ndarray:
    """Breathy synthetic flute with portamento and delayed vibrato."""
    env = adsr(dur, 0.04, 0.3, 0.8, 0.25)
    n = len(env)
    t = np.arange(n) / SR
    target = midi
    start = prev_midi if prev_midi is not None else midi
    pitch = target + (start - target) * np.exp(-t / glide * 3)
    vib = 0.25 * np.clip((t - 0.25) / 0.4, 0, 1) * np.sin(2 * np.pi * 5.2 * t)
    f = midi_hz(pitch + vib)
    tone = sine(f) + 0.18 * sine(2 * f) + 0.06 * pulse(f, 0.5)
    breath = svf(noise(n), f, 4.0, "bp") * 0.5 + butter(noise(n), 6000, "high") * 0.04
    chiff = svf(noise(n), f * 3, 2.0, "bp") * np.exp(-t * 40) * 0.6
    return (tone * 0.8 + breath + chiff) * env


def sweep_riser(dur: float, up=True) -> np.ndarray:
    n = int(dur * SR)
    t = np.linspace(0, 1, n)
    shape = t if up else 1 - t
    cutoff = 200 * (60 ** shape)
    return svf(noise(n), cutoff, 3.0, "bp") * (shape**2) * 1.5


def chirp(base_midi=96, calls=3) -> np.ndarray:
    """Synthetic bird/animal trill."""
    out = []
    for _ in range(calls):
        d = rng().uniform(0.06, 0.14)
        t = times(d)
        span = rng().uniform(3, 9) * rng().choice([-1, 1])
        p = base_midi + span * (t / d) + 0.8 * np.sin(2 * np.pi * 38 * t)
        out.append(fade_edges(sine(midi_hz(p)) * np.sin(np.pi * t / d) ** 0.5))
        out.append(np.zeros(int(rng().uniform(0.03, 0.08) * SR)))
    return np.concatenate(out)


# ---------------------------------------------------------- formant voices

# (F1, F2, F3) in Hz, roughly an adult voice.
VOWELS = {
    "a": (750, 1150, 2600), "e": (500, 1750, 2500), "i": (300, 2250, 2950),
    "o": (520, 850, 2450), "u": (320, 800, 2300), "@": (550, 1400, 2500),
}
# consonant -> (kind, onset formants or None)
CONSONANTS = {
    "m": ("nasal", (280, 1000, 2300)), "n": ("nasal", (280, 1650, 2500)),
    "l": ("liquid", (380, 1300, 2700)), "r": ("liquid", (420, 1250, 1700)),
    "w": ("glide", (300, 650, 2200)), "y": ("glide", (280, 2300, 3000)),
    "b": ("stop", (300, 800, 2200)), "d": ("stop", (300, 1700, 2600)),
    "g": ("stop", (300, 2000, 2400)), "p": ("stop", (300, 800, 2200)),
    "t": ("stop", (300, 1700, 2600)), "k": ("stop", (300, 2000, 2400)),
    "s": ("fric", None), "z": ("fric", None), "h": ("aspir", None),
}
VOICED = set("mnlrwybdgz")
FRIC_BAND = {"s": (6000, 1.2, "hp"), "z": (5500, 1.2, "hp"), "sh": (2600, 1.5, "bp"),
             "t": (4500, 1.0, "hp"), "k": (1900, 2.0, "bp"), "p": (900, 1.0, "lp"),
             "d": (4000, 1.0, "hp"), "g": (1800, 2.0, "bp"), "b": (900, 1.0, "lp")}


def _parse(syl: str) -> tuple[str, str]:
    """Split a syllable like 'sha', 'ki', 'yo' into (onset consonant, vowel)."""
    if syl.startswith("sh"):
        return "sh", syl[2:] or "@"
    if syl and syl[0] in CONSONANTS:
        return syl[0], syl[1:] or "@"
    return "", syl or "@"


def _smooth(x: np.ndarray, ms: float) -> np.ndarray:
    k = max(int(ms * SR / 1000), 1)
    w = np.hanning(k * 2 + 1)
    pad_ = np.pad(x, (k, k), mode="edge")
    return np.convolve(pad_, w / w.sum(), mode="valid")


def voice(syllables: str, midis, syl_dur: float, *, vibrato=0.15, breath=0.08,
          formant_shift=1.0, glide=0.04) -> np.ndarray:
    """Formant-synthesized singing/speech.

    `syllables` is dash-separated ('wa-la-ki'); `midis` is one pitch per
    syllable (or a scalar), `syl_dur` seconds per syllable (scalar or list).
    """
    syls = syllables.split("-")
    k = len(syls)
    midis = np.broadcast_to(np.asarray(midis, float), (k,))
    durs = np.broadcast_to(np.asarray(syl_dur, float), (k,))

    f_tracks = [[], [], []]
    pitch, voiced_amp, noise_amp, noise_kind = [], [], [], []
    for syl, m, d in zip(syls, midis, durs):
        cons, vow = _parse(syl)
        n = int(d * SR)
        vowel_seq = [VOWELS.get(c, VOWELS["@"]) for c in vow] or [VOWELS["@"]]
        # vowel formant targets across the syllable (diphthongs glide)
        seg = np.linspace(0, len(vowel_seq) - 1, n) if len(vowel_seq) > 1 else np.zeros(n)
        tgt = np.array([np.interp(seg, np.arange(len(vowel_seq)), [v[i] for v in vowel_seq])
                        for i in range(3)])
        c_n = 0
        va = np.ones(n)
        na = np.zeros(n)
        if cons:
            kind, onset = CONSONANTS.get(cons, ("fric", None))
            c_n = min(int({"stop": 0.035, "fric": 0.08, "aspir": 0.06}.get(kind, 0.06) * SR), n // 2)
            if onset:
                for i in range(3):
                    tgt[i, :c_n] = onset[i]
            if kind == "nasal":
                va[:c_n] = 0.45
            elif kind == "stop":
                va[:c_n] = 0.0 if cons not in VOICED else 0.15
                b = int(0.015 * SR)
                na[c_n - b:c_n] = 1.0
            elif kind in ("fric", "aspir"):
                va[:c_n] = 0.35 if cons in VOICED else 0.0
                na[:c_n] = 0.8 if kind == "fric" else 0.5
        # syllable amplitude shape: quick rise, gentle fall
        t = np.arange(n) / SR
        shape = np.clip(t / 0.015, 0, 1) * np.clip((d - t) / 0.04, 0, 1)
        for i in range(3):
            f_tracks[i].append(tgt[i] * formant_shift)
        pitch.append(np.full(n, m))
        voiced_amp.append(va * shape)
        noise_amp.append(na * shape)
        noise_kind.append((cons, c_n, n))

    pitch = _smooth(np.concatenate(pitch), glide * 1000)
    tot = len(pitch)
    t = np.arange(tot) / SR
    pitch = pitch + vibrato * np.sin(2 * np.pi * 5.5 * t) * np.clip(t / 0.3, 0, 1)
    pitch += 0.05 * _smooth(rng().standard_normal(tot), 30)  # jitter
    f0 = midi_hz(pitch)
    va = _smooth(np.concatenate(voiced_amp), 8)
    na = np.concatenate(noise_amp)
    formants = [_smooth(np.concatenate(ft), 25) for ft in f_tracks]

    # glottal source: tilted sawtooth plus aspiration
    src = butter(saw(f0), 2500, "low", 1) * va
    src += breath * noise(tot) * va
    out = np.zeros(tot)
    for f, g, q in zip(formants, (1.0, 0.6, 0.35), (6, 9, 12)):
        out += g * svf(src, f, q, "bp")
    out += 0.15 * svf(src, 3500 * formant_shift, 6, "bp")

    # consonant noise, shaped per consonant
    pos = 0
    nz = noise(tot) * na
    fric = np.zeros(tot)
    for cons, c_n, n in noise_kind:
        if cons in FRIC_BAND and c_n:
            fc, q, mode = FRIC_BAND[cons]
            sl = slice(pos, pos + c_n)
            fric[sl] = svf(nz[sl], fc, q, mode)
        elif cons == "h" and c_n:
            sl = slice(pos, pos + c_n)
            fric[sl] = sum(g * svf(nz[sl], ft[sl], 5, "bp") for ft, g in zip(formants, (1, .6, .3)))
        pos += n
    out += 0.5 * fric
    return out / (np.max(np.abs(out)) + 1e-9)


def stutter(x: np.ndarray, slice_dur: float, repeats: int, gap: float) -> np.ndarray:
    """Fairlight-style retrigger: repeat the head of a sample, then play it whole."""
    head = fade_edges(x[: int(slice_dur * SR)], 0.003)
    step = int(gap * SR)
    out = np.zeros(step * repeats + len(x))
    for r in range(repeats):
        out[r * step: r * step + len(head)] += head
    out[repeats * step:] += x
    return out


# ------------------------------------------------------------ fusion guitar

@njit(cache=True)
def _karplus(n, delay, feedback, excite):
    """Plucked string: fractional delay line with a two-tap averaging loop filter."""
    y = np.zeros(n)
    for i in range(n):
        v = excite[i] if i < len(excite) else 0.0
        p = i - delay
        if p >= 1.0:
            j = int(p)
            f = p - j
            a = y[j] + (y[j + 1] - y[j]) * f if j + 1 < i else y[j]
            b = y[j - 1] + (y[j] - y[j - 1]) * f
            v += feedback * 0.5 * (a + b)
        y[i] = v
    return y


def string(midi: float, dur: float, sustain=4.0, bright=0.5) -> np.ndarray:
    f = float(midi_hz(midi))
    period = SR / f
    exc = butter(noise(int(period) + 1), 800 + 6000 * bright, "low", 1)
    feedback = 10 ** (-3 / (sustain * f))  # -60 dB after `sustain` seconds
    return _karplus(int(dur * SR), period - 0.5, feedback, exc)


def swell_chord(midis: list[int], dur: float, attack=0.5, release=1.2) -> np.ndarray:
    """Clean chord faded in with a volume pedal so no pick attack is heard;
    stereo via chorus."""
    total = dur + release
    n = int(total * SR)
    x = np.zeros(n)
    for k, m in enumerate(midis):
        s = string(m, total, sustain=10.0, bright=0.35)
        off = int(k * 0.012 * SR)  # slight strum
        x[off:] += s[: n - off]
    t = np.arange(n) / SR
    rise = np.clip(t / attack, 0, 1)
    env = (3 * rise**2 - 2 * rise**3) * np.clip((total - t) / release, 0, 1) ** 2
    x = butter(x * env, 3800, "low", 2)
    return chorus(x / (np.max(np.abs(x)) + 1e-9), depth_ms=3.0, rate=0.6, mix=0.5)


def guitar_line(notes, drive=10.0, tone=4200.0) -> np.ndarray:
    """Overdriven legato lead. `notes` are (start, dur, midi, flags) with start
    relative to the returned buffer; flags may include 'slide' and 'dip'.
    Notes that follow within 30 ms are hammered/pulled (fast pitch glide, no
    re-attack); vibrato appears on longer notes."""
    end = max(s + d for s, d, _, _ in notes) + 0.5
    n = int(end * SR)
    pitch = np.full(n, np.nan)
    gate = np.zeros(n)
    accent = np.zeros(n)
    prev_m, prev_end = None, -1.0
    for s, d, m, fl in notes:
        i0, i1 = int(s * SR), min(int((s + d) * SR), n)
        seg = np.full(i1 - i0, float(m))
        tt = np.arange(i1 - i0) / SR
        legato = prev_m is not None and s - prev_end < 0.03
        if legato:
            g = min(int((0.07 if "slide" in fl else 0.009) * SR), len(seg))
            seg[:g] = prev_m + (m - prev_m) * (0.5 - 0.5 * np.cos(np.pi * np.arange(g) / g))
        else:
            accent[i0:i1] = np.exp(-tt * 30) * 0.4
        if d > 0.22:
            seg += 0.32 * np.clip((tt - 0.15) / 0.3, 0, 1) * np.sin(2 * np.pi * 5.6 * tt)
        if "dip" in fl and d > 0.4:
            w = min(0.35, d / 2)
            ph = np.clip((tt - (d - w)) / w, 0, 1)
            seg -= 1.2 * np.sin(np.pi * ph)
        pitch[i0:i1] = seg
        gate[i0:i1] = 1.0
        prev_m, prev_end = m, s + d
    # hold the last pitch through rests so the oscillator never jumps
    idx = np.where(np.isnan(pitch), 0, np.arange(n))
    np.maximum.accumulate(idx, out=idx)
    pitch = pitch[idx]
    pitch[np.isnan(pitch)] = notes[0][2]
    f = midi_hz(pitch)

    amp = _smooth(gate, 6)
    src = 0.6 * saw(f) + 0.4 * pulse(f * 1.003, 0.42)
    src = svf(src, 2400, 0.8, "lp") * amp * (1 + accent)
    up = signal.resample_poly(src, 4, 1)  # oversample the distortion
    x = signal.resample_poly(np.tanh(drive * up), 1, 4)[:n]
    x = butter(x, 110, "high", 2)
    x = x + 0.6 * svf(x, 1700, 1.2, "bp")  # mid hump
    x = butter(x, tone, "low", 4)
    x *= _smooth(gate, 25)  # amp/noise gate with a short release
    return x / (np.max(np.abs(x)) + 1e-9)


def fretless(midi: float, dur: float, prev_midi: float | None = None, glide=0.05) -> np.ndarray:
    env = adsr(dur, 0.012, 0.4, 0.75, 0.08)
    n = len(env)
    t = np.arange(n) / SR
    start = prev_midi if prev_midi is not None else midi
    p = midi + (start - midi) * np.exp(-t / glide * 3)
    p += 0.12 * np.clip((t - 0.3) / 0.3, 0, 1) * np.sin(2 * np.pi * 5 * t)
    f = midi_hz(p)
    body = 0.8 * sine(f) + 0.35 * svf(saw(f), 600 + 700 * np.exp(-t * 6), 1.0, "lp")
    mwah = 0.35 * svf(saw(f), 450 + 1400 * np.exp(-t * 5), 4.0, "bp")
    return np.tanh(1.3 * (body + mwah)) * env


def ride(bell=False) -> np.ndarray:
    t = times(1.6)
    n = len(t)
    partials = (1530, 2210, 2870, 3640) if bell else (3150, 3730, 4420, 5160, 6030, 7310)
    metal = sum(sine(np.full(n, p * rng().uniform(0.99, 1.01))) * np.exp(-t * (2.5 + k))
                for k, p in enumerate(partials)) / len(partials)
    ping = butter(noise(n), 4000, "high") * np.exp(-t * 45)
    wash = butter(noise(n), 6000, "high") * np.exp(-t * 2.4) * 0.35
    return (metal * (1.2 if bell else 0.7) + ping * 0.5 + wash) * decay(1.6, 0.0)


def crash() -> np.ndarray:
    t = times(3.0)
    n = len(t)
    metal = sum(pulse(np.full(n, f), 0.5) for f in (387, 533, 719, 911, 1237)) / 5
    x = butter(0.4 * metal + noise(n), 3000, "high", 2)
    return x * np.exp(-t * 1.4) * np.minimum(t / 0.002, 1)
