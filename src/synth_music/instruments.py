"""Instrument voices. Each function renders one note/hit as a mono array."""

import numpy as np
from numba import njit
from scipy import signal

from .dsp import (
    SR, _mod_delay, adsr, butter, chorus, decay, fade_edges, midi_hz, noise, peq, pulse, rng,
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


@njit(cache=True)
def _waveguide(delay, excite, gain, damp):
    """Electric string: a delay line with time-varying length (so fretting,
    slides and vibrato bend a string that keeps ringing), a one-pole loop
    filter (per-sample damping, for palm mutes) and a soft limiter that lets
    the loop gain bloom just past 1."""
    size = 4096
    buf = np.zeros(size)
    out = np.empty(len(delay))
    lp = 0.0
    w = 0
    for i in range(len(delay)):
        r = w - delay[i]
        if r < 0:
            r += size
        j = int(r)
        f = r - j
        s = buf[j] + (buf[(j + 1) % size] - buf[j]) * f
        lp = (1.0 - damp[i]) * s + damp[i] * lp
        v = gain[i] * np.tanh(lp) + excite[i]
        buf[w] = v
        out[i] = v
        w += 1
        if w == size:
            w = 0
    return out


def _sos(order, freq, kind, fs):
    return signal.butter(order, freq, btype=kind, fs=fs, output="sos")


def _electric_string(notes, n: int) -> tuple[np.ndarray, np.ndarray]:
    """One electric string through a bridge humbucker, before the amp.
    `notes` are (start, dur, midi, flags); flags may include 'slide', 'dip',
    'pick' (never hammer on), 'mute' (palm mute) and 'soft'. Notes that follow within
    30 ms are hammered/pulled (the fretted length changes on a ringing
    string); others are picked. Returns (signal, gate)."""
    r = rng()
    pitch = np.full(n, np.nan)
    gate = np.zeros(n)
    bloom = np.zeros(n)
    mute = np.zeros(n)
    excite = np.zeros(n)
    prev_m, prev_end = None, -1.0
    for s, d, m, fl in notes:
        i0, i1 = int(s * SR), min(int((s + d) * SR), n)
        if i1 <= i0:
            continue
        seg = np.full(i1 - i0, m + r.normal(0, 0.04))  # imperfect intonation
        tt = np.arange(i1 - i0) / SR
        legato = prev_m is not None and s - prev_end < 0.03 and "pick" not in fl
        if legato:
            g = min(int((0.07 if "slide" in fl else 0.003) * SR), len(seg))
            seg[:g] = prev_m + (seg[0] - prev_m) * (0.5 - 0.5 * np.cos(np.pi * np.arange(g) / g))
            kind = "slide" if "slide" in fl else ("hammer" if m > prev_m else "pull")
        else:
            kind = "pick"
        if d > 0.22 and "pick" not in fl:
            rate, depth = r.uniform(5.0, 6.2), r.uniform(0.2, 0.38)
            seg += depth * np.clip((tt - 0.15) / 0.3, 0, 1) * np.sin(2 * np.pi * rate * tt)
        if "dip" in fl and d > 0.4:
            w = min(0.35, d / 2)
            seg -= 1.2 * np.sin(np.pi * np.clip((tt - (d - w)) / w, 0, 1))
        pitch[i0:i1] = seg
        gate[i0:i1] = 1.0
        bloom[i0:i1] = np.clip((tt - 0.5) / 0.8, 0, 1)
        if "mute" in fl:
            mute[i0:i1] = 1.0
        # excitation: a pick burst shaped by pick position, or a softer
        # hammer-on / pull-off impulse
        period = max(int(SR / midi_hz(m)), 8)
        amp, cut = {"pick": (r.uniform(0.8, 1.0), 5500), "hammer": (0.3, 2500),
                    "pull": (0.45, 4000), "slide": (0.05, 1500)}[kind]
        if "soft" in fl:
            amp *= 0.55
        if "mute" in fl:
            cut = 2200
        burst = butter(noise(period), cut, "low", 2) * np.hanning(period)
        k = max(int((r.uniform(0.1, 0.2) if "pick" in fl else 0.15) * period), 1)
        burst[k:] -= burst[:-k].copy()
        j = min(i0 + period, n)
        excite[i0:j] += amp * burst[: j - i0]
        prev_m, prev_end = m, s + d
    idx = np.where(np.isnan(pitch), 0, np.arange(n))
    np.maximum.accumulate(idx, out=idx)
    pitch = pitch[idx]
    pitch[np.isnan(pitch)] = notes[0][2]
    f = midi_hz(pitch)

    # string: rings while fretted (blooming on long notes), muted in rests;
    # a palm on the bridge darkens and shortens it
    damp = 0.12 + 0.5 * _smooth(mute, 2)
    gain = _smooth(np.where(gate > 0, 0.9992 + 0.0015 * bloom - 0.006 * mute, 0.85), 3)
    y = _waveguide(SR / f - damp / (1 - damp), excite, gain, damp)

    # bridge humbucker: pickup-position comb and resonant inductance rolloff
    y = y - 0.6 * _mod_delay(y, 0.12 * SR / f)
    return svf(y, 3800, 1.4, "lp"), gate


def amp(y: np.ndarray, gate: np.ndarray, drive=14.0, tone=5200.0, presence=2200.0,
        mids=6.0) -> np.ndarray:
    """Mid-boost pedal into a two-stage asymmetric tube-ish amp (4x
    oversampled) and a 4x12 cabinet, with a noise gate. Normalized."""
    n = len(y)
    y = y / (np.percentile(np.abs(y), 99) + 1e-9)
    y = peq(butter(y, 250, "high", 1), 900, mids, 0.8)
    fs4 = 4 * SR
    up = signal.resample_poly(y, 4, 1)
    up = np.tanh(drive * up + 0.3) - np.tanh(0.3)
    up = signal.sosfilt(_sos(1, 7000, "low", fs4), up)
    up = np.tanh(3.0 * up)
    x = signal.resample_poly(up, 1, 4)[:n]

    x = butter(x, 80, "high", 2)
    x = peq(x, 110, 4, 1.2)
    x = peq(x, 500, -3, 0.8)
    x = peq(x, presence, 5, 1.0)
    x = peq(x, presence * 1.7, -4, 3.0)
    x = butter(x, tone, "low", 6)
    x *= np.maximum(_smooth(gate, 40), 0.02)
    return x / (np.max(np.abs(x)) + 1e-9)


def guitar_line(notes, drive=14.0, tone=5200.0, **amp_kw) -> np.ndarray:
    """Overdriven legato electric guitar; see _electric_string for `notes`
    (start, dur, midi, flags), with start relative to the returned buffer."""
    n = int((max(s + d for s, d, _, _ in notes) + 0.6) * SR)
    return amp(*_electric_string(notes, n), drive=drive, tone=tone, **amp_kw)


def guitar_chords(strums, drive=6.0, tone=5000.0, strum_time=0.009, **amp_kw) -> np.ndarray:
    """Rhythm guitar: `strums` are (start, dur, midis low->high, flags) with
    flags 'up' (upstroke) and 'mute' (palm mute). Each string is its own
    waveguide, struck in turn across the strum, and rings until it is struck
    again or the chord is released; all strings share one amp, so the
    distortion intermodulates the chord like the real thing."""
    r = rng()
    per_string: dict[int, list] = {}
    for s, d, midis, fl in strums:
        k_n = len(midis)
        speed = strum_time * r.uniform(0.8, 1.25) * (0.6 if "mute" in fl else 1.0)
        for k, m in enumerate(midis):
            order = (k_n - 1 - k) if "up" in fl else k
            off = order * speed
            per_string.setdefault(k, []).append([s + off, d - off, m, set(fl) | {"pick"}])
    end = max(s + d for s, d, _, _ in strums) + 0.6
    n = int(end * SR)
    total, gate = np.zeros(n), np.zeros(n)
    for k, notes in per_string.items():
        notes.sort(key=lambda x: x[0])
        for a, b in zip(notes, notes[1:]):  # ring on until struck again
            if b[0] - (a[0] + a[1]) < 0.06:
                a[1] = b[0] - a[0]
        # upper strings are struck a little softer on downstrokes
        y, g = _electric_string([tuple(x) for x in notes], n)
        total += y * (1.0 - 0.04 * k)
        gate = np.maximum(gate, g)
    return amp(total, gate, drive=drive, tone=tone, **amp_kw)


def twelve_string(midi: float, dur: float, bright=0.6) -> np.ndarray:
    """Clean 12-string course: the string plus its octave (bass courses) or a
    slightly detuned unison (treble courses), the pair struck a hair apart."""
    x = string(midi, dur, sustain=3.0, bright=bright)
    pair = midi + 12 if midi < 55 else midi + 0.08
    y = string(pair, dur, sustain=2.2, bright=bright + 0.2)
    off = int(0.004 * SR)
    x[off:] += (0.55 if midi < 55 else 0.7) * y[: len(x) - off]
    return x


def rock_bass(midi: float, dur: float, vel=0.9) -> np.ndarray:
    """Picked electric bass: a plucked string, a touch of drive, mute at release."""
    x = string(midi, dur + 0.08, sustain=2.5, bright=0.35)
    x = peq(butter(x, 2200, "low", 2), 80, 3, 1.0)
    x = np.tanh(2.2 * x / (np.max(np.abs(x)) + 1e-9))
    hold = int(dur * SR)
    x[hold:] *= np.exp(-np.arange(len(x) - hold) / SR * 60)
    return x * vel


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


# ------------------------------------------------------------ environments

def rain(dur: float, density=1.0) -> np.ndarray:
    """Stereo rain: a hissing bed plus individual drops."""
    n = int(dur * SR)
    chans = []
    for _ in range(2):
        t = np.arange(n) / SR
        bed = svf(noise(n), 2500 + 1200 * np.sin(2 * np.pi * 0.07 * t + rng().random() * 6),
                  0.6, "bp") * 0.25
        bed += butter(noise(n), 400, "low") * 0.15
        drops = np.zeros(n)
        count = int(dur * 120 * density)
        for i in rng().integers(0, max(n - 400, 1), count):
            k = int(rng().integers(60, 300))
            f = rng().uniform(2000, 9000)
            tt = np.arange(k) / SR
            drops[i:i + k] += (np.sin(2 * np.pi * f * tt) * np.exp(-tt * rng().uniform(300, 900))
                               * rng().uniform(0.1, 0.6))
        chans.append(bed + butter(drops, 1500, "high"))
    return np.stack(chans, axis=1)


def waves(dur: float, period=7.0) -> np.ndarray:
    """Stereo slow sea swells."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    chans = []
    for ph in (0.0, 1.3):
        swell = (0.5 - 0.5 * np.cos(2 * np.pi * t / period + ph)) ** 2
        x = svf(noise(n), 300 + 1500 * swell, 0.7, "lp") * swell
        chans.append(x)
    return np.stack(chans, axis=1)


# ------------------------------------------------------------- acoustic band

def piano(midi: float, dur: float, vel=0.7) -> np.ndarray:
    """Additive piano: slightly stretched partials, faster decay for higher
    partials and notes, two-stage decay, string-pair beating, hammer thump.
    `dur` is how long the key (or pedal) is held; the damper follows."""
    f0 = float(midi_hz(midi))
    ring = min(dur, 6.0)
    t = times(ring + 0.4)
    n = len(t)
    x = np.zeros(n)
    inharm = 0.00012 * (f0 / 261.6) ** 0.5
    low = (261.6 / f0) ** 0.6
    for k in range(1, 28):
        fk = k * f0 * np.sqrt(1 + inharm * k * k)
        if fk > 7000:
            break
        amp = k ** -1.15 * np.exp(-(k - 1) * (1.05 - vel) * 0.35)
        d = (0.9 + 0.35 * k) / low
        env = 0.75 * np.exp(-t * d) + 0.25 * np.exp(-t * d * 0.12)
        beat = 0.65 + 0.35 * np.cos(2 * np.pi * (0.3 + 0.15 * k) * t)
        x += amp * env * beat * np.sin(2 * np.pi * fk * t + rng().random() * 6.28)
    x *= np.minimum(t / 0.002, 1)
    x += butter(noise(n), 1200, "low") * np.exp(-t * 90) * 0.15 * vel
    damper = np.where(t < ring, 1.0, np.exp(-(t - ring) * 14))
    return x * damper * vel / 2.2


def acoustic_strum(midis: list[int], dur: float, down=True, vel=0.8) -> np.ndarray:
    """Steel-string strum: plucked strings offset in time, through a body."""
    order = midis if down else midis[::-1]
    n = int((dur + 0.6) * SR)
    x = np.zeros(n)
    for k, m in enumerate(order):
        off = int(k * (0.011 if down else 0.008) * SR)
        s = string(m, (n - off) / SR + 0.01, sustain=2.5, bright=0.55 + 0.3 * vel)
        x[off:] += s[: n - off] * (1 - 0.06 * k)
    x = peq(peq(peq(x, 110, 7, 1.5), 220, 4, 1.4), 2500, 3, 0.8)
    x = butter(butter(x, 70, "high", 2), 9000, "low", 2)
    hold = int(dur * SR)
    x[hold:] *= np.exp(-np.arange(n - hold) / SR * 18)  # next strum / palm mutes it
    return x * vel / (np.max(np.abs(x)) + 1e-9)


def bowed(midi: float, dur: float, prev_midi: float | None = None, vib=0.14,
          attack=0.18, release=0.35, bright=1.0) -> np.ndarray:
    """Cello/viola-like bowed string with portamento, delayed vibrato, bow
    noise and body resonances."""
    env = adsr(dur, attack, 0.3, 0.85, release)
    n = len(env)
    t = np.arange(n) / SR
    start = prev_midi if prev_midi is not None else midi
    p = midi + (start - midi) * np.exp(-t / 0.08 * 3)
    p += vib * np.clip((t - 0.3) / 0.4, 0, 1) * np.sin(2 * np.pi * 5.3 * t)
    f = midi_hz(p)
    x = saw(f) + 0.3 * saw(f * 1.002)
    x = svf(x, np.minimum(f * 9 * bright, 6000), 0.8, "lp")
    x += 0.08 * svf(noise(n), f * 4, 2.0, "bp")  # bow hair
    x = peq(peq(peq(x, 240, 6, 1.2), 650, 3, 1.5), 1600, 4, 1.6)
    x = butter(x, 60, "high", 2)
    return x * env / 3


def string_section(midis: list[int], dur: float, attack=0.6) -> np.ndarray:
    """Slow ensemble strings (stereo)."""
    x = sum(bowed(m + d, dur, vib=0.08, attack=attack, release=1.0, bright=0.7)
            for m in midis for d in (-0.06, 0.06))
    return chorus(x / len(midis), depth_ms=4.0, rate=0.35, mix=0.5)


def organ(midis: list[int], dur: float) -> np.ndarray:
    """Drawbar organ with a slow rotary-speaker shimmer (stereo)."""
    env = adsr(dur, 0.03, 0.1, 1.0, 0.12)
    n = len(env)
    t = np.arange(n) / SR
    x = np.zeros(n)
    for m in midis:
        f = float(midi_hz(m))
        for ratio, a in ((0.5, 0.7), (1, 1.0), (1.5, 0.5), (2, 0.55), (3, 0.25), (4, 0.2)):
            x += a * np.sin(2 * np.pi * f * ratio * t + rng().random() * 6)
    x *= env * (1 + 0.12 * np.sin(2 * np.pi * 0.8 * t)) / (len(midis) * 3)
    return chorus(x, depth_ms=1.5, rate=0.8, mix=0.5)


def brush(accent=1.0) -> np.ndarray:
    """Brushed snare: a swish plus a soft slap."""
    t = times(0.4)
    swish = svf(noise(len(t)), 3500, 0.7, "bp") * np.minimum(t / 0.012, 1) * np.exp(-t * 9)
    slap = np.zeros(len(t))
    s = snare(200)[: len(t)]
    slap[: len(s)] = s * 0.35 * accent
    return 0.6 * swish * (0.6 + 0.4 * accent) + slap
