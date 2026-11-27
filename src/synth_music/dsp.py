"""Core DSP building blocks: oscillators, envelopes, filters and effects.

Everything works on float numpy arrays at a fixed sample rate. Signals are
mono 1-D arrays unless noted; stereo is shape (n, 2).
"""

import numpy as np
from numba import njit
from scipy import signal

SR = 44_100

_rng = np.random.default_rng(0)


def seed(n: int) -> None:
    global _rng
    _rng = np.random.default_rng(n)


def rng() -> np.random.Generator:
    return _rng


def midi_hz(note) -> np.ndarray | float:
    return 440.0 * 2.0 ** ((np.asarray(note, dtype=float) - 69) / 12)


def times(dur: float) -> np.ndarray:
    return np.arange(int(dur * SR)) / SR


def as_array(x, n: int) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    return np.full(n, float(a)) if a.ndim == 0 else a


# ---------------------------------------------------------------- oscillators

@njit(cache=True)
def _blep(t, dt):
    if t < dt:
        t /= dt
        return t + t - t * t - 1.0
    if t > 1.0 - dt:
        t = (t - 1.0) / dt
        return t * t + t + t + 1.0
    return 0.0


@njit(cache=True)
def _osc(freq, shape, pw, phase0):
    """shape 0 = saw, 1 = pulse (width pw), 2 = triangle-ish (integrated pulse)."""
    n = len(freq)
    out = np.empty(n)
    ph = phase0
    tri = 0.0
    for i in range(n):
        dt = freq[i] / 44100.0
        if shape == 0:
            v = 2.0 * ph - 1.0 - _blep(ph, dt)
        else:
            p2 = ph + 1.0 - pw[i]
            if p2 >= 1.0:
                p2 -= 1.0
            v = (2.0 * ph - 1.0 - _blep(ph, dt)) - (2.0 * p2 - 1.0 - _blep(p2, dt))
            if shape == 2:
                tri = 0.999 * tri + 4.0 * dt * v
                v = tri
        out[i] = v
        ph += dt
        if ph >= 1.0:
            ph -= 1.0
    return out


def saw(freq, n: int | None = None, phase: float | None = None) -> np.ndarray:
    f = as_array(freq, n) if n else np.asarray(freq, float)
    p = _rng.random() if phase is None else phase
    return _osc(f, 0, np.zeros(1), p)


def pulse(freq, width=0.5, n: int | None = None, phase: float | None = None) -> np.ndarray:
    f = as_array(freq, n) if n else np.asarray(freq, float)
    p = _rng.random() if phase is None else phase
    return _osc(f, 1, as_array(width, len(f)), p)


def sine(freq, n: int | None = None, phase: float = 0.0) -> np.ndarray:
    f = as_array(freq, n) if n else np.asarray(freq, float)
    return np.sin(2 * np.pi * (np.cumsum(f) / SR + phase))


def noise(n: int) -> np.ndarray:
    return _rng.uniform(-1, 1, n)


# ------------------------------------------------------------------ envelopes

def adsr(gate: float, a=0.005, d=0.1, s=0.7, r=0.1) -> np.ndarray:
    """Gate length in seconds; the release tail is appended after the gate."""
    a, d, r = max(a, 1e-4), max(d, 1e-4), max(r, 1e-4)
    t = times(gate)
    env = np.where(t < a, t / a, s + (1 - s) * np.exp(-(t - a) / (d / 4)))
    level = env[-1] if len(env) else 0.0
    rel = level * np.exp(-times(r) / (r / 6))
    return np.concatenate([env, rel])


def decay(dur: float, rate: float, attack=0.001) -> np.ndarray:
    t = times(dur)
    return np.minimum(t / attack, 1.0) * np.exp(-t * rate)


def fade_edges(x: np.ndarray, fade=0.004) -> np.ndarray:
    k = min(int(fade * SR), len(x) // 2)
    if k:
        ramp = np.linspace(0, 1, k)
        x = x.copy()
        x[:k] *= ramp
        x[-k:] *= ramp[::-1]
    return x


# -------------------------------------------------------------------- filters

@njit(cache=True)
def _svf(x, cutoff, q, mode):
    """Topology-preserving state variable filter with per-sample cutoff/Q.
    mode 0 = lowpass, 1 = bandpass (unity peak), 2 = highpass."""
    out = np.empty_like(x)
    ic1 = 0.0
    ic2 = 0.0
    for i in range(len(x)):
        fc = min(max(cutoff[i], 10.0), 20000.0)
        g = np.tan(np.pi * fc / 44100.0)
        k = 1.0 / q[i]
        a1 = 1.0 / (1.0 + g * (g + k))
        a2 = g * a1
        a3 = g * a2
        v3 = x[i] - ic2
        v1 = a1 * ic1 + a2 * v3
        v2 = ic2 + a2 * ic1 + a3 * v3
        ic1 = 2.0 * v1 - ic1
        ic2 = 2.0 * v2 - ic2
        if mode == 0:
            out[i] = v2
        elif mode == 1:
            out[i] = k * v1
        else:
            out[i] = x[i] - k * v1 - v2
    return out


_MODES = {"lp": 0, "bp": 1, "hp": 2}


def svf(x: np.ndarray, cutoff, q=0.707, mode="lp") -> np.ndarray:
    n = len(x)
    return _svf(np.ascontiguousarray(x, float), as_array(cutoff, n), as_array(q, n), _MODES[mode])


def peq(x: np.ndarray, freq: float, gain_db: float, q=1.0) -> np.ndarray:
    """Peaking EQ (RBJ cookbook biquad)."""
    a_ = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * freq / SR
    alpha = np.sin(w0) / (2 * q)
    b = [1 + alpha * a_, -2 * np.cos(w0), 1 - alpha * a_]
    a = [1 + alpha / a_, -2 * np.cos(w0), 1 - alpha / a_]
    return signal.lfilter(b, a, x)


def butter(x: np.ndarray, freq, kind="low", order=2) -> np.ndarray:
    sos = signal.butter(order, freq, btype=kind, fs=SR, output="sos")
    return signal.sosfilt(sos, x, axis=0)


# -------------------------------------------------------------------- effects

def pan(x: np.ndarray, p: float) -> np.ndarray:
    """Equal-power pan, p in [-1, 1]."""
    ang = (p + 1) * np.pi / 4
    return np.stack([x * np.cos(ang), x * np.sin(ang)], axis=1)


def fairlight(x: np.ndarray, rate=16_000, bits=8) -> np.ndarray:
    """Early-80s sampler grit: sample-and-hold decimation, quantization and a
    soft anti-imaging filter."""
    step = SR / rate
    idx = (np.floor(np.arange(len(x)) / step) * step).astype(int)
    held = x[idx]
    peak = np.max(np.abs(held)) or 1.0
    levels = 2 ** (bits - 1)
    crushed = np.round(held / peak * levels) / levels * peak
    return butter(crushed, rate * 0.45, "low", 4)


@njit(cache=True)
def _mod_delay(x, delay_samples):
    out = np.empty_like(x)
    n = len(x)
    for i in range(n):
        p = i - delay_samples[i]
        j = int(np.floor(p))
        f = p - j
        a = x[j] if 0 <= j < n else 0.0
        b = x[j + 1] if 0 <= j + 1 < n else 0.0
        out[i] = a + (b - a) * f
    return out


def chorus(x: np.ndarray, depth_ms=4.0, rate=0.4, base_ms=12.0, mix=0.5) -> np.ndarray:
    """Mono in, stereo out: two modulated delay taps with opposite LFO phase."""
    t = np.arange(len(x)) / SR
    outs = []
    for ph in (0.0, np.pi):
        d = (base_ms + depth_ms * np.sin(2 * np.pi * rate * t + ph)) * SR / 1000
        outs.append((1 - mix) * x + mix * _mod_delay(np.ascontiguousarray(x, float), d))
    return np.stack(outs, axis=1)


def ping_pong(x: np.ndarray, delay: float, feedback=0.45, taps=8, tone=4000.0) -> np.ndarray:
    """Stereo in, stereo out; only the wet signal is returned."""
    mono = x.mean(axis=1) if x.ndim == 2 else x
    mono = butter(mono, tone, "low")
    d = int(delay * SR)
    out = np.zeros((len(mono), 2), dtype=np.float32)
    for k in range(1, taps + 1):
        s = k * d
        if s >= len(mono):
            break
        out[s:, k % 2] += (feedback ** (k - 1)) * mono[: len(mono) - s]
    return out


def reverb_ir(rt60=2.5, predelay=0.02, damping=0.5, gated: float | None = None) -> np.ndarray:
    """Synthetic stereo impulse response: decorrelated decaying noise that gets
    darker over time. With `gated`, a dense plateau that is cut off abruptly
    (the 80s gated-snare sound)."""
    length = gated + 0.03 if gated else rt60 * 1.2
    t = times(length)
    if gated:
        env = np.where(t < gated, 1.0 - 0.3 * t / gated, np.exp(-(t - gated) * 300))
    else:
        env = np.exp(-6.9 * t / rt60)
    chans = []
    for _ in range(2):
        n = noise(len(t)) * env
        bright = n
        dark = butter(n, 1500, "low")
        w = np.clip(t / length * (1 + damping), 0, 1)
        chans.append((1 - w) * bright + w * dark)
    ir = np.stack(chans, axis=1)
    ir = np.concatenate([np.zeros((int(predelay * SR), 2)), ir])
    return ir / np.sqrt(np.sum(ir**2) / 2)


def convolve_stereo(x: np.ndarray, ir: np.ndarray) -> np.ndarray:
    mono = x.mean(axis=1) if x.ndim == 2 else x
    out = np.stack([signal.oaconvolve(mono, ir[:, c])[: len(mono)] for c in range(2)], axis=1)
    return out.astype(np.float32)


@njit(cache=True)
def _envelope(x, att, rel):
    out = np.empty_like(x)
    e = 0.0
    for i in range(len(x)):
        v = abs(x[i])
        e = att * e + (1 - att) * v if v > e else rel * e + (1 - rel) * v
        out[i] = e
    return out


def compress(x: np.ndarray, threshold_db=-18.0, ratio=3.0, attack=0.005, release=0.12) -> np.ndarray:
    """Feed-forward peak compressor (mono)."""
    env = _envelope(np.ascontiguousarray(x, float), np.exp(-1 / (attack * SR)),
                    np.exp(-1 / (release * SR)))
    thr = 10 ** (threshold_db / 20)
    gain = np.where(env > thr, (np.maximum(env, 1e-9) / thr) ** (1 / ratio - 1), 1.0)
    return x * gain


def soft_clip(x: np.ndarray, drive=1.0) -> np.ndarray:
    return np.tanh(x * drive) / np.tanh(drive)


def master(x: np.ndarray, fade_out=3.0) -> np.ndarray:
    """Rumble filter, loudness push into a soft clipper, fade-out, -0.4 dB peak."""
    x = butter(x, 25, "high", 2)
    x = x / np.percentile(np.abs(x), 99.95)
    x = soft_clip(x * 0.9, 1.3)
    fade = np.ones(len(x))
    k = int(fade_out * SR)
    fade[-k:] = np.linspace(1, 0, k) ** 2
    x = x * fade[:, None]
    return (0.95 * x / np.max(np.abs(x))).astype(np.float32)


# ---------------------------------------------------------------------- mixer

class Mixer:
    """Stereo mix bus with reverb, gated-reverb and delay sends."""

    def __init__(self, seconds: float):
        n = int(seconds * SR)
        self.dry = np.zeros((n, 2), np.float32)
        self.sends = {k: np.zeros((n, 2), np.float32) for k in ("hall", "gate", "delay")}
        self.events: list[dict] = []

    def add(self, x, t: float, gain=1.0, pan_pos=0.0, hall=0.0, gate=0.0, delay=0.0,
            event: dict | None = None):
        """Mix `x` in at time `t`. `event` (e.g. {"kind": "snare"}) logs what
        was played, for animation; its time, length, gain and pan are filled in."""
        if event is not None:
            self.mark(t, len(x) / SR, gain=gain, pan=pan_pos, **event)
        if x.ndim == 1:
            x = pan(x, pan_pos)
        i = int(t * SR)
        if i >= len(self.dry) or i + len(x) <= 0:
            return
        if i < 0:
            x, i = x[-i:], 0
        x = (x[: len(self.dry) - i] * gain).astype(np.float32)
        j = i + len(x)
        self.dry[i:j] += x
        for name, amt in (("hall", hall), ("gate", gate), ("delay", delay)):
            if amt:
                self.sends[name][i:j] += x * amt

    def mark(self, t: float, dur: float, **data):
        """Log an event without adding audio (e.g. one note of a rendered line)."""
        self.events.append({"t": round(float(t), 4), "dur": round(float(dur), 4), **data})

    def render(self, delay_time: float, hall_rt60=3.0) -> np.ndarray:
        out = self.dry.copy()
        dly = ping_pong(self.sends["delay"], delay_time)
        # delay feeds the hall too, so echoes sit in the same space
        out += dly
        out += convolve_stereo(self.sends["hall"] + 0.3 * dly, reverb_ir(hall_rt60, 0.03))
        out += convolve_stereo(self.sends["gate"], reverb_ir(gated=0.22, predelay=0.005))
        return out
