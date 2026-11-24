"""Song form: a list of sections with per-bar chords and changing meters."""

from bisect import bisect_right
from dataclasses import dataclass


@dataclass(frozen=True)
class Bar:
    index: int     # bar number in the song
    start: float   # seconds
    steps: int     # 16th notes in this bar (16 = 4/4, 14 = 7/8, ...)
    section: str
    i: int         # bar number within its section
    chord: str


class Timeline:
    def __init__(self, bpm: float, form: list[tuple[str, list[str], int, int]]):
        """`form` entries are (section name, chords cycled one per bar, bars, steps per bar)."""
        self.beat = 60 / bpm
        self.s16 = self.beat / 4
        self.bars: list[Bar] = []
        t = 0.0
        for name, chords, n, steps in form:
            for i in range(n):
                self.bars.append(Bar(len(self.bars), t, steps, name, i, chords[i % len(chords)]))
                t += steps * self.s16
        self.end = t
        self._starts = [b.start for b in self.bars]

    def at(self, bar: int, step: float = 0.0) -> float:
        start = self.bars[bar].start if bar < len(self.bars) else self.end
        return start + step * self.s16

    def bar_dur(self, bar: int) -> float:
        return self.bars[bar].steps * self.s16

    def section(self, name: str) -> list[Bar]:
        return [b for b in self.bars if b.section == name]

    def span(self, name: str) -> tuple[float, float]:
        bars = self.section(name)
        return bars[0].start, bars[-1].start + bars[-1].steps * self.s16

    def chord_at(self, t: float) -> str:
        return self.bars[max(bisect_right(self._starts, t) - 1, 0)].chord
