"""Chord symbols, voicings and the scales that go with them.

Chords are written 'Root:quality', e.g. 'Eb:maj7#11', 'F#:m11', 'G:7alt'.
"""

import numpy as np

PITCH_CLASS = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5,
               "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11}

SCALES = {
    "ionian": [0, 2, 4, 5, 7, 9, 11],
    "lydian": [0, 2, 4, 6, 7, 9, 11],
    "dorian": [0, 2, 3, 5, 7, 9, 10],
    "phrygian": [0, 1, 3, 5, 7, 8, 10],
    "mixolydian": [0, 2, 4, 5, 7, 9, 10],
    "aeolian": [0, 2, 3, 5, 7, 8, 10],
    "lydian_aug": [0, 2, 4, 6, 8, 9, 11],
    "altered": [0, 1, 3, 4, 6, 8, 10],
    "diminished": [0, 1, 3, 4, 6, 7, 9, 10],
    "whole_tone": [0, 2, 4, 6, 8, 10],
}

# quality -> (voicing intervals above the root, matching scale). Voicings are
# spread guitar-style with close clusters at the top.
QUALITIES = {
    "maj7#11": ([0, 7, 11, 14, 18], "lydian"),
    "maj9": ([0, 7, 11, 14, 16], "ionian"),
    "m11": ([0, 7, 10, 14, 17], "dorian"),
    "maj7#5": ([0, 8, 11, 14, 18], "lydian_aug"),
    "7alt": ([0, 10, 13, 16, 20], "altered"),
    "susb9": ([0, 7, 10, 13, 17], "phrygian"),
    "7b9": ([0, 10, 13, 16, 19], "diminished"),
    "13sus": ([0, 7, 10, 17, 21], "mixolydian"),
    "aug9": ([0, 4, 8, 10, 14], "whole_tone"),
}


def parse(chord: str) -> tuple[int, str]:
    root, quality = chord.split(":")
    return PITCH_CLASS[root], quality


def root_midi(chord: str, low: int) -> int:
    """The chord root placed in the octave starting at `low`."""
    pc, _ = parse(chord)
    return low + (pc - low) % 12


def voicing(chord: str, low=50) -> list[int]:
    intervals, _ = QUALITIES[parse(chord)[1]]
    r = root_midi(chord, low)
    return [r + i for i in intervals]


def scale_notes(chord: str, lo: int, hi: int, shift=0) -> np.ndarray:
    """All notes of the chord's scale between lo and hi (inclusive)."""
    pc, q = parse(chord)
    pcs = {(pc + s + shift) % 12 for s in SCALES[QUALITIES[q][1]]}
    return np.array([m for m in range(lo, hi + 1) if m % 12 in pcs])


def color_tones(chord: str) -> set[int]:
    """Pitch classes of the chord's colour tones (everything but root and fifth)."""
    pc, q = parse(chord)
    return {(pc + i) % 12 for i in QUALITIES[q][0] if i % 12 not in (0, 7)}
