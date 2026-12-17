"""Checks chord naming end to end on fake guitar audio, so it fails if the music logic or chroma breaks.
Run: .venv/bin/python test_music.py"""

import numpy as np

from audio import SAMPLE_RATE, chroma_of, is_new_strum
from music import StickyChord, chord_notes, fretted_notes, name_chord

# Open chord shapes, low E string first. None = muted.
OPEN_CHORDS = {
    "C": [None, 3, 2, 0, 1, 0],
    "A": [None, 0, 2, 2, 2, 0],
    "G": [3, 2, 0, 0, 0, 3],
    "E": [0, 2, 2, 1, 0, 0],
    "D": [None, None, 0, 2, 3, 2],
    "Am": [None, 0, 2, 2, 1, 0],
    "Em": [0, 2, 2, 0, 0, 0],
    "Dm": [None, None, 0, 2, 3, 1],
}


def fake_strum(midi_notes, seconds=0.5):
    """Sum of plucked-string-ish tones: each note has overtones that fade, like a real string."""
    t = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
    audio = np.zeros_like(t)
    for note in midi_notes:
        freq = 440 * 2 ** ((note - 69) / 12)
        for harmonic in range(1, 6):
            audio += np.sin(2 * np.pi * freq * harmonic * t) / harmonic
    return (audio / np.abs(audio).max() * 0.5).astype(np.float32)


if __name__ == "__main__":
    # Clean template math first.
    assert name_chord(np.array([1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0.0]))[0] == "C"
    assert name_chord(np.array([0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1.0]))[0] == "Em"
    assert chord_notes("Am") == ["A", "C", "E"]
    assert chord_notes("F#m") == ["F#", "A", "C#"]

    # Sticky chord: a near-tie (E fading to just E and B) keeps E; a clear win switches.
    sticky = StickyChord(switch_margin=0.05)
    assert sticky.update(["E", "Em"], np.array([0.90, 0.80]))[0] == "E"
    assert sticky.update(["E", "Em"], np.array([0.84, 0.86]))[0] == "E"
    assert sticky.update(["E", "Em"], np.array([0.70, 0.90]))[0] == "Em"
    sticky.reset()
    assert sticky.update(["E", "Em"], np.array([0.84, 0.86]))[0] == "Em"
    # Right after a strum a small lead is enough (E only beats Em by a few points when freshly strummed).
    assert sticky.update(["E", "Em"], np.array([0.88, 0.85]), new_strum=True)[0] == "E"

    # Strum detection: a loud chunk after a quiet one is a strum; steady sound is not.
    quiet_then_loud = np.concatenate([np.full(SAMPLE_RATE, 0.01), np.full(SAMPLE_RATE // 8, 0.3)])
    assert is_new_strum(quiet_then_loud)
    assert not is_new_strum(np.full(SAMPLE_RATE, 0.3))

    for expected, shape in OPEN_CHORDS.items():
        chord, score = name_chord(chroma_of(fake_strum(fretted_notes(shape))))
        print(f"{expected:<3} -> {chord:<3} ({score:.2f})")
        assert chord == expected, f"{expected} was named {chord}"
    print("all good")
