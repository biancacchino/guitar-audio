"""Checks chord naming end to end on fake guitar audio, so it fails if the music logic or chroma breaks.
Run: .venv/bin/python test_music.py"""

import numpy as np

from audio import NOTE_CONFIDENCE, SAMPLE_RATE, chroma_of, is_new_strum, note_with_octave, track_pitch
from music import STANDARD_TUNING, StickyChord, chord_notes, fretted_notes, midi_to_name, name_chord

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
    assert sticky.update(["E", "Em"], np.array([0.90, 0.80])) == "E"
    assert sticky.update(["E", "Em"], np.array([0.84, 0.86])) == "E"
    assert sticky.update(["E", "Em"], np.array([0.70, 0.90])) == "Em"
    sticky.reset()
    assert sticky.update(["E", "Em"], np.array([0.84, 0.86])) == "Em"
    # Right after a strum a small lead is enough (E only beats Em by a few points when freshly strummed).
    assert sticky.update(["E", "Em"], np.array([0.88, 0.85]), new_strum=True) == "E"

    # Notes vs chords: a steady pitch after a strum is a note; between strums a chord never becomes a note,
    # and a note holds while it fades, changing only to another steady pitch.
    sticky = StickyChord()
    assert sticky.update(["D", "Dm"], np.array([0.9, 0.8])) == "D"
    assert sticky.update(["D", "Dm"], np.array([0.9, 0.8]), steady_note="D note") == "D"
    assert sticky.update(["D", "Dm"], np.array([0.9, 0.8]), new_strum=True, steady_note="D note") == "D note"
    sticky.reset()
    sticky.update(["E", "Em"], np.array([0.9, 0.8]), steady_note="E note")
    assert sticky.update(["E", "Em"], np.array([0.95, 0.7])) == "E note"
    assert sticky.update(["E", "Em"], np.array([0.95, 0.7]), steady_note="F note") == "F note"

    # Strum detection: a new chord landing on top of a ringing note is a strum; steady sound is not.
    g_note = fake_strum([55], seconds=0.5)
    e_chord = fake_strum(fretted_notes(OPEN_CHORDS["E"]), seconds=0.1)
    assert is_new_strum(np.concatenate([g_note[: -len(e_chord)], g_note[-len(e_chord) :] + e_chord]))
    assert not is_new_strum(g_note)

    for expected, shape in OPEN_CHORDS.items():
        chord, score = name_chord(chroma_of(fake_strum(fretted_notes(shape))))
        print(f"{expected:<3} -> {chord:<3} ({score:.2f})")
        assert chord == expected, f"{expected} was named {chord}"
        assert track_pitch(fake_strum(fretted_notes(shape)))[0] < NOTE_CONFIDENCE, f"{expected} chord passed as a note"

    # Single notes: each open string and a fretted note on it is heard as one steady pitch, with the right octave.
    for open_note in STANDARD_TUNING:
        for midi_note in [open_note, open_note + 5]:
            expected = midi_to_name(midi_note)
            confidence, played_midi = track_pitch(fake_strum([midi_note]))
            assert confidence > NOTE_CONFIDENCE, f"{expected} wasn't heard as one steady pitch"
            assert note_with_octave(expected.rstrip("0123456789"), played_midi) == expected, f"{expected}: wrong octave"

    # A laptop mic barely picks up the fundamental, so a lone E3 looks like an E major chord to chroma.
    # That's why notes come from pitch tracking: it still hears one steady E3.
    t = np.arange(SAMPLE_RATE // 2) / SAMPLE_RATE
    thin_e3 = sum(np.sin(2 * np.pi * 164.8 * h * t) * (0.2 if h == 1 else 1 / h**0.5) for h in range(1, 9))
    thin_e3 = (thin_e3 / np.abs(thin_e3).max() * 0.5).astype(np.float32)
    assert name_chord(chroma_of(thin_e3))[0] == "E"
    confidence, played_midi = track_pitch(thin_e3)
    assert confidence > NOTE_CONFIDENCE and note_with_octave("E", played_midi) == "E3"
    assert chord_notes("E note") == ["E"]

    # Room check: a key click during the quiet second must not push the silence cutoff up.
    import audio

    class FakeMic(audio.MicListener):
        def __init__(self, samples):  # skip opening the real mic
            self.silence_rms = audio.SILENCE_RMS
            self.buffer, self.filled = samples.astype(np.float32), len(samples)

        def _pull(self):
            pass

    rng = np.random.default_rng(0)
    quiet = rng.normal(0, 0.004, SAMPLE_RATE // 2)
    quiet[3000:4500] += rng.normal(0, 0.2, 1500)
    mic = FakeMic(quiet)
    mic.measure_room()
    assert mic.silence_rms < 0.02, f"a brief click set the silence cutoff to {mic.silence_rms:.3f}"
    mic = FakeMic(rng.normal(0, 0.03, SAMPLE_RATE // 2))
    assert mic.measure_room()[1] and mic.silence_rms == audio.MAX_SILENCE_RMS
    print("all good")
