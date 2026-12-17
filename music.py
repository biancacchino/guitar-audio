"""Music theory helpers. No audio or camera code here, so it's easy to test."""

import numpy as np

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# MIDI note numbers per string, low string first. Changing tuning means changing this list.
STANDARD_TUNING = [40, 45, 50, 55, 59, 64]  # E2 A2 D3 G3 B3 E4

# Intervals in semitones above the root. Adding a chord type is one line here.
CHORD_QUALITIES = {
    "": (0, 4, 7),  # major
    "m": (0, 3, 7),
    "7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11),
    "m7": (0, 3, 7, 10),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    "dim": (0, 3, 6),
    "aug": (0, 4, 8),
}

# The MVP only needs open major and minor chords. Fewer choices means fewer mix-ups.
MVP_QUALITIES = ["", "m"]


def midi_to_name(midi_note):
    return f"{NOTE_NAMES[midi_note % 12]}{midi_note // 12 - 1}"


def fretted_notes(frets, tuning=STANDARD_TUNING):
    """Turn a shape like [None, 3, 2, 0, 1, 0] (x32010) into MIDI notes. None = muted string."""
    return [open_note + fret for open_note, fret in zip(tuning, frets) if fret is not None]


def build_templates(qualities):
    """One 12-slot template per (root, quality). C major is [1,0,0,0,1,0,0,1,0,0,0,0]; rolling it gives the other 11 keys."""
    names, templates = [], []
    for quality in qualities:
        c_rooted = np.zeros(12)
        c_rooted[list(CHORD_QUALITIES[quality])] = 1
        for root in range(12):
            names.append(NOTE_NAMES[root] + quality)
            templates.append(np.roll(c_rooted, root))
    templates = np.array(templates)
    # Normalize rows so a 4-note chord isn't favoured just for having more notes.
    return names, templates / np.linalg.norm(templates, axis=1, keepdims=True)


def chord_scores(chroma, qualities=MVP_QUALITIES):
    """Cosine similarity between the chroma and every chord template. Returns (names, scores)."""
    names, templates = build_templates(qualities)
    chroma = chroma / (np.linalg.norm(chroma) + 1e-9)
    return names, templates @ chroma


def chord_notes(name):
    """'Am' -> ['A', 'C', 'E'], root first."""
    root_length = 2 if name[1:2] == "#" else 1
    root = NOTE_NAMES.index(name[:root_length])
    return [NOTE_NAMES[(root + interval) % 12] for interval in CHORD_QUALITIES[name[root_length:]]]


def name_chord(chroma, qualities=MVP_QUALITIES):
    names, scores = chord_scores(chroma, qualities)
    best = int(np.argmax(scores))
    return names[best], float(scores[best])


class StickyChord:
    """Stops flicker while a chord rings out, without slowing down real chord changes.

    While ringing, a chord loses its fretted notes first (E major fades to just E and B, which fits
    E and Em equally), so the raw best match flips on tiny differences. So between strums the current
    chord stays until another beats it by switch_margin. Right after a strum there's no stickiness
    until the audio window is all new sound, because some chords (E vs Em) only differ by a few points."""

    def __init__(self, switch_margin=0.05, fresh_updates=5):
        self.switch_margin = switch_margin
        self.fresh_updates = fresh_updates  # 0.5 s window / 0.1 s per update = 5
        self.fresh_left = 0
        self.current = None

    def update(self, names, scores, new_strum=False):
        """Returns (chord, its score) after applying the stickiness."""
        if new_strum:
            self.fresh_left = self.fresh_updates
        best = int(np.argmax(scores))
        if self.current is None or self.fresh_left > 0:
            self.current = names[best]
        elif scores[best] - scores[names.index(self.current)] > self.switch_margin:
            self.current = names[best]
        self.fresh_left = max(0, self.fresh_left - 1)
        return self.current, float(scores[names.index(self.current)])

    def reset(self):
        """Call on silence, so the next strum is judged fresh."""
        self.current = None
