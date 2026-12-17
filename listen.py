"""Audio-only chord detector. Run it, strum, and watch the terminal. Ctrl+C to stop."""

import os
import sys
import time

import numpy as np

from audio import NOTE_CONFIDENCE, MicListener, note_with_octave, track_pitch
from music import NOTE_NAMES, NOTE_SUFFIX, StickyChord, chord_notes, chord_scores, is_single_note

MIN_SCORE = 0.75  # below this the match is too weak to trust; tune after testing with your guitar
HEARD_LEVEL = 0.5  # a note counts as "heard" if it's at least half as loud as the loudest one

QUALITY_WORDS = {"": "major", "m": "minor"}


def describe(name, played_midi):
    """'Am' -> 'Am (A minor)'. 'E note' -> 'E2 (single note)', using the played pitch for the octave."""
    root = name[:2] if name[1:2] == "#" else name[:1]
    if is_single_note(name):
        return f"{note_with_octave(root, played_midi)} (single note)"
    quality = name[len(root):]
    return f"{name} ({root} {QUALITY_WORDS.get(quality, quality)})"


def heard_notes(chroma, chord):
    """Notes the mic picked up, loudest first. Notes not in the chord go in brackets (usually overtones)."""
    in_chord = set(chord_notes(chord))
    loud_first = np.argsort(chroma)[::-1]
    heard = [NOTE_NAMES[i] for i in loud_first if chroma[i] >= HEARD_LEVEL * chroma.max()]
    return "  ".join(note if note in in_chord else f"({note})" for note in heard)


# Colors only when printing to a real terminal, and never when NO_COLOR is set (https://no-color.org).
USE_COLOR = sys.stdout.isatty() and "NO_COLOR" not in os.environ
GREEN, CYAN, YELLOW, DIM, BOLD = "32", "36", "33", "2", "1"


def paint(text, *styles):
    return f"\033[{';'.join(styles)}m{text}\033[0m" if USE_COLOR else text


def bar(fraction, width=12):
    filled = round(max(0.0, min(1.0, fraction)) * width)
    return "█" * filled + "░" * (width - filled)


PANEL_HEIGHT = 4  # every panel is padded to this many lines so the redraw always lands in the same place
LABEL_WIDTH = 14


def row(label, value):
    return f"            {paint(label.ljust(LABEL_WIDTH), DIM)}{value}"


def chord_panel(name, score, runner_up, runner_up_score, chroma):
    return [
        f"  {paint('● CHORD', BOLD, GREEN)}   {paint(describe(name, None), BOLD)}   {score:.0%} match {paint(bar(score), GREEN)}",
        row("notes in it", "  ".join(chord_notes(name))),
        row("heard", heard_notes(chroma, name)),
        row("next guess", f"{runner_up} {runner_up_score:.0%}"),
    ]


def note_panel(name, note_midi, confidence, chroma):
    return [
        f"  {paint('● NOTE', BOLD, CYAN)}    {paint(describe(name, note_midi).split(' (')[0], BOLD)}   {confidence:.0%} sure {paint(bar(confidence), CYAN)}",
        row("heard", heard_notes(chroma, name)),
    ]


def unsure_panel(name, score, chroma):
    return [
        f"  {paint('? NOT SURE', BOLD, YELLOW)}   best guess {name} at {score:.0%} {paint(bar(score), YELLOW)}",
        row("heard", heard_notes(chroma, name)),
    ]


def silence_panel(last):
    return [f"  {paint('○ listening...', DIM)}", row("last", last) if last else ""]


def show(lines):
    """Redraw the panel in place: jump up PANEL_HEIGHT lines and overwrite them, instead of scrolling."""
    lines = (lines + [""] * PANEL_HEIGHT)[:PANEL_HEIGHT]
    print(f"\033[{PANEL_HEIGHT}F" + "\n".join(line + "\033[K" for line in lines), flush=True)


def main():
    with MicListener() as mic:
        print("Stay quiet for a second while I measure the room...")
        room_rms, too_loud = mic.measure_room()
        print(f"Room noise {room_rms:.3f}, silence below {mic.silence_rms:.3f}.")
        if too_loud:
            print(paint("The room is loud, so background noise may show up as notes. Restart when it's quieter.", YELLOW))
        print("Listening... strum a chord or pick a note. Notes in (brackets) were heard but aren't in the chord.")
        print("\n" * PANEL_HEIGHT, end="")
        last = None  # what was last shown, e.g. "C (C major), a chord"
        note_midi = None  # last steady pitch, so a fading note keeps its octave
        sticky = StickyChord()
        while True:
            samples, chroma, new_strum = mic.latest()
            if chroma is None:
                sticky.reset()
                show(silence_panel(last))
                time.sleep(0.1)
                continue
            names, scores = chord_scores(chroma)
            confidence, played_midi = track_pitch(samples)
            steady_note = None
            if confidence > NOTE_CONFIDENCE:
                note_midi = played_midi
                steady_note = NOTE_NAMES[round(played_midi) % 12] + NOTE_SUFFIX
            shown = sticky.update(names, scores, new_strum, steady_note)
            if is_single_note(shown):
                last = f"{describe(shown, note_midi).split(' (')[0]}, a single note"
                show(note_panel(shown, note_midi, confidence, chroma))
            else:
                score = scores[names.index(shown)]
                runner_up = next(i for i in np.argsort(scores)[::-1] if names[i] != shown)
                if score < MIN_SCORE:
                    show(unsure_panel(shown, score, chroma))
                else:
                    last = f"{describe(shown, None)}, a chord"
                    show(chord_panel(shown, score, names[runner_up], scores[runner_up], chroma))
            time.sleep(0.1)


if __name__ == "__main__":
    main()
