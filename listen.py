"""Audio-only chord detector. Run it, strum, and watch the terminal. Ctrl+C to stop."""

import time

import numpy as np

from audio import MicListener
from music import NOTE_NAMES, StickyChord, chord_notes, chord_scores

MIN_SCORE = 0.75  # below this the match is too weak to trust; tune after testing with your guitar
HEARD_LEVEL = 0.5  # a note counts as "heard" if it's at least half as loud as the loudest one

QUALITY_WORDS = {"": "major", "m": "minor"}


def describe(name):
    """'Am' -> 'Am (A minor)'."""
    root = name[:2] if name[1:2] == "#" else name[:1]
    quality = name[len(root):]
    return f"{name} ({root} {QUALITY_WORDS.get(quality, quality)})"


def heard_notes(chroma, chord):
    """Notes the mic picked up, loudest first. Notes not in the chord go in brackets (usually overtones)."""
    in_chord = set(chord_notes(chord))
    loud_first = np.argsort(chroma)[::-1]
    heard = [NOTE_NAMES[i] for i in loud_first if chroma[i] >= HEARD_LEVEL * chroma.max()]
    return "  ".join(note if note in in_chord else f"({note})" for note in heard)


def show(line1, line2):
    # Jump up two lines and overwrite them, so the display stays in place instead of scrolling.
    print(f"\033[2F{line1}\033[K\n{line2}\033[K", flush=True)


def main():
    with MicListener() as mic:
        print("Listening... strum a chord. Notes in (brackets) were heard but aren't in the chord.\n\n")
        last_chord = None
        sticky = StickyChord()
        while True:
            chroma, new_strum = mic.latest()
            if chroma is None:
                sticky.reset()
                show("  (silence)", f"  last chord: {describe(last_chord)}" if last_chord else "")
            else:
                names, scores = chord_scores(chroma)
                chord, score = sticky.update(names, scores, new_strum)
                runner_up = next(i for i in np.argsort(scores)[::-1] if names[i] != chord)
                if score < MIN_SCORE:
                    show(f"  ?  not sure (best guess {describe(chord)}, {score:.0%})", f"  heard:  {heard_notes(chroma, chord)}")
                else:
                    last_chord = chord
                    show(
                        f"  {describe(chord)}   {score:.0%} match   next guess: {names[runner_up]} {scores[runner_up]:.0%}",
                        f"  chord notes:  {'  '.join(chord_notes(chord))}     heard:  {heard_notes(chroma, chord)}",
                    )
            time.sleep(0.1)


if __name__ == "__main__":
    main()
