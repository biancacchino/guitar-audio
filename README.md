# Guitar Audio

This project listens to my guitar through the laptop mic and names the chord or single note I'm playing, live in the terminal.
It recognizes the open chords in standard tuning (C, A, G, E, D, Am, Em and Dm) and single notes with their octave, like G3.

```
  ● CHORD   C (C major)   96% match ████████████
            notes in it   C  E  G
            heard         E  C  G
            next guess    Am 75%

  ● NOTE    E3   84% sure ██████████░░
            heard         E
```

The panel is green for a chord, cyan for a single note, and yellow when it isn't sure.
Set `NO_COLOR=1` to turn colors off.

## How it works

```mermaid
flowchart LR
    mic[Laptop mic] --> buffer
    buffer["<b>1. Buffer</b><br>audio.py<br>last 0.5 s of sound"] --> chroma
    chroma["<b>2. Chroma</b><br>audio.py<br>12 numbers, one per note name"] --> match
    match["<b>3. Match</b><br>music.py<br>closest chord template"] --> sticky
    sticky["<b>4. Sticky chord</b><br>music.py<br>no flicker while it rings"] --> screen[listen.py]
```

1. **Buffer**: `audio.py` keeps the last 0.5 seconds of mic audio.
   That is long enough to catch the low E string and short enough to feel live.
   The mic records in its own process, because the analysis starved it of time and lost about a fifth of the audio when both ran in one process.
2. **Chroma**: librosa turns that audio into 12 numbers, one per note name (C, C#, D and so on up to B), ignoring the octave.
3. **Match**: `music.py` compares those 12 numbers against a template for every chord and picks the closest one.
   The templates are generated, not typed out.
   C major is C, E and G switched on, and shifting that pattern gives the other 11 keys.
   Single notes skip this step.
   A string's overtones are its octave, 5th and major 3rd, so a lone E looks just like an E major chord here.
   Instead, pyin (a pitch tracker in librosa) checks for one steady pitch, and if it finds one, that pitch is the note and its octave.
4. **Sticky chord**: a chord loses its fretted notes first as it rings out.
   E major fades to just E and B, which fits E and Em equally, so the raw answer flickers.
   Between strums, the current chord stays until another one wins by a clear margin, and a chord can't turn into a single note.
   A single note stays while it fades, because pyin loses it near the end.
   That second rule matters because a fading D chord looks like a lone D: the chord's other notes are D's own overtones.
   Right after a strum, the best match wins straight away.
   A strum is new energy at new pitches (spectral flux) rather than a jump in volume, so a soft strum over a ringing note still counts.

## Run it

You need Python 3.14 (I tested on macOS with the built-in mic).

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python listen.py
```

macOS asks for microphone access the first time.
Stay quiet for the first second while it measures your room, so a fan or electrical hum isn't mistaken for a note.
Use a clean tone, because distortion adds overtones that look like extra notes.

## Test it

```
.venv/bin/python test_music.py
```

The test builds fake strums from the real chord shapes (x32010 for C, and so on) and checks that each one is named correctly.
It also plays each open string and a fretted note on it, and checks the note name and octave, including a note with almost no fundamental, like a laptop mic hears it.
Then it checks the sticky chord and the strum detection.

## Adjust the settings

| Setting | File | Raise it if | Lower it if |
|---|---|---|---|
| `ROOM_NOISE_HEADROOM` | `audio.py` | room noise shows up as chords or notes | quiet strums show as silence |
| `STRUM_FLUX` | `audio.py` | the chord changes when you didn't strum | quick strums get missed |
| `NOTE_CONFIDENCE` | `audio.py` | chords show up as single notes | single notes show up as chords |
| `MIN_SCORE` | `listen.py` | wrong chords show up | real chords show as `?` |
| `switch_margin` | `music.py` | a ringing chord still flickers | it's slow to change chords |

## What's next

- More chord types (7, maj7, sus and others) and a bass note tiebreaker.
- A webcam side with MediaPipe hand tracking, to tell apart the same chord played in different places on the neck.
