# Guitar Audio

This project listens to my guitar through the laptop mic and names the chord I'm playing, live in the terminal.
It recognizes the open chords in standard tuning: C, A, G, E, D, Am, Em and Dm.

```
  C (C major)   89% match   next guess: Em 75%
  chord notes:  C  E  G     heard:  E  C
```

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
2. **Chroma**: librosa turns that audio into 12 numbers, one per note name (C, C#, D and so on up to B), ignoring the octave.
3. **Match**: `music.py` compares those 12 numbers against a template for every chord and picks the closest one.
   The templates are generated, not typed out.
   C major is C, E and G switched on, and shifting that pattern gives the other 11 keys.
4. **Sticky chord**: a chord loses its fretted notes first as it rings out.
   E major fades to just E and B, which fits E and Em equally, so the raw answer flickers.
   Between strums, the current chord stays until another one wins by a clear margin.
   Right after a strum, the best match wins straight away.

## Run it

You need Python 3.14 (I tested on macOS with the built-in mic).

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python listen.py
```

macOS asks for microphone access the first time.
Use a clean tone, because distortion adds overtones that look like extra notes.

## Test it

```
.venv/bin/python test_music.py
```

The test builds fake strums from the real chord shapes (x32010 for C, and so on) and checks that each one is named correctly.
It also checks the sticky chord and the strum detection.

## Adjust the settings

| Setting | File | Raise it if | Lower it if |
|---|---|---|---|
| `SILENCE_RMS` | `audio.py` | room noise shows up as chords | quiet strums show as silence |
| `STRUM_JUMP` | `audio.py` | the chord changes when you didn't strum | quick strums get missed |
| `MIN_SCORE` | `listen.py` | wrong chords show up | real chords show as `?` |
| `switch_margin` | `music.py` | a ringing chord still flickers | it's slow to change chords |

## What's next

- Single notes, including the octave.
- More chord types (7, maj7, sus and others) and a bass note tiebreaker.
- A webcam side with MediaPipe hand tracking, to tell apart the same chord played in different places on the neck.
