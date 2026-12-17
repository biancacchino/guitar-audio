# Guitar chord detector (audio + camera)

Goal: name the chord or note I'm playing, live, from mic + webcam.
MVP: standard tuning, open chords (C, A, G, E, D, Am, Em, Dm).
Later: any chord, any note, any tuning.

## Design rule that keeps it scalable
- Never hardcode chord names as the "truth". Work in notes.
- Audio outputs pitch classes (which of the 12 notes are ringing).
- Camera eventually outputs (string, fret) per finger, then `note = tuning[string] + fret`.
- A naming function turns a set of notes into a chord name, using templates generated from rules (12 roots x qualities), not a hand-typed list.
- Tuning is one list, e.g. `STANDARD = [40, 45, 50, 55, 59, 64]` (MIDI numbers, low E to high E).
- Handedness is one flag. Left-handed: mirror the frame (`cv2.flip(frame, 1)`) before anything else, so all later code only handles right-handed.
- Guitar type doesn't change code. Clean tone only for detection (distortion adds fake notes).

## Setup
- Laptop webcam + built-in mic.
- Electric: plug in through the GP-180's USB audio if it supports it, else use an amp near the mic.

## Steps

- [x] 0. Setup: venv (Python 3.14 works, mediapipe included), install numpy, sounddevice, librosa, opencv-python, mediapipe, scikit-learn.
  - Verify: script prints mic volume as I play; a webcam window opens.
- [x] 1. Live chroma (code done, needs a real-guitar check) from the mic (sounddevice stream, 0.5 s windows).
  - Verify: play open low E, the E bar is highest. Play A string, A is highest.
- [x] 2. Chord naming (synthetic test passes, needs a real-guitar check) from chroma: generate templates for all roots and qualities, pick best match by cosine similarity.
  - Verify: one assert-based test with fake chroma (C+E+G -> "C"). Then play the 8 MVP chords, it names each one.
- [x] 3. Single notes: `librosa.pyin` decides note vs chord (one steady pitch = note) and gives the octave. Chroma can't, because a note's overtones form a major chord. Checked speaker-to-mic; needs a real-guitar check.
  - Verify: play each open string, it prints E2 A2 D3 G3 B3 E4.
- [ ] 4. Hand landmarks: MediaPipe draws 21 points on the fretting hand, live.
  - Verify: points track my fingers in the webcam window.
- [ ] 5. Camera chord classifier (MVP only, throwaway): press a key to save landmarks with a chord label to CSV, train k-NN.
  - Verify: accuracy on held-out samples, then live label on screen.
- [ ] 6. Fusion: audio scores and camera scores over the same chord list, weighted average.
  - Verify: 20 strums per chord, compare accuracy of audio-only vs camera-only vs fused.
- [ ] 7. Real-time app: audio in a background thread, video loop in main thread, label drawn on the frame.
  - Verify: label changes within ~0.5 s of a chord change.

## Later (not now)
- Fretboard detection (neck, frets, strings) to map fingertips to (string, fret). Replaces step 5.
- Tuning picker. Audio side already works in any tuning, since it only hears notes.
