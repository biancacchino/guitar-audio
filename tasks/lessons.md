# Lessons

- When fixing flicker or smoothing, also measure how fast real chord changes switch, for every chord pair. My first sticky-chord fix stopped the E/Em flicker but made C->E, G->E and Em->E never switch, because E only beats Em by a few points.
- Test every transition kind (chord->chord, note->chord, chord->note, note->note) and the ring-out of each, not just the case being built. Adding single notes broke ring-outs (fading D looked like a lone D) and exposed missed strums after loud open notes.
- Synthetic audio fed straight into the code hid a real-mic bug: single notes looked like major chords through the mic, and room hum looked like a note. Before calling audio work done, play test sounds through the speakers and record them with the mic (sounddevice InputStream + sd.play; sd.playrec hangs with separate devices).
- An audio bug that only shows up live can be lost samples, not bad logic. Count captured samples against elapsed time under real load. Here the mic callback ran ~2,300 times a second and lost a fifth of the audio while pyin ran, so recording moved to its own process. Other block sizes or sample rates made macOS stretch and smear the recording.
