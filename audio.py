"""Mic input and chroma. The mic fills a rolling buffer in the background; the main loop reads the latest slice."""

import multiprocessing
import queue
import threading
import time

import librosa
import numpy as np
import sounddevice as sd

from music import NOTE_NAMES, STANDARD_TUNING, midi_to_name

SAMPLE_RATE = 22050
WINDOW_SECONDS = 0.5  # long enough to resolve low E (82 Hz), short enough to feel live
SILENCE_RMS = 0.01  # the lowest silence cutoff; MicListener raises it above your room's noise at startup
ROOM_NOISE_HEADROOM = 3  # sound must be this many times louder than the quiet room to count
MAX_SILENCE_RMS = 0.05  # cap, so a noisy room can't make everything count as silence


def chroma_of(samples, sample_rate=SAMPLE_RATE):
    """12 numbers: how much energy each note name (C..B) has, averaged over the window."""
    # CQT, not STFT: its bins are spaced like piano keys, so low guitar notes aren't smeared together.
    # Range E2..E6 covers every guitar fundamental (low E open to high E fret 24); skipping lower octaves keeps it fast.
    chroma = librosa.feature.chroma_cqt(
        y=samples, sr=sample_rate, hop_length=256, fmin=librosa.note_to_hz("E2"), n_octaves=4
    )
    return chroma.mean(axis=1)


NOTE_CONFIDENCE = 0.45  # pyin must be at least this sure it hears one steady pitch before we call it a single note


def track_pitch(samples, sample_rate=SAMPLE_RATE, tuning=STANDARD_TUNING):
    """(confidence 0..1 that one steady pitch is playing, its MIDI number or None).
    A chord has several pitches, so pyin's confidence stays low; that is what tells a note from a fading chord."""
    # Never look below the lowest open string: an open D chord's notes are D2's overtones, so pyin
    # would happily "hear" a D2 that a standard-tuned guitar can't play.
    lowest_hz = librosa.midi_to_hz(min(tuning) - 0.5)
    f0, voiced, voiced_probability = librosa.pyin(samples, fmin=lowest_hz, fmax=1400, sr=sample_rate)
    played_midi = float(np.median(librosa.hz_to_midi(f0[voiced]))) if voiced.any() else None
    return float(np.mean(voiced_probability)), played_midi


def note_with_octave(pitch_class, played_midi):
    """'E' + 40.2 -> 'E2'. Chroma already knows the note name; pyin's pitch only picks the octave,
    so a slightly flat string can't change the name."""
    if played_midi is None:
        return pitch_class
    pitch_index = NOTE_NAMES.index(pitch_class)
    octave = round((played_midi - pitch_index) / 12)
    return midi_to_name(pitch_index + 12 * octave)


STRUM_FLUX = 1.5  # new strums score 2+ and ringing stays under 1 on test audio; tune if strums get missed


def is_new_strum(samples, sample_rate=SAMPLE_RATE, chunk_seconds=0.15):
    """True if new energy just appeared at new pitches (spectral flux) in the newest chunk.
    Plain loudness misses a soft strum right after a loud note, because the old note is still ringing."""
    hop = 256
    flux = librosa.onset.onset_strength(y=samples, sr=sample_rate, hop_length=hop)
    return flux[-int(chunk_seconds * sample_rate / hop) :].max() > STRUM_FLUX


def _record_mic(chunks_out, stop, sample_rate, device):
    """Runs in its own process. It does nothing but record, so pitch tracking in the main process can't starve it.

    The mic only records cleanly here at 22,050 Hz with the default block size, which means ~2,300 tiny callbacks
    a second. In the same process as the analysis, those callbacks lost about a fifth of the audio, which garbled
    single notes. Any other block size or sample rate made macOS stretch the recording and smear every pitch."""
    pending, lock = [], threading.Lock()

    def on_audio(block, frames, time_info, status):
        with lock:
            pending.append(block[:, 0].copy())

    with sd.InputStream(samplerate=sample_rate, channels=1, dtype="float32", device=device, callback=on_audio):
        while not stop.is_set():
            time.sleep(0.02)
            with lock:
                chunk = np.concatenate(pending) if pending else None
                pending.clear()
            if chunk is not None:
                chunks_out.put(chunk)


class MicListener:
    def __init__(self, sample_rate=SAMPLE_RATE, window_seconds=WINDOW_SECONDS, device=None):
        self.sample_rate = sample_rate
        self.silence_rms = SILENCE_RMS
        self.buffer = np.zeros(int(sample_rate * window_seconds), dtype=np.float32)
        self.filled = 0  # how much of the buffer holds real audio yet
        self.chunks = multiprocessing.Queue()
        self.stop = multiprocessing.Event()
        self.recorder = multiprocessing.Process(
            target=_record_mic, args=(self.chunks, self.stop, sample_rate, device), daemon=True
        )

    def __enter__(self):
        self.recorder.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.recorder.join(timeout=2)

    def _pull(self):
        """Move everything the recorder sent into the rolling buffer."""
        while True:
            try:
                chunk = self.chunks.get_nowait()
            except queue.Empty:
                return
            self.buffer = np.concatenate((self.buffer, chunk))[-len(self.buffer) :]
            self.filled = min(len(self.buffer), self.filled + len(chunk))

    def measure_room(self):
        """Call while the room should be quiet. A fan or electrical hum can look like a steady note to the
        pitch tracker, so the silence cutoff goes above it. Returns (room loudness, True if the cutoff hit its cap)."""
        self._pull()
        while self.filled < len(self.buffer):
            time.sleep(0.05)
            self._pull()
        # Median of 50 ms pieces, so a cough or a key click during the quiet second doesn't count as the room.
        pieces = self.buffer[: len(self.buffer) // 20 * 20].reshape(20, -1)
        room_rms = float(np.median(np.sqrt(np.mean(pieces**2, axis=1))))
        wanted = ROOM_NOISE_HEADROOM * room_rms
        self.silence_rms = min(max(SILENCE_RMS, wanted), MAX_SILENCE_RMS)
        return room_rms, wanted > MAX_SILENCE_RMS

    def latest(self):
        """(samples, chroma, new_strum) for the last window, or (None, None, False) if it's silent or the buffer isn't full yet."""
        self._pull()
        if self.filled < len(self.buffer):
            return None, None, False
        samples = self.buffer
        if np.sqrt(np.mean(samples**2)) < self.silence_rms:
            return None, None, False
        return samples, chroma_of(samples, self.sample_rate), is_new_strum(samples, self.sample_rate)
