"""Mic input and chroma. The mic fills a rolling buffer in the background; the main loop reads the latest slice."""

import collections
import threading

import librosa
import numpy as np
import sounddevice as sd

SAMPLE_RATE = 22050
WINDOW_SECONDS = 0.5  # long enough to resolve low E (82 Hz), short enough to feel live
SILENCE_RMS = 0.01  # below this we report nothing; raise it if room noise triggers chords


def chroma_of(samples, sample_rate=SAMPLE_RATE):
    """12 numbers: how much energy each note name (C..B) has, averaged over the window."""
    # CQT, not STFT: its bins are spaced like piano keys, so low guitar notes aren't smeared together.
    # Range E2..E6 covers every guitar fundamental (low E open to high E fret 24); skipping lower octaves keeps it fast.
    chroma = librosa.feature.chroma_cqt(
        y=samples, sr=sample_rate, hop_length=256, fmin=librosa.note_to_hz("E2"), n_octaves=4
    )
    return chroma.mean(axis=1)


STRUM_JUMP = 2.0  # a new strum makes the newest audio at least this many times louder than just before it


def is_new_strum(samples, sample_rate=SAMPLE_RATE, chunk_seconds=0.15):
    """True if the newest chunk is much louder than the chunk before it, which is what a strum looks like."""
    chunk = int(sample_rate * chunk_seconds)
    newest, before = samples[-chunk:], samples[-2 * chunk : -chunk]
    return np.sqrt(np.mean(newest**2)) > STRUM_JUMP * (np.sqrt(np.mean(before**2)) + 1e-9)


class MicListener:
    def __init__(self, sample_rate=SAMPLE_RATE, window_seconds=WINDOW_SECONDS, device=None):
        self.sample_rate = sample_rate
        self.buffer = collections.deque(maxlen=int(sample_rate * window_seconds))
        self.lock = threading.Lock()  # the callback runs on sounddevice's thread
        self.stream = sd.InputStream(
            samplerate=sample_rate, channels=1, device=device, callback=self._on_audio
        )

    def _on_audio(self, block, frames, time, status):
        with self.lock:
            self.buffer.extend(block[:, 0])

    def __enter__(self):
        self.stream.start()
        return self

    def __exit__(self, *exc):
        self.stream.stop()
        self.stream.close()

    def latest(self):
        """(chroma, new_strum) for the last window, or (None, False) if it's silent or the buffer isn't full yet."""
        with self.lock:
            if len(self.buffer) < self.buffer.maxlen:
                return None, False
            samples = np.array(self.buffer, dtype=np.float32)
        if np.sqrt(np.mean(samples**2)) < SILENCE_RMS:
            return None, False
        return chroma_of(samples, self.sample_rate), is_new_strum(samples, self.sample_rate)
