"""From an audio file to the 10-second windows the models were trained on.

Training made every clip exactly 10 s at 16 kHz mono: longer clips were cut,
shorter ones repeated until they fill 10 s (data/extract_beats_features.py).
The demo does the same to each window, with the same functions, so a clip of
up to about 12 s gives exactly the samples the batch job would give.

A longer clip is cut into back-to-back 10 s windows. Its last piece becomes a
window of its own (repeated to 10 s) when it is at least MIN_TAIL_SECONDS
long; a shorter piece is dropped, as the batch job drops everything past 10 s.
"""
from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

from data.extract_beats_features import CLIP_SAMPLES, SAMPLE_RATE, fit_to_clip

MAX_SECONDS = 30.0          # the demo captions at most this much of a clip
MIN_SECONDS = 1.0           # below this there is too little to caption
MIN_TAIL_SECONDS = 2.0      # a last piece shorter than this is dropped
SILENCE_RMS = 1e-4          # -80 dBFS: a muted microphone, not a quiet room


class AudioError(ValueError):
    """The clip cannot be captioned; the message is meant for the visitor."""


@dataclass
class Window:
    start: float            # seconds into the clip
    end: float              # where the window's own audio ends (before any repeating)
    samples: np.ndarray     # (CLIP_SAMPLES,) float32, what BEATs is given
    looped: bool            # the audio was shorter than 10 s and was repeated
    near_silent: bool


def load_audio(path: str, max_seconds: float = MAX_SECONDS) -> tuple[np.ndarray, bool]:
    """(16 kHz mono float32 samples, whether the clip was longer than max_seconds).

    Loaded as the feature job loads a clip. One second more than the limit is
    read, so a file within the limit is read whole and anything longer shows.
    """
    try:
        waveform, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True, duration=max_seconds + 1.0)
    except Exception as error:                      # noqa: BLE001  (many decoders, many error types)
        raise AudioError(f"could not read the audio file ({type(error).__name__})") from error
    waveform = waveform.astype(np.float32)
    if waveform.size == 0:
        raise AudioError("the audio file is empty")
    if not np.isfinite(waveform).all():
        raise AudioError("the audio file holds values that are not numbers")
    limit = int(round(max_seconds * SAMPLE_RATE))
    return waveform[:limit], waveform.size > limit


def is_near_silent(samples: np.ndarray) -> bool:
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64)))) < SILENCE_RMS


def windows(waveform: np.ndarray) -> list[Window]:
    """The 10 s windows of a clip, in order (see the top of this file)."""
    n = waveform.size
    if n < MIN_SECONDS * SAMPLE_RATE:
        raise AudioError(f"the clip is {n / SAMPLE_RATE:.1f} s long; record at least {MIN_SECONDS:g} s")
    pieces = [(i, min(i + CLIP_SAMPLES, n)) for i in range(0, n, CLIP_SAMPLES)]
    if len(pieces) > 1 and pieces[-1][1] - pieces[-1][0] < MIN_TAIL_SECONDS * SAMPLE_RATE:
        pieces.pop()
    out = []
    for begin, end in pieces:
        piece = waveform[begin:end]
        out.append(Window(start=begin / SAMPLE_RATE, end=end / SAMPLE_RATE, samples=fit_to_clip(piece),
                          looped=piece.size < CLIP_SAMPLES, near_silent=is_near_silent(piece)))
    return out
