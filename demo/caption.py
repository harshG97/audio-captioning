"""Caption a clip: windows, BEATs features, sound labels, then every model."""
from __future__ import annotations

from typing import Mapping

import numpy as np

from demo.audio import Window, windows
from demo.models import Beats, Captioner


def describe(waveform: np.ndarray, beats: Beats, captioners: Mapping[str, Captioner],
             length_penalty: float = 0.0) -> list[dict]:
    """One row per 10 s window of a 16 kHz mono clip:

        {"start", "end", "looped", "near_silent", "labels": [[name, probability], ...],
         "captions": {model name: caption}, "details": {model name: full output}}

    A near-silent window gets no labels and no captions.
    """
    wins: list[Window] = windows(waveform)
    heard = [w for w in wins if not w.near_silent]
    feats = beats.features([w.samples for w in heard]) if heard else []
    by_window = {id(w): f for w, f in zip(heard, feats)}
    rows = []
    for w in wins:
        row = {"start": w.start, "end": w.end, "looped": w.looped, "near_silent": w.near_silent,
               "labels": [], "captions": {}, "details": {}}
        if not w.near_silent:
            f = by_window[id(w)]
            row["labels"] = beats.labels(f)
            for name, captioner in captioners.items():
                out = captioner.caption(f, row["labels"], length_penalty)
                row["captions"][name] = out["prediction"]
                row["details"][name] = out
        rows.append(row)
    return rows
