"""The models of the demo: BEATs with its sound-label classifier, and a
captioner loaded from a finished run folder.

Everything that decides what a model is shown comes from the project's own
code or from the checkpoint itself: the BEATs pooling, how labels are picked
(count and threshold are stored in the run's config), the prompt, the start
and end tokens, and the generation function.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from transformers import AutoTokenizer

from data.build_sound_labels import clip_probabilities, load_classifier
from data.extract_beats_features import BEATsEncoder, load_beats
from evaluate import _build_prompt_ids, clean_prediction, generate_caption
from model.prefix_lm import load_captioner
from retrieval.prompt_builder import (GENERATION_STOP_STRINGS, build_prompt, checkpoint_sound_labels,
                                      select_sound_labels)

# As in the training job's evaluation (evaluate.py defaults).
NUM_BEAMS = 3
MAX_NEW_TOKENS = 60
MAX_PROMPT_LENGTH = 126
LABELS_KEPT = 10            # as data/build_sound_labels.py keeps per clip


def read_encoder(folder) -> tuple[str, int]:
    """(checkpoint file name, pool) from the encoder.txt of a features folder:
    the line the features job writes, e.g. 'beats <checkpoint>.pt pool=4'."""
    path = Path(folder, "encoder.txt")
    if not path.is_file():
        raise SystemExit(f"{folder} has no encoder.txt, the file that says which BEATs checkpoint and pooling "
                         "the features were made with")
    words = path.read_text().split()
    if len(words) < 3 or words[0] != "beats" or not words[2].startswith("pool="):
        raise SystemExit(f"cannot read {path}: {path.read_text().strip()!r}")
    if any(w.startswith("layers=") for w in words):
        raise SystemExit(f"{folder} holds several BEATs layers; the demo makes single-layer features only")
    return words[1], int(words[2][5:])


class Beats:
    """BEATs features of 10 s windows, and each window's sound labels."""

    def __init__(self, checkpoint: str, device: torch.device, pool: int = 4):
        model, label_dict = load_beats(checkpoint)
        if model.predictor is None or not label_dict:
            raise SystemExit(f"{checkpoint} has no AudioSet classifier: use the checkpoint fine-tuned on "
                             "AudioSet, the one the features were made with")
        self.encoder = BEATsEncoder(model, device, pool=pool)
        self.weight, self.bias, self.names = load_classifier(checkpoint)

    def features(self, samples: list[np.ndarray]) -> np.ndarray:
        """(windows, vectors, width) float32, as the feature job stores them."""
        feats, _ = self.encoder(samples)
        return feats

    def labels(self, feats: np.ndarray) -> list[list]:
        """[[name, probability], ...] of one window, most probable first, as
        data/build_sound_labels.py writes them."""
        probs = clip_probabilities(feats, self.weight, self.bias)
        best = np.argsort(-probs)[:LABELS_KEPT]
        return [[self.names[i], round(float(probs[i]), 4)] for i in best]


class Captioner:
    """A finished run that captions from audio features and sound labels."""

    def __init__(self, run_dir: str, device: torch.device, name: Optional[str] = None):
        run_dir = run_dir.rstrip("/")
        for f in ("config.json", "model.safetensors"):
            if not os.path.isfile(os.path.join(run_dir, f)):
                raise SystemExit(f"{run_dir} has no {f}: not a finished run")
        self.run_dir, self.device = run_dir, device
        self.name = name or os.path.basename(run_dir)
        with open(os.path.join(run_dir, "config.json")) as f:
            config = json.load(f)
        if config.get("rag"):
            raise SystemExit(f"{run_dir} was trained with retrieved captions in the prompt; the demo has no "
                             "caption datastore and handles runs without retrieval only")
        if config.get("feature_layers"):
            raise SystemExit(f"{run_dir} reads several BEATs layers; the demo makes single-layer features only")
        if config.get("zero_audio"):
            raise SystemExit(f"{run_dir} is a no-audio control, not a captioner to demo")
        self.tokenizer = AutoTokenizer.from_pretrained(run_dir)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = load_captioner(run_dir).to(device)
        self.model.eval()
        # The start token exactly as evaluate.py picks it.
        self.start_id = (self.model.config.decoder_start_token_id
                         if self.model.config.decoder_start_token_id is not None
                         else (self.tokenizer.bos_token_id or self.tokenizer.eos_token_id))
        self.eos_id = self.tokenizer.eos_token_id
        self.labels_k, self.labels_min_prob = checkpoint_sound_labels(self.model.config)

    def labels_shown(self, label_entries: list[list]) -> list[str]:
        """The label names this model is shown in its prompt ([] if it was trained without)."""
        if self.labels_k <= 0:
            return []
        return select_sound_labels(label_entries, self.labels_k, self.labels_min_prob)

    def caption(self, feats: np.ndarray, label_entries: list[list], length_penalty: float = 0.0) -> dict:
        """Caption one window from its (vectors, width) features and labels.

        The steps are evaluate.main's for one clip; the output fields are the
        ones evaluate.py writes.
        """
        shown = self.labels_shown(label_entries)
        prompt = build_prompt([], shown or None)
        prompt_ids = _build_prompt_ids(self.tokenizer, prompt, MAX_PROMPT_LENGTH)
        raw, stop_reason = generate_caption(
            model=self.model, tokenizer=self.tokenizer,
            encoder_hidden=torch.from_numpy(np.asarray(feats, dtype=np.float32)).unsqueeze(0),
            decoder_start_id=self.start_id, prompt_ids=prompt_ids, eos_id=self.eos_id,
            max_new_tokens=MAX_NEW_TOKENS, num_beams=NUM_BEAMS, device=self.device,
            length_penalty=length_penalty, return_stop_reason=True)
        raw = raw.strip().lower()
        return {"prediction": clean_prediction(raw, GENERATION_STOP_STRINGS), "raw_prediction": raw,
                "stop_reason": stop_reason, "labels_shown": shown, "prompt": prompt}
