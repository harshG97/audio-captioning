"""The token layout shared by the captioner and the style language models.

A style LM is scored at the very positions where the captioner chooses its
next word, so it has to be trained on exactly what the captioner's decoder
sees when there is no retrieval and no audio:

    [start] "This audio sounds like" " <caption>" [eos]

with the loss on the caption tokens and the eos only. This mirrors
data/recap_dataset.py (RecapDataset.__getitem__) for K=0, which a test checks
token for token.

The tokenizer is always the captioner's own, loaded from a finished run. The
project changes its special tokens (the end-of-caption token is ".", see
model/build_recap.py wire_special_tokens), so the tokenizer of the base
language model would give the right words and the wrong ending.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

from transformers import AutoTokenizer

from retrieval.prompt_builder import build_prompt

INFO_FILE = "style_lm.json"


def base_prompt() -> str:
    """The prompt of a captioner trained without retrieval or labels."""
    return build_prompt([])


def load_tokenizer(path: str):
    """A run's (or style LM's) tokenizer, set up as evaluate.py does."""
    tokenizer = AutoTokenizer.from_pretrained(path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def training_start_id(tokenizer, decoder_start_token_id=None) -> int:
    """The token the captioner's decoder input starts with in training
    (RecapDataset): the configured start token, else bos, else eos."""
    if decoder_start_token_id is not None:
        return int(decoder_start_token_id)
    if tokenizer.bos_token_id is not None:
        return int(tokenizer.bos_token_id)
    return int(tokenizer.eos_token_id)


def run_start_id(run_dir: str, tokenizer) -> int:
    """training_start_id of a finished run, from its config.json."""
    config = json.loads(Path(run_dir, "config.json").read_text())
    return training_start_id(tokenizer, config.get("decoder_start_token_id"))


def base_prompt_ids(tokenizer) -> list[int]:
    return tokenizer(base_prompt(), add_special_tokens=False)["input_ids"]


def caption_ids(tokenizer, caption: str) -> list[int]:
    """Caption tokens as the captioner is trained to produce them, eos last."""
    return tokenizer(" " + caption, add_special_tokens=False)["input_ids"] + [int(tokenizer.eos_token_id)]


def lm_example(tokenizer, caption: str, start_id: int, max_length: int = 128) -> tuple[list[int], list[int]]:
    """(input_ids, labels) of one caption; labels are -100 on the prompt.

    input_ids[i] is the context for predicting labels[i], as in the
    captioner: the inputs are already shifted, so no further shift applies.
    """
    prompt = base_prompt_ids(tokenizer)
    cap = caption_ids(tokenizer, caption)
    budget = max_length - 1                     # one slot for the start token
    if len(prompt) + len(cap) > budget:         # the caption is kept, as in RecapDataset
        keep = max(0, budget - len(cap))
        prompt = prompt[-keep:] if keep > 0 else []
        if len(cap) > budget:
            cap = cap[: budget - 1] + [int(tokenizer.eos_token_id)]
    full = prompt + cap
    return [start_id] + full[:-1], [-100] * len(prompt) + cap


def lm_prefix_ids(tokenizer, start_id: int) -> list[int]:
    """What a style LM sees before the first generated token."""
    return [start_id] + base_prompt_ids(tokenizer)


def vocab_fingerprint(tokenizer) -> str:
    """Identifies a tokenizer's vocabulary; two models can only be fused
    token by token when these are equal."""
    items = sorted(tokenizer.get_vocab().items())
    return hashlib.sha1(json.dumps(items, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def layout(tokenizer, start_id: int) -> dict:
    """Everything that must agree between a style LM and a captioner."""
    return {
        "base_prompt": base_prompt(),
        "start_token_id": int(start_id),
        "eos_token_id": int(tokenizer.eos_token_id),
        "vocab_fingerprint": vocab_fingerprint(tokenizer),
    }


def write_info(lm_dir: str, info: dict) -> None:
    Path(lm_dir, INFO_FILE).write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")


def read_info(lm_dir: str) -> dict:
    path = Path(lm_dir, INFO_FILE)
    if not path.is_file():
        raise SystemExit(f"{lm_dir} has no {INFO_FILE}: not a style LM made by style_prior.train_style_lm")
    return json.loads(path.read_text())


def check_compatible(lm_dir: str, info: dict, tokenizer, start_id: int) -> None:
    """Stop unless the style LM was trained in the layout this captioner uses."""
    want = layout(tokenizer, start_id)
    names = {"base_prompt": "prompt", "start_token_id": "start token", "eos_token_id": "end-of-caption token",
             "vocab_fingerprint": "vocabulary"}
    problems = [f"{names[key]}: the LM has {info.get(key)!r}, the captioner {value!r}"
                for key, value in want.items() if info.get(key) != value]
    if problems:
        raise SystemExit(f"the style LM {lm_dir} cannot be fused with this captioner ("
                         + "; ".join(problems) + "). Train it again with --captioner set to this run.")


def load_captions(path: str) -> list[str]:
    """A caption set written by style_prior.build_style_sets (a JSON list)."""
    captions = json.loads(Path(path).read_text())
    if not isinstance(captions, list) or not all(isinstance(c, str) for c in captions):
        raise SystemExit(f"{path} is not a JSON list of captions")
    if not captions:
        raise SystemExit(f"{path} holds no captions")
    return captions


def set_name(path: str) -> str:
    return Path(path).stem


def describe(captions: Sequence[str]) -> dict:
    n = len(captions)
    words = [len(c.split()) for c in captions]
    return {"n_captions": n, "mean_words": round(sum(words) / n, 3) if n else 0.0}
