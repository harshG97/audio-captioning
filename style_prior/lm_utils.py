"""Batching and scoring helpers for the style language models."""
from __future__ import annotations

import math
from typing import Iterator, Sequence

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from style_prior.lm_format import lm_example, load_tokenizer, read_info

Example = tuple[list[int], list[int]]


def encode(tokenizer, captions: Sequence[str], start_id: int, max_length: int) -> list[Example]:
    return [lm_example(tokenizer, c, start_id, max_length) for c in captions]


def pad_batch(batch: Sequence[Example], pad_id: int, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-padded (input_ids, attention_mask, labels); labels are -100 on padding."""
    width = max(len(ids) for ids, _ in batch)
    input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    labels = torch.full((len(batch), width), -100, dtype=torch.long)
    for i, (ids, lab) in enumerate(batch):
        input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        mask[i, : len(ids)] = 1
        labels[i, : len(lab)] = torch.tensor(lab, dtype=torch.long)
    return input_ids.to(device), mask.to(device), labels.to(device)


def batches(examples: Sequence[Example], batch_size: int) -> Iterator[Sequence[Example]]:
    for i in range(0, len(examples), batch_size):
        yield examples[i : i + batch_size]


def loss_sum(model, input_ids, mask, labels) -> tuple[torch.Tensor, int]:
    """Summed cross-entropy over the labelled tokens, and how many there are.

    The inputs are already shifted against the labels (see lm_format), so the
    model's own label handling, which shifts again, is not used.
    """
    logits = model(input_ids=input_ids, attention_mask=mask).logits
    total = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), labels.reshape(-1),
                            ignore_index=-100, reduction="sum")
    return total, int((labels != -100).sum())


@torch.no_grad()
def token_nll(model, examples: Sequence[Example], pad_id: int, device, batch_size: int = 64) -> float:
    """Mean negative log-likelihood per caption token (eos included)."""
    model.eval()
    total, count = 0.0, 0
    for batch in batches(examples, batch_size):
        loss, n = loss_sum(model, *pad_batch(batch, pad_id, device))
        total += loss.item()
        count += n
    if count == 0:
        raise ValueError("no caption tokens to score")
    return total / count


def perplexity(nll: float) -> float:
    return math.exp(nll)


def load_style_lm(lm_dir: str, device):
    """(model in eval mode, tokenizer, info) of a style LM folder."""
    info = read_info(lm_dir)
    model = AutoModelForCausalLM.from_pretrained(lm_dir).to(device)
    model.eval()
    return model, load_tokenizer(lm_dir), info
