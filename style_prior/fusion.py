"""The style-prior swap as a logits processor.

At every decoding step, for every live beam,

    score = log p_captioner  -  a * log p_source_prior  +  b * log p_target_lm

over the tokens the captioner itself finds plausible, renormalised.

* log p_captioner is what generation hands to the processor.
* The source prior is the captioner's own writing habit: either the
  captioner run with its audio features set to zero (ZeroAudioScorer), or a
  language model trained on the captioner's training captions (LMScorer).
* The target LM is a language model trained on captions in the style wanted.

Plausible means: probability at least `alpha` times that of the captioner's
top token. Without that limit, subtracting the prior rewards tokens the
prior finds absurd, which is most of the vocabulary.

With a = b = 0 the processor returns its input untouched.

Two controls with no language model sit next to it: the plausibility limit
on its own (PlausibleOnlyLogitsProcessor), and a pure length knob
(EosBiasLogitsProcessor). The limit alone already changes beam search (it
forbids ending a caption where the captioner would rather go on), so a gain
of the fusion has to be read against both.
"""
from __future__ import annotations

import math
from typing import Callable, Optional, Sequence

import torch
from transformers import LogitsProcessor, LogitsProcessorList

Scorer = Callable[[torch.Tensor], torch.Tensor]     # (rows, length) token ids -> (rows, vocab) log-probs


class LMScorer:
    """Next-token log-probabilities of a causal LM.

    The LM does not see the captioner's prompt (which may hold retrieved
    captions or sound labels). It sees `prefix_ids`, the start token and base
    prompt it was trained with, followed by the tokens generated so far,
    i.e. everything from position `suffix_start` of the captioner's input.
    """

    def __init__(self, lm, prefix_ids: Sequence[int], suffix_start: int):
        if suffix_start < 1:
            raise ValueError("suffix_start counts the start token, so it is at least 1")
        self.lm = lm
        self.prefix_ids = list(prefix_ids)
        self.suffix_start = suffix_start

    @torch.no_grad()
    def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
        prefix = torch.tensor(self.prefix_ids, dtype=input_ids.dtype, device=input_ids.device)
        context = torch.cat([prefix.unsqueeze(0).expand(input_ids.shape[0], -1),
                             input_ids[:, self.suffix_start:]], dim=1)
        logits = self.lm(input_ids=context).logits[:, -1, :]
        return torch.log_softmax(logits.float(), dim=-1)


class ZeroAudioScorer:
    """Next-token log-probabilities of the captioner with its audio removed:
    the same decoder input, audio features all zero."""

    def __init__(self, captioner, feature_shape: Sequence[int]):
        if len(feature_shape) != 2:
            raise ValueError(f"feature_shape is (time steps, width); got {tuple(feature_shape)}")
        self.captioner = captioner
        self.feature_shape = tuple(int(n) for n in feature_shape)

    @torch.no_grad()
    def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
        weight = next(self.captioner.parameters())
        zeros = torch.zeros((input_ids.shape[0], *self.feature_shape), dtype=weight.dtype, device=input_ids.device)
        logits = self.captioner(encoder_outputs=zeros, decoder_input_ids=input_ids).logits[:, -1, :]
        return torch.log_softmax(logits.float(), dim=-1)


def plausible(logp: torch.Tensor, alpha: float) -> torch.Tensor:
    """Tokens with at least `alpha` times the probability of the row's top token."""
    return logp >= logp.max(dim=-1, keepdim=True).values + math.log(alpha)


def check_alpha(alpha: float) -> float:
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha is above 0 and at most 1")
    return float(alpha)


class PriorSwapLogitsProcessor(LogitsProcessor):
    def __init__(self, target: Optional[Scorer] = None, prior: Optional[Scorer] = None,
                 a: float = 0.0, b: float = 0.0, alpha: float = 0.1):
        if a < 0 or b < 0:
            raise ValueError("a and b are 0 or more")
        if a > 0 and prior is None:
            raise ValueError("a > 0 needs a source prior")
        if b > 0 and target is None:
            raise ValueError("b > 0 needs a target LM")
        self.target, self.prior = target, prior
        self.a, self.b, self.alpha = float(a), float(b), check_alpha(alpha)

    @torch.no_grad()
    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if self.a == 0.0 and self.b == 0.0:
            return scores
        # Beam search passes log-probabilities, greedy search raw logits;
        # log_softmax leaves the first unchanged and normalises the second.
        logp = torch.log_softmax(scores.float(), dim=-1)
        fused = logp.clone()
        if self.b > 0.0:
            fused = fused + self.b * self._checked(self.target(input_ids), logp, "target LM")
        if self.a > 0.0:
            fused = fused - self.a * self._checked(self.prior(input_ids), logp, "source prior")
        fused = fused.masked_fill(~plausible(logp, self.alpha), float("-inf"))
        return torch.log_softmax(fused, dim=-1).to(scores.dtype)

    @staticmethod
    def _checked(other: torch.Tensor, logp: torch.Tensor, what: str) -> torch.Tensor:
        if other.shape != logp.shape:
            raise ValueError(f"the {what} gives scores of shape {tuple(other.shape)} (rows, tokens), the "
                             f"captioner {tuple(logp.shape)}: they do not share a vocabulary")
        return other.to(logp.device)


class PlausibleOnlyLogitsProcessor(LogitsProcessor):
    """A control: the plausibility limit of the fusion with no language model.
    Tokens under the limit cannot be chosen; the rest keep the captioner's
    own scores."""

    def __init__(self, alpha: float):
        self.alpha = check_alpha(alpha)

    @torch.no_grad()
    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        logp = torch.log_softmax(scores.float(), dim=-1)
        kept = logp.masked_fill(~plausible(logp, self.alpha), float("-inf"))
        return torch.log_softmax(kept, dim=-1).to(scores.dtype)


class EosBiasLogitsProcessor(LogitsProcessor):
    """A pure length control: add `bias` to the log-probability of ending the
    caption at every step (above zero: shorter captions; below: longer).

    It changes caption length with no language model involved, which is what
    the style LMs have to beat at the same caption length.
    """

    def __init__(self, eos_id: int, bias: float):
        self.eos_id, self.bias = int(eos_id), float(bias)

    @torch.no_grad()
    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if self.bias == 0.0:
            return scores
        logp = torch.log_softmax(scores.float(), dim=-1)
        logp[:, self.eos_id] += self.bias
        return torch.log_softmax(logp, dim=-1).to(scores.dtype)


class WithProcessor:
    """Stands in for a captioner in evaluate.generate_caption and runs one
    more logits processor, ahead of the ones generate_caption sets up."""

    def __init__(self, model, processor: LogitsProcessor):
        self.model, self.processor = model, processor

    def generate(self, **kwargs):
        own = kwargs.pop("logits_processor", None) or []
        return self.model.generate(**kwargs, logits_processor=LogitsProcessorList([self.processor, *own]))
