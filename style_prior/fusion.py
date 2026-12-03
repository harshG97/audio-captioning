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

A length push can be added to the fusion (eos_bias): a constant added to the
fused score of ending the caption, the same knob as the length control below
but together with the language models. It is there because a target LM and a
longer caption are two separate things, and a fusion tuned for one dataset
may want both.

Two controls with no language model sit next to it: the plausibility limit
on its own (PlausibleOnlyLogitsProcessor), and a pure length knob
(EosBiasLogitsProcessor). The limit alone already changes beam search (it
forbids ending a caption where the captioner would rather go on), so a gain
of the fusion has to be read against both.

Beam search and the limit
-------------------------
Beam search always asks for more candidates than it has beams. With the limit
there are often fewer allowed continuations than that (a confident captioner
allows a single next token), and the search fills its spare beams with
something. Left alone, those fillers end up as finished captions: copies of
the best caption that count towards "three captions are finished, stop", so
the search stops before the other real captions are done.

AllowedTokensProcessor therefore keeps track of which beams are real. A beam
is real when every one of its tokens was allowed where it was chosen, and it
is not a copy of a better beam. Any other beam is a filler: it is scored far
below every real caption and cannot end. Once no real beam is left, the
fillers end at once, so the search stops instead of running to the token
limit. The result is plain beam search over the allowed tokens: the same
beam width and the same stopping rule as the training job, on real captions
only. A test compares it with a separate implementation of that search.
"""
from __future__ import annotations

import math
from typing import Callable, Optional, Sequence

import torch
from transformers import LogitsProcessor, LogitsProcessorList

Scorer = Callable[[torch.Tensor], torch.Tensor]     # (rows, length) token ids -> (rows, vocab) log-probs

# The score of a token that is not allowed, and of every token of a filler
# beam. Finite, so that fillers still rank above "impossible" (-inf), and so
# far below any real caption that the two can never be confused.
DEAD = -1e30
REAL_SCORE_FLOOR = -1e20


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


class AllowedTokensProcessor(LogitsProcessor):
    """Decoding over the tokens the captioner finds plausible, and nothing
    else: the plausibility limit, plus the bookkeeping that keeps beam search
    honest under it (see the top of this file).

    On its own this is the "allowed tokens only" control: the allowed tokens
    keep the captioner's scores, renormalised. Subclasses change the scores
    of the allowed tokens in `rescore`.

    One instance serves one generation; make a new one for the next clip.
    """

    def __init__(self, alpha: float, eos_id: int):
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha is above 0 and at most 1")
        self.alpha, self.eos_id = float(alpha), int(eos_id)
        self._length: Optional[int] = None
        # The real beams of the previous step: where each one is in _allowed, and
        # which tokens were allowed after it, one row of _allowed per beam.
        self._index: dict[tuple, int] = {}
        self._allowed: Optional[torch.Tensor] = None

    def rescore(self, input_ids: torch.Tensor, logp: torch.Tensor) -> torch.Tensor:
        """Scores for the rows given (real beams only); same shape as logp."""
        return logp

    def _real_rows(self, input_ids: torch.Tensor) -> tuple[list[tuple], list[bool]]:
        """The rows as tuples, and which of them are real beams. A row is
        real when its last token was allowed after a real beam, and no row
        above it is the same sequence (rows come best first). At the first
        step every sequence is real."""
        rows = [tuple(r) for r in input_ids.tolist()]
        length = len(rows[0])
        first_step = self._length is None or length != self._length + 1
        self._length = length
        if first_step or not self._index:
            follows = [first_step] * len(rows)
        else:
            parent = torch.tensor([self._index.get(row[:-1], -1) for row in rows], device=input_ids.device)
            follows = ((parent >= 0) & self._allowed[parent.clamp(min=0), input_ids[:, -1]]).tolist()
        real, seen = [], set()
        for row, ok in zip(rows, follows):
            real.append(ok and row not in seen)
            seen.add(row)
        return rows, real

    @torch.no_grad()
    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        rows, is_real = self._real_rows(input_ids)
        real = torch.tensor(is_real, dtype=torch.bool, device=scores.device)
        if not real.any():
            # Nothing real is left to extend: let the fillers end, so the search stops.
            self._index, self._allowed = {}, None
            out = torch.full_like(scores, float("-inf"))
            out[:, self.eos_id] = 0.0
            return out

        # Beam search passes log-probabilities, greedy search raw logits;
        # log_softmax leaves the first unchanged and normalises the second.
        logp = torch.log_softmax(scores[real].float(), dim=-1)
        allowed = plausible(logp, self.alpha)
        rescored = self.rescore(input_ids[real], logp).masked_fill(~allowed, float("-inf"))
        kept = torch.log_softmax(rescored, dim=-1).masked_fill(~allowed, DEAD)
        # Ending where the captioner would not is never a filler: it would count as a finished caption.
        kept[:, self.eos_id] = torch.where(allowed[:, self.eos_id], kept[:, self.eos_id],
                                           torch.full_like(kept[:, self.eos_id], float("-inf")))

        out = torch.full(scores.shape, DEAD, dtype=torch.float32, device=scores.device)
        out[:, self.eos_id] = float("-inf")                 # a filler cannot end while a real beam is alive
        out[real] = kept
        self._index = {row: i for i, row in enumerate(row for row, ok in zip(rows, is_real) if ok)}
        self._allowed = allowed
        return out.to(scores.dtype)


class PlausibleOnlyLogitsProcessor(AllowedTokensProcessor):
    """A control: the plausibility limit of the fusion with no language model.
    Tokens under the limit cannot be chosen; the rest keep the captioner's
    own scores, renormalised."""


class PriorSwapLogitsProcessor(AllowedTokensProcessor):
    def __init__(self, eos_id: int, target: Optional[Scorer] = None, prior: Optional[Scorer] = None,
                 a: float = 0.0, b: float = 0.0, alpha: float = 0.1, eos_bias: float = 0.0):
        super().__init__(alpha, eos_id)
        if a < 0 or b < 0:
            raise ValueError("a and b are 0 or more")
        if a > 0 and prior is None:
            raise ValueError("a > 0 needs a source prior")
        if b > 0 and target is None:
            raise ValueError("b > 0 needs a target LM")
        if eos_bias != 0 and a == 0 and b == 0:
            raise ValueError("eos_bias here goes with a language model (a or b above 0); the length control "
                             "with no language model is EosBiasLogitsProcessor")
        self.target, self.prior = target, prior
        self.a, self.b, self.eos_bias = float(a), float(b), float(eos_bias)

    @torch.no_grad()
    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if self.a == 0.0 and self.b == 0.0:
            return scores                                   # switched off: plain decoding, limit included
        return super().__call__(input_ids, scores)

    def rescore(self, input_ids: torch.Tensor, logp: torch.Tensor) -> torch.Tensor:
        fused = logp
        if self.b > 0.0:
            fused = fused + self.b * self._checked(self.target(input_ids), logp, "target LM")
        if self.a > 0.0:
            fused = fused - self.a * self._checked(self.prior(input_ids), logp, "source prior")
        if self.eos_bias != 0.0:
            push = torch.zeros(logp.shape[-1], dtype=fused.dtype, device=fused.device)
            push[self.eos_id] = self.eos_bias
            fused = fused + push           # ending is still possible only where the captioner allows it
        return fused

    @staticmethod
    def _checked(other: torch.Tensor, logp: torch.Tensor, what: str) -> torch.Tensor:
        if other.shape != logp.shape:
            raise ValueError(f"the {what} gives scores of shape {tuple(other.shape)} (rows, tokens), the "
                             f"captioner {tuple(logp.shape)}: they do not share a vocabulary")
        return other.to(logp.device)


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
    more logits processor, ahead of the ones generate_caption sets up.

    It also checks what beam search hands back: the caption returned must be
    a real one, never a filler beam (see AllowedTokensProcessor).
    """

    def __init__(self, model, processor: LogitsProcessor):
        self.model, self.processor = model, processor

    def generate(self, **kwargs):
        own = kwargs.pop("logits_processor", None) or []
        out = self.model.generate(**kwargs, logits_processor=LogitsProcessorList([self.processor, *own]),
                                  return_dict_in_generate=True, output_scores=True)
        best = getattr(out, "sequences_scores", None)       # beam search only
        if best is not None and not bool((best > REAL_SCORE_FLOOR).all()):
            raise RuntimeError(f"beam search returned a filler beam (score {best.tolist()}); "
                               "this is a bug in style_prior.fusion")
        return out.sequences
