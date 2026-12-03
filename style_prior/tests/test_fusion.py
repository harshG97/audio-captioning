"""The fusion arithmetic, what each scorer is shown, the bookkeeping that keeps
beam search honest under the plausibility limit, and that switching the
fusion off leaves decoding exactly as it was."""
import math

import h5py
import numpy as np
import pytest
import torch
from transformers import LogitsProcessor, LogitsProcessorList
from transformers.modeling_outputs import BaseModelOutput

from evaluate import generate_caption
from style_prior.fusion import (DEAD, EosBiasLogitsProcessor, LMScorer, PlausibleOnlyLogitsProcessor,
                                PriorSwapLogitsProcessor, WithProcessor, ZeroAudioScorer)
from style_prior.lm_format import lm_prefix_ids
from style_prior.tests.conftest import ENC_LEN, HIDDEN, VAL

NEG_INF = float("-inf")


def logp(*probs):
    return torch.log(torch.tensor([list(probs)], dtype=torch.float32))


class Fixed:
    """A scorer that returns the same distribution for every row."""

    def __init__(self, row):
        self.row, self.seen = row, []

    def __call__(self, input_ids):
        self.seen.append(input_ids.clone())
        return self.row.expand(input_ids.shape[0], -1)


IDS = torch.tensor([[7, 8, 9]])
EOS = 0     # in the small hand-made vocabularies below, token 0 ends the caption


def distinct(n):
    """n different sequences, as beams are after the first step."""
    return torch.tensor([[7, 8, 9 + i] for i in range(n)])


# ---------- arithmetic ----------

def test_off_returns_its_input_untouched():
    scores = torch.randn(2, 6)
    target = Fixed(logp(.2, .2, .2, .2, .1, .1))
    assert PriorSwapLogitsProcessor(EOS, target=target, a=0, b=0)(distinct(2), scores) is scores
    assert not target.seen                                  # the LM is not even run


def test_scores_are_captioner_minus_prior_plus_target_renormalised():
    cap = logp(.5, .3, .15, .05)
    prior, target = Fixed(logp(.7, .1, .1, .1)), Fixed(logp(.1, .6, .2, .1))
    out = PriorSwapLogitsProcessor(EOS, target=target, prior=prior, a=0.5, b=0.8, alpha=0.2)(IDS, cap.clone())
    # 0.05 is under 0.2 x 0.5, so the last token is out; the other three are fused.
    raw = [math.log(c) - 0.5 * math.log(p) + 0.8 * math.log(t)
           for c, p, t in [(.5, .7, .1), (.3, .1, .6), (.15, .1, .2)]]
    norm = math.log(sum(math.exp(x) for x in raw))
    assert out[0, :3].tolist() == pytest.approx([x - norm for x in raw], abs=1e-5)
    assert out[0, 3].item() == pytest.approx(DEAD)
    assert torch.exp(out[0, :3]).sum().item() == pytest.approx(1.0, abs=1e-5)
    assert out[0].argmax().item() == 1                      # the target's word wins over the captioner's first choice


def test_a_token_the_captioner_finds_implausible_cannot_be_chosen():
    """However much the target LM wants it and the prior dislikes it."""
    cap = logp(.90, .09, .01)
    prior, target = Fixed(logp(.98, .019999, .000001)), Fixed(logp(.000001, .000001, .999998))
    out = PriorSwapLogitsProcessor(EOS, target=target, prior=prior, a=1.0, b=5.0, alpha=0.1)(IDS, cap.clone())
    assert out[0, 2].item() == pytest.approx(DEAD)
    assert (out[0, :2] > -50).all()
    # With no limit the same token would have won: this is what alpha prevents.
    free = PriorSwapLogitsProcessor(EOS, target=target, prior=prior, a=1.0, b=5.0, alpha=1e-9)(IDS, cap.clone())
    assert free[0].argmax().item() == 2


def test_the_captioners_top_token_always_stays():
    cap = logp(.3, .6, .1)
    out = PriorSwapLogitsProcessor(EOS, target=Fixed(logp(.5, .001, .499)), b=3.0, alpha=1.0)(IDS, cap.clone())
    assert out[0].tolist() == [NEG_INF, 0.0, pytest.approx(DEAD)]


def test_ending_where_the_captioner_would_not_is_impossible_not_just_unlikely():
    """A disallowed ordinary token is a filler beam at worst. A disallowed
    end would be a finished caption, so it gets no score at all."""
    out = PlausibleOnlyLogitsProcessor(0.5, eos_id=2)(IDS, logp(.7, .2, .1))
    assert out[0].tolist() == [0.0, pytest.approx(DEAD), NEG_INF]
    allowed = PlausibleOnlyLogitsProcessor(0.1, eos_id=2)(IDS, logp(.6, .3, .1))
    assert torch.exp(allowed[0]).tolist() == pytest.approx([.6, .3, .1], abs=1e-5)


def test_raw_logits_and_log_probabilities_give_the_same_result():
    """Greedy search hands over raw logits, beam search log-probabilities."""
    torch.manual_seed(0)
    logits = torch.randn(3, 9)
    def run(scores):
        proc = PriorSwapLogitsProcessor(EOS, target=Fixed(torch.log_softmax(torch.randn(1, 9, generator=g()), -1)),
                                        prior=Fixed(torch.log_softmax(torch.randn(1, 9, generator=g(1)), -1)),
                                        a=0.3, b=0.6)
        return proc(distinct(3), scores)
    def g(seed=0):
        return torch.Generator().manual_seed(seed)
    from_logits, from_logp = run(logits.clone()), run(torch.log_softmax(logits, -1))
    assert torch.equal(torch.isinf(from_logits), torch.isinf(from_logp))
    finite = ~torch.isinf(from_logits)
    assert torch.allclose(from_logits[finite], from_logp[finite], atol=1e-5)
    assert torch.allclose(run(logits + 7.0)[finite], from_logits[finite], atol=1e-5)


def test_each_beam_is_fused_on_its_own():
    cap = torch.cat([logp(.5, .3, .2), logp(.2, .3, .5)])
    rows = torch.cat([logp(.1, .8, .1), logp(.8, .1, .1)])
    both = PriorSwapLogitsProcessor(EOS, target=lambda ids: rows, b=1.0, alpha=0.01)(distinct(2), cap.clone())
    for i in range(2):
        alone = PriorSwapLogitsProcessor(EOS, target=lambda ids, i=i: rows[i:i + 1], b=1.0, alpha=0.01)(
            distinct(2)[i:i + 1], cap[i:i + 1].clone())
        assert torch.allclose(both[i], alone[0], atol=1e-6)


def test_bad_settings_are_refused():
    with pytest.raises(ValueError):
        PriorSwapLogitsProcessor(EOS, a=0.3)                 # a prior weight with no prior
    with pytest.raises(ValueError):
        PriorSwapLogitsProcessor(EOS, b=0.3)
    with pytest.raises(ValueError):
        PriorSwapLogitsProcessor(EOS, target=Fixed(logp(1.0)), b=-1)
    with pytest.raises(ValueError):
        PriorSwapLogitsProcessor(EOS, target=Fixed(logp(1.0)), b=1, alpha=0)
    with pytest.raises(ValueError):
        PlausibleOnlyLogitsProcessor(0, EOS)
    with pytest.raises(ValueError, match="vocabulary"):
        PriorSwapLogitsProcessor(EOS, target=Fixed(logp(.5, .5)), b=1)(IDS, logp(.5, .3, .2))


def test_the_limit_alone_keeps_the_captioners_scores_for_the_allowed_tokens():
    cap = logp(.60, .30, .06, .04)
    out = PlausibleOnlyLogitsProcessor(0.1, eos_id=1)(IDS, cap.clone())
    assert torch.exp(out[0]).tolist() == pytest.approx([.60 / .96, .30 / .96, .06 / .96, 0.0], abs=1e-5)


def test_the_limit_alone_is_the_fusion_with_a_language_model_that_has_no_preference():
    """So the control differs from a fusion row in the language models only."""
    torch.manual_seed(1)
    scores = torch.randn(3, 12)
    uniform = Fixed(torch.full((1, 12), -math.log(12)))
    for alpha in (0.05, 0.3, 1.0):
        fused = PriorSwapLogitsProcessor(EOS, target=uniform, prior=uniform, a=0.7, b=1.3, alpha=alpha)(
            distinct(3), scores.clone())
        alone = PlausibleOnlyLogitsProcessor(alpha, EOS)(distinct(3), scores.clone())
        assert torch.equal(torch.isinf(alone), torch.isinf(fused))
        assert torch.allclose(alone[~torch.isinf(alone)], fused[~torch.isinf(fused)], atol=1e-5)


def test_eos_bias_moves_only_the_chance_of_ending():
    cap = logp(.5, .3, .2)
    assert EosBiasLogitsProcessor(1, 0.0)(IDS, cap) is cap
    up = torch.exp(EosBiasLogitsProcessor(1, 1.0)(IDS, cap.clone()))[0]
    down = torch.exp(EosBiasLogitsProcessor(1, -1.0)(IDS, cap.clone()))[0]
    assert up[1] > 0.3 > down[1]
    assert up.sum().item() == pytest.approx(1.0, abs=1e-5)
    assert (up[0] / up[2]).item() == pytest.approx(2.5, abs=1e-4)       # the other tokens keep their ratio
    assert (up[1] / up[0]).item() == pytest.approx(0.6 * math.e, abs=1e-4)


def test_a_push_in_the_fusion_moves_only_the_chance_of_ending():
    """The same knob as the length control, on the fused scores: the odds of
    ending change by exp(push), and the other tokens keep their ratios."""
    cap = logp(.4, .3, .2, .1)
    prior, target = Fixed(logp(.4, .3, .2, .1)), Fixed(logp(.1, .2, .3, .4))

    def fused(push):
        processor = PriorSwapLogitsProcessor(EOS, target=target, prior=prior, a=0.5, b=0.8, alpha=0.05, eos_bias=push)
        return torch.exp(processor(IDS, cap.clone()))[0]

    none, longer, shorter = fused(0.0), fused(-1.5), fused(1.5)
    assert longer[EOS] < none[EOS] < shorter[EOS]
    for pushed, push in ((longer, -1.5), (shorter, 1.5)):
        assert pushed.sum().item() == pytest.approx(1.0, abs=1e-5)
        assert (pushed[1:] / pushed[1:].sum()).tolist() == pytest.approx((none[1:] / none[1:].sum()).tolist(), abs=1e-5)
        odds = lambda x: (x[EOS] / (1 - x[EOS])).item()
        assert odds(pushed) == pytest.approx(odds(none) * math.exp(push), rel=1e-4)


def test_a_push_cannot_end_a_caption_where_the_captioner_would_not():
    cap = logp(.01, .59, .40)                               # ending (token 0) is under the limit
    target = Fixed(logp(.98, .01, .01))
    out = PriorSwapLogitsProcessor(EOS, target=target, b=1.0, alpha=0.1, eos_bias=50.0)(IDS, cap.clone())
    assert out[0, EOS].item() == NEG_INF


def test_a_push_goes_with_a_language_model():
    with pytest.raises(ValueError, match="EosBiasLogitsProcessor"):
        PriorSwapLogitsProcessor(EOS, eos_bias=-1.0)
    assert PriorSwapLogitsProcessor(EOS, target=Fixed(logp(.5, .5)), b=0.3).eos_bias == 0.0


# ---------- real beams and filler beams ----------

def kinds(out, eos):
    """Per row: 'real' (some token has an ordinary score), 'filler' (every
    token far below any caption, ending impossible), or 'ending' (only the
    end token can be chosen)."""
    result = []
    for row in out:
        others = torch.cat([row[:eos], row[eos + 1:]])
        if (row > -1e20).any() and not (row[eos] == 0 and torch.isinf(others).all()):
            result.append("real")
        elif row[eos] == 0:
            result.append("ending")
        else:
            assert torch.isinf(row[eos]) and (others == DEAD).all()
            result.append("filler")
    return result


def test_at_the_first_step_the_copies_of_the_prompt_are_fillers():
    """Beam search starts with num_beams copies of the prompt."""
    target = Fixed(logp(.25, .25, .25, .25))
    proc = PriorSwapLogitsProcessor(3, target=target, b=1.0, alpha=0.5)
    out = proc(torch.tensor([[7, 8]] * 3), logp(.5, .3, .15, .05).repeat(3, 1))
    assert kinds(out, 3) == ["real", "filler", "filler"]
    assert [ids.shape[0] for ids in target.seen] == [1]     # the LM is run for the real beam only


def test_a_beam_is_real_only_if_its_last_token_was_allowed():
    proc = PlausibleOnlyLogitsProcessor(0.5, eos_id=3)
    step = logp(.5, .3, .15, .05)                           # tokens 0 and 1 are allowed
    proc(torch.tensor([[7, 8]] * 3), step.repeat(3, 1))
    out = proc(torch.tensor([[7, 8, 0], [7, 8, 1], [7, 8, 2]]), step.repeat(3, 1))
    assert kinds(out, 3) == ["real", "real", "filler"]      # token 2 was not allowed after [7, 8]
    # A filler stays a filler whatever it does next, and so does a copy of a better beam.
    out = proc(torch.tensor([[7, 8, 0, 1], [7, 8, 2, 0], [7, 8, 0, 1]]), step.repeat(3, 1))
    assert kinds(out, 3) == ["real", "filler", "filler"]


def test_when_no_real_beam_is_left_the_fillers_end():
    """Otherwise the search would run to the token limit for nothing."""
    target = Fixed(logp(.25, .25, .25, .25))
    proc = PriorSwapLogitsProcessor(3, target=target, b=1.0, alpha=0.5)
    step = logp(.5, .3, .15, .05)
    proc(torch.tensor([[7, 8]] * 3), step.repeat(3, 1))
    calls = len(target.seen)
    out = proc(torch.tensor([[7, 8, 2], [7, 8, 3], [7, 8, 2]]), step.repeat(3, 1))
    assert kinds(out, 3) == ["ending"] * 3
    assert len(target.seen) == calls                        # no LM is run for fillers


def test_a_processor_used_for_a_second_generation_starts_afresh():
    proc = PlausibleOnlyLogitsProcessor(0.5, eos_id=3)
    step = logp(.5, .3, .15, .05)
    proc(torch.tensor([[7, 8]]), step)
    proc(torch.tensor([[7, 8, 0]]), step)
    out = proc(torch.tensor([[5, 6, 4, 4, 4]] * 2), step.repeat(2, 1))      # another, longer prompt
    assert kinds(out, 3) == ["real", "filler"]


# ---------- what the scorers are shown ----------

class Recorder(torch.nn.Module):
    """A language model that records its input and returns fixed logits."""

    def __init__(self, vocab):
        super().__init__()
        self.vocab, self.contexts = vocab, []

    def forward(self, input_ids):
        self.contexts.append(input_ids.clone())
        logits = torch.zeros(*input_ids.shape, self.vocab)
        logits[..., 5] = 2.0
        return type("Out", (), {"logits": logits})


def test_the_lm_sees_its_own_prefix_and_the_generated_words_only(tokenizer):
    """Not the captioner's prompt, which may hold retrieved captions or labels."""
    prefix = lm_prefix_ids(tokenizer, 9)
    prompt = tokenizer("Similar sounds: a dog barks\n\nThis audio sounds like", add_special_tokens=False)["input_ids"]
    generated = [[11, 12, 13], [21, 22, 23]]
    input_ids = torch.tensor([[9, *prompt, *g] for g in generated])
    lm = Recorder(len(tokenizer))
    out = LMScorer(lm, prefix, suffix_start=1 + len(prompt))(input_ids)
    assert lm.contexts[0].tolist() == [prefix + g for g in generated]
    assert out.shape == (2, len(tokenizer))
    assert torch.exp(out).sum(-1).tolist() == pytest.approx([1.0, 1.0], abs=1e-5)
    assert out.argmax(-1).tolist() == [5, 5]


def test_at_the_first_step_the_lm_sees_exactly_the_captioners_input_when_there_is_no_retrieval(tokenizer):
    prefix = lm_prefix_ids(tokenizer, 9)
    lm = Recorder(len(tokenizer))
    LMScorer(lm, prefix, suffix_start=len(prefix))(torch.tensor([prefix]))
    assert lm.contexts[0].tolist() == [prefix]


def features(world, split="val", key=None):
    with h5py.File(world["feats"] / f"audiocaps_{split}.hdf5", "r") as f:
        return torch.from_numpy(np.asarray(f[key or next(iter(VAL))][()], dtype=np.float32)).unsqueeze(0)


def test_zero_audio_scorer_is_the_captioner_with_its_audio_set_to_zero(world, captioner, tokenizer):
    prefix = lm_prefix_ids(tokenizer, tokenizer.bos_token_id)
    input_ids = torch.tensor([prefix + [20, 21], prefix + [30, 31], prefix + [40, 41]])
    out = ZeroAudioScorer(captioner, (ENC_LEN, HIDDEN))(input_ids)
    with torch.no_grad():
        want = captioner(encoder_outputs=BaseModelOutput(last_hidden_state=torch.zeros(3, ENC_LEN, HIDDEN)),
                         decoder_input_ids=input_ids).logits[:, -1]
        heard = captioner(encoder_outputs=BaseModelOutput(last_hidden_state=features(world).repeat(3, 1, 1)),
                          decoder_input_ids=input_ids).logits[:, -1]
    assert out.shape == (3, len(tokenizer))
    assert torch.allclose(out, torch.log_softmax(want, -1), atol=1e-5)
    assert not torch.allclose(out, torch.log_softmax(heard, -1), atol=1e-3)     # the audio does matter to this model
    with pytest.raises(ValueError):
        ZeroAudioScorer(captioner, (1, ENC_LEN, HIDDEN))


# ---------- through generation ----------

def caption(model, tokenizer, feats, num_beams):
    start = tokenizer.bos_token_id
    return generate_caption(model=model, tokenizer=tokenizer, encoder_hidden=feats, decoder_start_id=start,
                            prompt_ids=lm_prefix_ids(tokenizer, start)[1:], eos_id=tokenizer.eos_token_id,
                            max_new_tokens=12, num_beams=num_beams, device=torch.device("cpu"),
                            length_penalty=0.0, return_stop_reason=True)


@pytest.mark.parametrize("num_beams", [1, 3])
def test_switched_off_generation_is_unchanged(world, captioner, tokenizer, num_beams):
    target = Fixed(torch.log_softmax(torch.randn(1, len(tokenizer)), -1))
    for key in VAL:
        feats = features(world, key=key)
        plain = caption(captioner, tokenizer, feats, num_beams)
        off = caption(WithProcessor(captioner, PriorSwapLogitsProcessor(tokenizer.eos_token_id, target=target,
                                                                        a=0, b=0)), tokenizer, feats, num_beams)
        assert off == plain


def test_with_only_the_top_token_allowed_greedy_generation_is_unchanged(world, captioner, tokenizer):
    """alpha = 1 leaves the captioner's first choice as the only candidate, so
    no weight on any LM can change a greedy caption."""
    torch.manual_seed(3)
    target = Fixed(torch.log_softmax(5 * torch.randn(1, len(tokenizer)), -1))
    prior = Fixed(torch.log_softmax(5 * torch.randn(1, len(tokenizer)), -1))
    for key in VAL:
        feats = features(world, key=key)
        proc = PriorSwapLogitsProcessor(tokenizer.eos_token_id, target=target, prior=prior, a=1.0, b=3.0, alpha=1.0)
        assert caption(WithProcessor(captioner, proc), tokenizer, feats, 1) == caption(captioner, tokenizer, feats, 1)


@pytest.mark.parametrize("num_beams", [1, 3])
def test_a_target_that_only_wants_to_stop_ends_the_caption_at_once(world, captioner, tokenizer, num_beams):
    wants_eos = torch.full((1, len(tokenizer)), -30.0)
    wants_eos[0, tokenizer.eos_token_id] = 0.0
    proc = PriorSwapLogitsProcessor(tokenizer.eos_token_id, target=Fixed(torch.log_softmax(wants_eos, -1)),
                                    b=5.0, alpha=1e-12)
    text, reason = caption(WithProcessor(captioner, proc), tokenizer, features(world), num_beams)
    assert (text, reason) == ("", "eos")


@pytest.mark.parametrize("num_beams", [1, 3])
def test_the_scorers_are_given_real_beams_only_with_the_full_decoder_input(world, captioner, tokenizer, num_beams):
    target = Fixed(torch.log_softmax(torch.randn(1, len(tokenizer)), -1))
    caption(WithProcessor(captioner, PriorSwapLogitsProcessor(tokenizer.eos_token_id, target=target, b=0.5)),
            tokenizer, features(world), num_beams)
    prefix = lm_prefix_ids(tokenizer, tokenizer.bos_token_id)
    assert target.seen and target.seen[0].tolist() == [prefix]         # one real beam at the first step
    assert all(1 <= ids.shape[0] <= num_beams for ids in target.seen)
    lengths = [ids.shape[1] for ids in target.seen]
    assert lengths == sorted(set(lengths)) and lengths[0] == len(prefix)
    for ids in target.seen:
        assert ids[:, : len(prefix)].tolist() == [prefix] * ids.shape[0]
        assert len({tuple(row) for row in ids.tolist()}) == ids.shape[0]         # no beam twice


def test_a_filler_beam_handed_back_as_the_caption_is_an_error(world, captioner, tokenizer):
    class Broken(LogitsProcessor):
        def __call__(self, input_ids, scores):
            return torch.full_like(scores, DEAD)
    with pytest.raises(RuntimeError, match="filler beam"):
        caption(WithProcessor(captioner, Broken()), tokenizer, features(world), 3)


# ---------- against a separate implementation of the search ----------

NUM_BEAMS, MAX_NEW = 3, 25


def reference_beam_search(next_scores, start, eos):
    """Beam search over allowed tokens only, written without Hugging Face:
    3 beams, captions scored by their summed log-probability (length penalty
    0), stop once 3 captions are finished, as in the training job.

    next_scores(sequence) -> {token: log-probability} for the allowed tokens.
    Returns the finished captions as (score, sequence), best first.
    """
    beams, finished, done = [(0.0, list(start))], [], False

    def finish(score, seq):
        if len(finished) < NUM_BEAMS or score > min(finished)[0]:
            finished.append((score, seq))
            if len(finished) > NUM_BEAMS:
                finished.remove(min(finished))

    for _ in range(MAX_NEW):
        candidates = sorted(((score + lp, seq, tok) for score, seq in beams
                             for tok, lp in next_scores(seq).items()), key=lambda c: -c[0])[: 2 * NUM_BEAMS]
        beams = []
        for rank, (score, seq, tok) in enumerate(candidates):
            if tok == eos:
                if rank < NUM_BEAMS:
                    finish(score, seq + [tok])
            else:
                beams.append((score, seq + [tok]))
            if len(beams) == NUM_BEAMS:
                break
        if len(finished) >= NUM_BEAMS:
            done = True
            break
        if not beams:
            break
    if not done:
        for score, seq in beams:
            finish(score, seq)
    return sorted(finished, key=lambda f: -f[0])


def allowed_scores(generator, other, alpha, a, b):
    """The fusion's arithmetic, written out once more for the reference:
    generator minus a x other plus b x other-shifted, over the allowed tokens."""
    @torch.no_grad()
    def next_scores(seq):
        ids = torch.tensor([seq])
        logp = torch.log_softmax(generator(input_ids=ids).logits[0, -1].double(), -1)
        keep = logp >= logp.max() + math.log(alpha)
        fused = logp.clone()
        if other is not None:
            extra = torch.log_softmax(other(input_ids=ids).logits[0, -1].double(), -1)
            fused = fused + b * extra - a * torch.roll(extra, 1)      # any second distribution will do as a prior
        fused = torch.log_softmax(fused.masked_fill(~keep, NEG_INF), -1)
        return {tok: fused[tok].item() for tok in keep.nonzero().flatten().tolist()}
    return next_scores


class Rolled:
    """The other LM's distribution with every token shifted by one: a stand-in prior."""

    def __init__(self, scorer):
        self.scorer = scorer

    def __call__(self, input_ids):
        return torch.roll(self.scorer(input_ids), 1, dims=-1)


@pytest.fixture(scope="module")
def lms(style_lms):
    """The tiny style LMs, used here as confident text generators: after a
    few epochs on 16 captions they often allow a single next token, which is
    the situation that needs the bookkeeping."""
    from style_prior.lm_utils import load_style_lm
    return {name: load_style_lm(path, torch.device("cpu"))[0] for name, path in style_lms.items()}


@pytest.mark.parametrize("alpha", [0.02, 0.1, 0.3, 0.5, 0.9])
@pytest.mark.parametrize("generator, other, a, b", [
    ("short", None, 0, 0), ("long", None, 0, 0), ("all", None, 0, 0),
    ("all", "short", 0, 0.6), ("all", "long", 0.3, 0.6), ("short", "long", 0.5, 2.0), ("long", "short", 0.5, 2.0),
])
def test_beam_search_is_the_reference_search_over_allowed_tokens(lms, tokenizer, generator, other, a, b, alpha):
    eos, prefix = tokenizer.eos_token_id, lm_prefix_ids(tokenizer, tokenizer.bos_token_id)
    if other is None:
        proc = PlausibleOnlyLogitsProcessor(alpha, eos)
    else:
        scorer = LMScorer(lms[other], prefix, len(prefix))
        proc = PriorSwapLogitsProcessor(eos, target=scorer, prior=Rolled(scorer) if a else None, a=a, b=b, alpha=alpha)
    out = lms[generator].generate(
        input_ids=torch.tensor([prefix]), attention_mask=torch.ones(1, len(prefix), dtype=torch.long),
        max_new_tokens=MAX_NEW, num_beams=NUM_BEAMS, num_return_sequences=NUM_BEAMS, length_penalty=0.0,
        early_stopping=True, eos_token_id=eos, pad_token_id=tokenizer.pad_token_id,
        logits_processor=LogitsProcessorList([proc]), return_dict_in_generate=True, output_scores=True)
    want = reference_beam_search(allowed_scores(lms[generator], lms[other] if other else None, alpha, a, b),
                                 prefix, eos)
    assert want, "the reference found no caption"

    def trimmed(seq):                                       # shorter captions are padded in the batch returned
        seq = seq.tolist()
        return seq[: seq.index(eos, len(prefix)) + 1] if eos in seq[len(prefix):] else seq
    got = [(score.item(), trimmed(seq)) for score, seq in zip(out.sequences_scores, out.sequences)]
    real = [(score, seq) for score, seq in got if score > -1e20]
    # The best caption is the reference's, with the reference's score.
    assert real[0][1] == want[0][1]
    assert real[0][0] == pytest.approx(want[0][0], abs=2e-3)
    # Every real caption returned is one the reference finished, and nothing but fillers besides.
    assert [seq for _, seq in real] == [seq for _, seq in want]
    assert all(score <= DEAD for score, _ in got[len(real):])
