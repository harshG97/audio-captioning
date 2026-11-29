"""The fusion arithmetic, what each scorer is shown, and that switching the
fusion off leaves decoding exactly as it was."""
import math

import h5py
import numpy as np
import pytest
import torch
from transformers.modeling_outputs import BaseModelOutput

from evaluate import generate_caption
from style_prior.fusion import (EosBiasLogitsProcessor, LMScorer, PlausibleOnlyLogitsProcessor,
                                PriorSwapLogitsProcessor, WithProcessor, ZeroAudioScorer)
from style_prior.lm_format import lm_prefix_ids
from style_prior.tests.conftest import ENC_LEN, HIDDEN, VAL


def logp(*probs):
    return torch.log(torch.tensor([list(probs)], dtype=torch.float32))


class Fixed:
    """A scorer that returns the same distribution for every row."""

    def __init__(self, row):
        self.row, self.seen = row, []

    def __call__(self, input_ids):
        self.seen.append(input_ids.clone())
        return self.row.expand(input_ids.shape[0], -1)


IDS = torch.zeros((1, 3), dtype=torch.long)


# ---------- arithmetic ----------

def test_off_returns_its_input_untouched():
    scores = torch.randn(2, 6)
    target = Fixed(logp(.2, .2, .2, .2, .1, .1))
    assert PriorSwapLogitsProcessor(target=target, a=0, b=0)(IDS.expand(2, -1), scores) is scores
    assert not target.seen                                  # the LM is not even run


def test_scores_are_captioner_minus_prior_plus_target_renormalised():
    cap = logp(.5, .3, .15, .05)
    prior, target = Fixed(logp(.7, .1, .1, .1)), Fixed(logp(.1, .6, .2, .1))
    out = PriorSwapLogitsProcessor(target=target, prior=prior, a=0.5, b=0.8, alpha=0.2)(IDS, cap.clone())
    # 0.05 is under 0.2 x 0.5, so the last token is out; the other three are fused.
    raw = [math.log(c) - 0.5 * math.log(p) + 0.8 * math.log(t)
           for c, p, t in [(.5, .7, .1), (.3, .1, .6), (.15, .1, .2)]]
    norm = math.log(sum(math.exp(x) for x in raw))
    assert out[0, :3].tolist() == pytest.approx([x - norm for x in raw], abs=1e-5)
    assert out[0, 3] == float("-inf")
    assert torch.exp(out[0, :3]).sum().item() == pytest.approx(1.0, abs=1e-5)
    assert out[0].argmax().item() == 1                      # the target's word wins over the captioner's first choice


def test_a_token_the_captioner_finds_implausible_cannot_be_chosen():
    """However much the target LM wants it and the prior dislikes it."""
    cap = logp(.90, .09, .01)
    prior, target = Fixed(logp(.98, .019999, .000001)), Fixed(logp(.000001, .000001, .999998))
    out = PriorSwapLogitsProcessor(target=target, prior=prior, a=1.0, b=5.0, alpha=0.1)(IDS, cap.clone())
    assert out[0, 2] == float("-inf")
    assert torch.isfinite(out[0, :2]).all()
    # With no limit the same token would have won: this is what alpha prevents.
    free = PriorSwapLogitsProcessor(target=target, prior=prior, a=1.0, b=5.0, alpha=1e-9)(IDS, cap.clone())
    assert free[0].argmax().item() == 2


def test_the_captioners_top_token_always_stays():
    cap = logp(.6, .3, .1)
    out = PriorSwapLogitsProcessor(target=Fixed(logp(.001, .5, .499)), b=3.0, alpha=1.0)(IDS, cap.clone())
    assert out[0].tolist() == [0.0, float("-inf"), float("-inf")]


def test_raw_logits_and_log_probabilities_give_the_same_result():
    """Greedy search hands over raw logits, beam search log-probabilities."""
    torch.manual_seed(0)
    logits = torch.randn(3, 9)
    proc = PriorSwapLogitsProcessor(target=Fixed(torch.log_softmax(torch.randn(1, 9), -1)),
                                    prior=Fixed(torch.log_softmax(torch.randn(1, 9), -1)), a=0.3, b=0.6)
    ids = IDS.expand(3, -1)
    from_logits, from_logp = proc(ids, logits.clone()), proc(ids, torch.log_softmax(logits, -1))
    assert torch.allclose(from_logits, from_logp, atol=1e-5)
    assert torch.allclose(proc(ids, logits + 7.0), from_logits, atol=1e-5)


def test_each_beam_is_fused_on_its_own():
    cap = torch.cat([logp(.5, .3, .2), logp(.2, .3, .5)])
    rows = torch.cat([logp(.1, .8, .1), logp(.8, .1, .1)])

    def target(input_ids):
        return rows
    both = PriorSwapLogitsProcessor(target=target, b=1.0, alpha=0.01)(IDS.expand(2, -1), cap.clone())
    for i in range(2):
        alone = PriorSwapLogitsProcessor(target=lambda ids, i=i: rows[i:i + 1], b=1.0, alpha=0.01)(IDS, cap[i:i + 1].clone())
        assert torch.allclose(both[i], alone[0], atol=1e-6)


def test_bad_settings_are_refused():
    with pytest.raises(ValueError):
        PriorSwapLogitsProcessor(a=0.3)                      # a prior weight with no prior
    with pytest.raises(ValueError):
        PriorSwapLogitsProcessor(b=0.3)
    with pytest.raises(ValueError):
        PriorSwapLogitsProcessor(target=Fixed(logp(1.0)), b=-1)
    with pytest.raises(ValueError):
        PriorSwapLogitsProcessor(target=Fixed(logp(1.0)), b=1, alpha=0)
    with pytest.raises(ValueError, match="vocabulary"):
        PriorSwapLogitsProcessor(target=Fixed(logp(.5, .5)), b=1)(IDS, logp(.5, .3, .2))


def test_the_limit_alone_keeps_the_captioners_scores_for_the_allowed_tokens():
    cap = logp(.60, .30, .06, .04)
    out = PlausibleOnlyLogitsProcessor(0.1)(IDS, cap.clone())
    assert torch.exp(out[0]).tolist() == pytest.approx([.60 / .96, .30 / .96, .06 / .96, 0.0], abs=1e-5)
    with pytest.raises(ValueError):
        PlausibleOnlyLogitsProcessor(0)


def test_the_limit_alone_is_the_fusion_with_a_language_model_that_has_no_preference():
    """So the control differs from a fusion row in the language models only."""
    torch.manual_seed(1)
    scores = torch.randn(3, 12)
    uniform = Fixed(torch.full((1, 12), -math.log(12)))
    ids = IDS.expand(3, -1)
    for alpha in (0.05, 0.3, 1.0):
        fused = PriorSwapLogitsProcessor(target=uniform, prior=uniform, a=0.7, b=1.3, alpha=alpha)(ids, scores.clone())
        assert torch.allclose(PlausibleOnlyLogitsProcessor(alpha)(ids, scores.clone()), fused, atol=1e-5)


def test_eos_bias_moves_only_the_chance_of_ending():
    cap = logp(.5, .3, .2)
    assert EosBiasLogitsProcessor(1, 0.0)(IDS, cap) is cap
    up = torch.exp(EosBiasLogitsProcessor(1, 1.0)(IDS, cap.clone()))[0]
    down = torch.exp(EosBiasLogitsProcessor(1, -1.0)(IDS, cap.clone()))[0]
    assert up[1] > 0.3 > down[1]
    assert up.sum().item() == pytest.approx(1.0, abs=1e-5)
    assert (up[0] / up[2]).item() == pytest.approx(2.5, abs=1e-4)       # the other tokens keep their ratio
    assert (up[1] / up[0]).item() == pytest.approx(0.6 * math.e, abs=1e-4)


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
        off = caption(WithProcessor(captioner, PriorSwapLogitsProcessor(target=target, a=0, b=0)),
                      tokenizer, feats, num_beams)
        assert off == plain


def test_with_only_the_top_token_allowed_greedy_generation_is_unchanged(world, captioner, tokenizer):
    """alpha = 1 leaves the captioner's first choice as the only candidate, so
    no weight on any LM can change a greedy caption."""
    torch.manual_seed(3)
    target = Fixed(torch.log_softmax(5 * torch.randn(1, len(tokenizer)), -1))
    prior = Fixed(torch.log_softmax(5 * torch.randn(1, len(tokenizer)), -1))
    for key in VAL:
        feats = features(world, key=key)
        fused = caption(WithProcessor(captioner, PriorSwapLogitsProcessor(target=target, prior=prior, a=1.0, b=3.0,
                                                                          alpha=1.0)), tokenizer, feats, 1)
        assert fused == caption(captioner, tokenizer, feats, 1)


@pytest.mark.parametrize("num_beams", [1, 3])
def test_a_target_that_only_wants_to_stop_ends_the_caption_at_once(world, captioner, tokenizer, num_beams):
    wants_eos = torch.full((1, len(tokenizer)), -30.0)
    wants_eos[0, tokenizer.eos_token_id] = 0.0
    proc = PriorSwapLogitsProcessor(target=Fixed(torch.log_softmax(wants_eos, -1)), b=5.0, alpha=1e-12)
    text, reason = caption(WithProcessor(captioner, proc), tokenizer, features(world), num_beams)
    assert (text, reason) == ("", "eos")


@pytest.mark.parametrize("num_beams", [1, 3])
def test_the_scorers_are_called_with_one_row_per_beam_and_the_full_decoder_input(world, captioner, tokenizer,
                                                                                    num_beams):
    target = Fixed(torch.log_softmax(torch.randn(1, len(tokenizer)), -1))
    caption(WithProcessor(captioner, PriorSwapLogitsProcessor(target=target, b=0.5)), tokenizer,
            features(world), num_beams)
    prefix = lm_prefix_ids(tokenizer, tokenizer.bos_token_id)
    assert target.seen and all(ids.shape[0] == num_beams for ids in target.seen)
    assert [ids.shape[1] for ids in target.seen] == list(range(len(prefix), len(prefix) + len(target.seen)))
    assert all(ids[:, : len(prefix)].tolist() == [prefix] * num_beams for ids in target.seen)


def test_fused_beam_search_ends_normally_with_a_finite_score(world, captioner, tokenizer, style_lms):
    """A real style LM, a zero-audio prior and a tight alpha: at many steps a
    beam has a single allowed token, so there are fewer candidates than beam
    search asks for. The caption returned must still be a real, finite one."""
    from transformers import LogitsProcessorList
    from style_prior.lm_utils import load_style_lm
    lm, _, _ = load_style_lm(style_lms["short"], torch.device("cpu"))
    prefix = lm_prefix_ids(tokenizer, tokenizer.bos_token_id)
    for key in VAL:
        feats = features(world, key=key)
        proc = PriorSwapLogitsProcessor(target=LMScorer(lm, prefix, len(prefix)),
                                        prior=ZeroAudioScorer(captioner, (ENC_LEN, HIDDEN)), a=0.3, b=0.6, alpha=0.5)
        out = captioner.generate(
            encoder_outputs=BaseModelOutput(last_hidden_state=feats), decoder_input_ids=torch.tensor([prefix]),
            max_new_tokens=12, num_beams=3, length_penalty=0.0, early_stopping=True,
            eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
            logits_processor=LogitsProcessorList([proc]), return_dict_in_generate=True, output_scores=True)
        assert torch.isfinite(out.sequences_scores).all()
        new = out.sequences[0, len(prefix):]
        assert 1 <= len(new) <= 12
        # and the same caption comes out of the project's own generation function
        text, reason = caption(WithProcessor(captioner, proc), tokenizer, feats, 3)
        kept = new[:-1] if new[-1] == tokenizer.eos_token_id else new
        assert text == tokenizer.decode(kept.tolist(), skip_special_tokens=True).strip()
        assert reason == ("eos" if new[-1] == tokenizer.eos_token_id else "max_new_tokens")
