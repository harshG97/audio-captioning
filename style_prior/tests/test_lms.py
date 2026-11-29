"""Training a style LM and the perplexity table."""
import json

import pytest
import torch

from style_prior import lm_format, perplexity, train_style_lm
from style_prior.lm_utils import encode, load_style_lm, pad_batch, token_nll
from style_prior.tests.conftest import TRAIN


def test_a_trained_lm_records_the_captioners_layout(world, tokenizer, style_lms):
    info = lm_format.read_info(style_lms["short"])
    start = lm_format.run_start_id(str(world["run"]), tokenizer)
    assert info["eos_token_id"] == tokenizer.eos_token_id and info["start_token_id"] == start
    assert info["set"] == "short" and info["n_train"] + info["n_heldout"] == info["n_captions"]
    lm_format.check_compatible(style_lms["short"], info, tokenizer, start)
    _, lm_tokenizer, _ = load_style_lm(style_lms["short"], torch.device("cpu"))
    assert lm_tokenizer.eos_token == "." and lm_tokenizer.get_vocab() == tokenizer.get_vocab()


def test_training_lowers_the_held_out_loss_and_keeps_the_best_epoch(style_lms):
    for name in ("short", "long", "all"):
        info = lm_format.read_info(style_lms[name])
        assert info["heldout_loss"] < info["heldout_loss_before"]
        assert 1 <= info["best_epoch"] <= info["epochs"]


def test_the_saved_weights_give_the_recorded_held_out_loss(world, style_lms):
    """The weights on disk are the best epoch's, not the last one's."""
    info = lm_format.read_info(style_lms["all"])
    model, tokenizer, _ = load_style_lm(style_lms["all"], torch.device("cpu"))
    captions = lm_format.load_captions(info["captions"])
    _, held = train_style_lm.split_heldout(len(captions), info["heldout_fraction"], info["seed"])
    examples = encode(tokenizer, [captions[i] for i in held], info["start_token_id"], info["max_length"])
    assert token_nll(model, examples, tokenizer.pad_token_id, torch.device("cpu")) == pytest.approx(
        info["heldout_loss"], abs=1e-3)


def test_each_style_lm_fits_its_own_style_best(world, style_lms):
    short = [c for c in TRAIN if len(c.split()) <= 4]
    long = [c for c in TRAIN if len(c.split()) >= 11]
    loss = {}
    for name in ("short", "long"):
        model, tokenizer, info = load_style_lm(style_lms[name], torch.device("cpu"))
        for style, captions in (("short", short), ("long", long)):
            loss[name, style] = token_nll(model, encode(tokenizer, captions, info["start_token_id"], 128),
                                          tokenizer.pad_token_id, torch.device("cpu"))
    assert loss["short", "short"] < loss["long", "short"]
    assert loss["long", "long"] < loss["short", "long"]


def test_padding_does_not_change_the_loss(world, tokenizer, style_lms):
    model, _, info = load_style_lm(style_lms["all"], torch.device("cpu"))
    examples = encode(tokenizer, ["a dog barks.", TRAIN[11]], info["start_token_id"], 128)
    together = token_nll(model, examples, tokenizer.pad_token_id, torch.device("cpu"), batch_size=2)
    n = [sum(x != -100 for x in lab) for _, lab in examples]
    apart = [token_nll(model, [e], tokenizer.pad_token_id, torch.device("cpu")) for e in examples]
    assert together == pytest.approx((apart[0] * n[0] + apart[1] * n[1]) / sum(n), abs=1e-4)
    input_ids, mask, labels = pad_batch(examples, tokenizer.pad_token_id, torch.device("cpu"))
    assert mask.sum(1).tolist() == [len(ids) for ids, _ in examples]
    assert (labels[0, len(examples[0][1]):] == -100).all()


def test_heldout_split_is_fixed_and_disjoint():
    train, held = train_style_lm.split_heldout(100, 0.05, seed=0)
    assert (train, held) == train_style_lm.split_heldout(100, 0.05, seed=0)
    assert len(held) == 5 and not set(train) & set(held) and sorted(train + held) == list(range(100))
    with pytest.raises(SystemExit):
        train_style_lm.split_heldout(3, 0.05, seed=0)


def test_a_base_model_with_another_vocabulary_is_refused(world, tmp_path):
    from transformers import GPT2Config, GPT2LMHeadModel
    other = tmp_path / "other_lm"
    GPT2LMHeadModel(GPT2Config(vocab_size=50, n_positions=32, n_embd=8, n_layer=1, n_head=1)).save_pretrained(other)
    sets = world["scratch"] / "style_prior" / "sets"
    with pytest.raises(SystemExit, match="do not share a vocabulary"):
        train_style_lm.main(["--captions", str(sets / "short.json"), "--captioner", str(world["run"]),
                             "--base_model", str(other), "--output_dir", str(tmp_path / "out"), "--device", "cpu"])
    assert not (tmp_path / "out").exists()


def test_perplexity_table(world, style_lms, tmp_path, capsys):
    out = tmp_path / "ppl.json"
    perplexity.main(["--lm", style_lms["short"], style_lms["long"] + "/",
                     "--csv", f"val:{world['data'] / 'val.csv'}", f"test:{world['data'] / 'test.csv'}",
                     "--output", str(out), "--device", "cpu"])
    table = json.loads(out.read_text())
    assert set(table["loss"]) == {"short", "long"} and set(table["loss"]["short"]) == {"val", "test"}
    assert table["n_captions"] == {"val": 6, "test": 6}
    printed = capsys.readouterr().out
    assert "short minus long" in printed and table["verdict"] in printed


@pytest.mark.parametrize("table, expected", [
    ({"short": {"val": 2.0, "test": 3.0}, "long": {"val": 2.5, "test": 2.6}},
     "They cross: short fits val better, long fits test better. Relative to long, short is 0.900 better on val than on test"),
    ({"short": {"val": 2.0, "test": 2.4}, "long": {"val": 2.5, "test": 2.6}},
     "No crossing: short fits both sets better. Relative to long, short is 0.300 better on val than on test"),
    ({"short": {"val": 2.6, "test": 2.0}, "long": {"val": 2.5, "test": 2.6}},
     "They cross: long fits val better, short fits test better. Relative to long, short is 0.700 better on test than on val"),
])
def test_crossing_verdict(table, expected):
    assert expected in perplexity.crossing(table, ["val", "test"])


def test_crossing_needs_two_sets_and_two_lms():
    assert perplexity.crossing({"a": {"val": 1.0}}, ["val"]) == ""
    assert perplexity.crossing({"a": {"val": 1.0, "test": 1.0}}, ["val", "test"]) == ""
