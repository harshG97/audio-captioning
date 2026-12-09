"""style_prior/enclap_model.py and enclap_decode.py: EnCLAP loaded and decoded as their code does it.

The model tests use their own classes (modeling/enclap_bart.py) with a tiny random config, so they
need their repository: ENCLAP_DIR, or a clone at /tmp/enclap_code. Without it they are skipped.
"""
import json
import os
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from style_prior import enclap_decode as ed
from style_prior import enclap_features as ef
from style_prior import enclap_model as em

ENCLAP_DIR = os.environ.get("ENCLAP_DIR") or "/tmp/enclap_code"
needs_enclap = pytest.mark.skipif(not Path(ENCLAP_DIR, "modeling", "enclap_bart.py").is_file(),
                                  reason="EnCLAP's repository not found (set ENCLAP_DIR)")
CODEBOOKS, CLAP = 4, 8


class Tok:
    """Stands in for BART's tokenizer: one word per token, special tokens (0 to 3) left out, a capital first."""
    def batch_decode(self, sequences, skip_special_tokens=True):
        return [" ".join(f"w{i}" for i in s.tolist() if i > 3).capitalize() for s in sequences]

    def get_vocab(self):
        return {f"w{i}": i for i in range(64)}


@pytest.fixture(scope="module")
def checkpoint():
    module = em.their_module(ENCLAP_DIR)
    config = module.EnClapBartConfig(
        vocab_size=64, d_model=32, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2,
        decoder_attention_heads=2, encoder_ffn_dim=64, decoder_ffn_dim=64, max_position_embeddings=64,
        d_clap=CLAP, num_rvq=CODEBOOKS, encodec_vocab_size=16, encodec_pad_token_id=16, pad_token_id=1,
        bos_token_id=0, eos_token_id=2, decoder_start_token_id=2, init_std=0.5)
    torch.manual_seed(0)
    folder = Path(tempfile.mkdtemp()) / "base"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        module.EnClapBartForConditionalGeneration(config).save_pretrained(folder, safe_serialization=False)
    return folder


@pytest.fixture(scope="module")
def enclap(checkpoint):
    return em.EnClap(checkpoint, ENCLAP_DIR, tokenizer=Tok())


def clip(seed, frames=None):
    rng = np.random.default_rng(seed)
    n = frames or int(rng.integers(5, 80))
    return rng.integers(0, 16, (n, CODEBOOKS)).astype(np.int64), rng.standard_normal(CLAP).astype(np.float32)


def their_infer(model, codes, clap):
    """Their inference.py `_infer`, line by line (it cannot be imported here: it imports EnCodec and CLAP)."""
    encodec_frames = torch.from_numpy(codes).unsqueeze(0).long()
    max_seq_len = model.config.max_position_embeddings - 3
    input_ids = torch.cat([torch.ones((encodec_frames.shape[0], 2, encodec_frames.shape[-1]), dtype=torch.long) * 0,
                           encodec_frames[:, :max_seq_len],
                           torch.ones((encodec_frames.shape[0], 1, encodec_frames.shape[-1]), dtype=torch.long) * 2],
                          dim=1)
    encodec_mask = torch.LongTensor([[0, 0] + [1] * (input_ids.shape[1] - 3) + [0]])
    generation_config = em.their_generation(ENCLAP_DIR)
    return model.generate(input_ids=input_ids, encodec_mask=encodec_mask,
                          clap_embedding=torch.from_numpy(clap).unsqueeze(0), **generation_config)


# ---------- the model ----------

@needs_enclap
def test_their_generation_settings():
    assert em.their_generation(ENCLAP_DIR) == em.GENERATION


def test_other_generation_settings_are_refused(tmp_path):
    (tmp_path / "inference.py").write_text("class EnClap:\n    def __init__(self):\n"
                                           "        self.generation_config = {'num_beams': 3, 'max_length': 50}\n")
    assert em.their_generation(tmp_path) == {"num_beams": 3, "max_length": 50}
    (tmp_path / "modeling").mkdir()
    (tmp_path / "modeling" / "enclap_bart.py").write_text("")
    with pytest.raises(SystemExit, match="decodes with"):
        em.EnClap(tmp_path, tmp_path)


def test_shim_is_their_formula():
    from transformers.models.bart import modeling_bart
    saved = getattr(modeling_bart, "_expand_mask", None)
    if saved is not None:
        delattr(modeling_bart, "_expand_mask")
    try:
        assert em.apply_shim() is True and em.apply_shim() is False
        mask = torch.tensor([[1, 1, 0, 1], [0, 1, 1, 1]])
        got = modeling_bart._expand_mask(mask, torch.float32, tgt_len=3)
        # transformers 4.29's _expand_mask
        expanded = mask[:, None, None, :].expand(2, 1, 3, 4).to(torch.float32)
        inverted = 1.0 - expanded
        want = inverted.masked_fill(inverted.to(torch.bool), torch.finfo(torch.float32).min)
        assert torch.equal(got, want)
        assert torch.equal(modeling_bart._expand_mask(mask, torch.float32),
                           modeling_bart._expand_mask(mask, torch.float32, tgt_len=4))
    finally:
        if saved is not None:
            modeling_bart._expand_mask = saved


@needs_enclap
def test_their_folder_leaves_the_import_path(enclap):
    assert str(Path(ENCLAP_DIR).resolve()) not in [str(Path(p).resolve()) for p in sys.path if p]
    import data.access_id
    assert Path(data.access_id.__file__).resolve().parent.parent == Path(ed.__file__).resolve().parent.parent


def test_inputs_are_theirs():
    codes, clap = clip(0, frames=70)
    got = em.inputs(codes, clap, max_positions=64)
    assert got["input_ids"].shape == (1, 64, CODEBOOKS)                 # 61 frames kept, bos, bos, eos
    assert (got["input_ids"][0, :2] == 0).all() and (got["input_ids"][0, -1] == 2).all()
    assert torch.equal(got["input_ids"][0, 2:-1], torch.from_numpy(codes[:61]))
    assert got["encodec_mask"].tolist() == [[0, 0] + [1] * 61 + [0]]
    assert torch.equal(got["clap_embedding"], torch.from_numpy(clap).unsqueeze(0))
    short = em.inputs(codes[:7], clap, max_positions=64)
    assert short["input_ids"].shape == (1, 10, CODEBOOKS) and short["encodec_mask"].sum() == 7
    with pytest.raises(ValueError):
        em.inputs(codes[:0], clap, 64)


@needs_enclap
def test_generate_is_their_infer(enclap):
    stops = set()
    for seed, frames in ((1, None), (2, 70), (3, 5), (4, None), (5, None), (6, None), (7, None)):
        codes, clap = clip(seed, frames)
        caption, stop, generated = enclap.generate(codes, clap)
        theirs = their_infer(enclap.model, codes, clap)
        assert [2, 0] + generated == theirs[0].tolist()
        assert caption == Tok().batch_decode(theirs)[0]
        stops.add(stop)
    assert stops == {"eos", "max_length"}


@needs_enclap
def test_generate_reads_its_inputs(enclap):
    codes, clap = clip(1)
    other_codes, other_clap = clip(2)
    plain = enclap.generate(codes, clap)
    assert enclap.generate(other_codes, clap) != plain and enclap.generate(codes, other_clap) != plain


@needs_enclap
def test_switched_off_fusion_is_plain_decoding(enclap):
    from style_prior.fusion import PriorSwapLogitsProcessor
    for seed in range(4):
        codes, clap = clip(seed)
        assert enclap.generate(codes, clap, PriorSwapLogitsProcessor(em.EOS, a=0, b=0)) == enclap.generate(codes, clap)


@needs_enclap
def test_generate_checks_the_prefix_and_the_beams(enclap, monkeypatch):
    codes, clap = clip(1)
    monkeypatch.setattr(enclap.model, "generate", lambda **kw: torch.tensor([[2, 5, 6, 2]]))
    with pytest.raises(RuntimeError, match=r"start with \[2, 0\]"):
        enclap.generate(codes, clap)

    class Out:
        sequences = torch.tensor([[2, 0, 5, 2]])
        sequences_scores = torch.tensor([-1e30])
    monkeypatch.setattr(enclap.model, "generate", lambda **kw: Out())
    from style_prior.fusion import PlausibleOnlyLogitsProcessor
    with pytest.raises(RuntimeError, match="filler"):
        enclap.generate(codes, clap, PlausibleOnlyLogitsProcessor(0.1, em.EOS))


# ---------- decoding the other dataset ----------

def write_clip(features, dataset, split, clip_id, seed):
    codes, clap = clip(seed)
    for kind, array in (("encodec", codes), ("clap", clap)):
        path = features / dataset / kind / split / f"{clip_id}.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, array)


@pytest.fixture
def setup(tmp_path, checkpoint, enclap, monkeypatch):
    """Features, a passed gate with their captions, a Clotho set to decode: what the decode job finds on PACE."""
    monkeypatch.setattr(ed, "EnClap", lambda *a, **k: em.EnClap(*a, tokenizer=Tok(), **k))
    weights_sha = ef.sha256(checkpoint / em.WEIGHTS)
    monkeypatch.setitem(ef.SHA256, "audiocaps", weights_sha)
    features = tmp_path / "features"
    (features / "features.txt").parent.mkdir(parents=True)
    (features / "features.txt").write_text("clap_sha256=abc\nseed=0\n")
    home = tmp_path / "audiocaps" / "repro"
    home.mkdir(parents=True)
    home_ids = [f"yt{i}_30" for i in range(100)]
    for i, clip_id in enumerate(home_ids):
        write_clip(features, "audiocaps", "test", clip_id, 100 + i)
    pd.DataFrame({"file_path": [f"test/{c}.npy" for c in home_ids], **{f"caption_{j}": "x" for j in range(1, 6)}}
                 ).to_csv(home / "test_ours.csv", index=False)
    theirs = [enclap.generate(*ed.features_of(features, "audiocaps", "test", c))[0] for c in home_ids]
    pd.DataFrame({"file_path": [f"test/{c}.npy" for c in home_ids], "prediction": theirs}
                 ).to_csv(home / "captions.csv", index=False)
    (home / "gate.json").write_text(json.dumps({
        "checkpoint": "enclap-base-audiocaps", "passed": True, "ours": 0.7666, "published": 0.78,
        "weights_sha256": weights_sha, "features_made_with": {"clap_sha256": "abc", "seed": "0"}}))
    names = ["Santa Motor.wav", "rain, light.wav", "door.wav"]
    for i, name in enumerate(names):
        write_clip(features, "clotho", "test", Path(name).stem, 200 + i)
        write_clip(features, "clotho", "val", Path(name).stem, 300 + i)     # the same names in another split
    clotho_csv = tmp_path / "clotho_test.csv"
    pd.DataFrame([{"file_name": n, "caption": f"ref {k} of {n}."} for n in names for k in range(5)]
                 ).to_csv(clotho_csv, index=False)
    train_csv = tmp_path / "train.csv"
    pd.DataFrame({"file_path": ["train/Ya.npy"], "caption": ["A dog barks"]}).to_csv(train_csv, index=False)
    out = tmp_path / "audiocaps" / "style_prior_clotho"
    args = ["--checkpoint", "audiocaps", "--checkpoint_dir", str(checkpoint), "--enclap_dir", ENCLAP_DIR,
            "--features", str(features), "--home_check", str(home), "--dataset", "clotho",
            "--sets", f"evaluation:{clotho_csv}:test", f"validation:{clotho_csv}:val", "--train_csv", str(train_csv), "--output_dir", str(out),
            "--no_score", "--device", "cpu"]
    return {"args": args, "out": out, "home": home, "features": features, "names": names, "home_ids": home_ids}


@needs_enclap
def test_decode_the_other_dataset(setup, enclap):
    ed.main(setup["args"])
    out = setup["out"]
    assert json.loads((out / "home_check.json").read_text())["differ"] == 0
    assert json.loads((out / "home_check_diff.json").read_text()) == {}
    for name, split in (("evaluation", "test"), ("validation", "val")):
        preds = json.loads((out / "base" / f"preds_{name}.json").read_text())
        assert list(preds) == ["Santa Motor", "rain, light", "door"]
        for i, (clip_id, p) in enumerate(preds.items()):
            assert p["references"] == [f"ref {k} of {setup['names'][i]}." for k in range(5)]
            assert p["prediction"] == p["raw_prediction"] == enclap.generate(
                *ed.features_of(setup["features"], "clotho", split, clip_id))[0]
            assert p["prediction"][:1].isupper()                                   # as their tokenizer wrote it
            assert p["stop_reason"] in ("eos", "max_length") and p["cut_by_postprocessing"] is False
    test_preds = json.loads((out / "base" / "preds_evaluation.json").read_text())
    val_preds = json.loads((out / "base" / "preds_validation.json").read_text())
    assert [p["prediction"] for p in test_preds.values()] != [p["prediction"] for p in val_preds.values()]
    record = (out / "inputs.txt").read_text().splitlines()
    assert "MODEL=enclap-base-audiocaps" in record and "DATASET=clotho" in record
    assert any(line.startswith("SET_evaluation=") for line in record)
    assert "FEATURES_MADE_WITH=clap_sha256=abc seed=0" in record
    assert not [d for d in out.iterdir() if d.is_dir() and d.name != "base"]     # summarize reads every folder as an LM


@needs_enclap
def test_decode_again_decodes_nothing(setup, monkeypatch):
    ed.main(setup["args"])
    monkeypatch.setattr(em.EnClap, "generate", lambda *a, **k: (_ for _ in ()).throw(AssertionError("decoded")))
    ed.main(setup["args"])


@needs_enclap
def test_home_check_allows_one_percent(setup):
    captions = setup["home"] / "captions.csv"
    df = pd.read_csv(captions, keep_default_na=False)
    df.loc[3, "prediction"] = "not their caption"
    df.to_csv(captions, index=False)
    ed.main(setup["args"])
    assert json.loads((setup["out"] / "home_check.json").read_text())["differ"] == 1
    assert list(json.loads((setup["out"] / "home_check_diff.json").read_text())) == [setup["home_ids"][3]]


@needs_enclap
def test_home_check_stops_above_one_percent(setup):
    captions = setup["home"] / "captions.csv"
    df = pd.read_csv(captions, keep_default_na=False)
    df.loc[[3, 50], "prediction"] = "not their caption"
    df.to_csv(captions, index=False)
    with pytest.raises(SystemExit, match="2 of 100"):
        ed.main(setup["args"])
    assert not (setup["out"] / "home_check.json").exists() and not (setup["out"] / "base").exists()
    assert len(json.loads((setup["out"] / "home_check_diff.json").read_text())) == 2


@needs_enclap
@pytest.mark.parametrize("change, message", [
    (lambda g: g.update(passed=False), "the gate failed"),
    (lambda g: g.update(checkpoint="enclap-base-clotho"), "not of enclap-base-audiocaps"),
    (lambda g: g.update(weights_sha256="0" * 64), "not the ones the gate passed"),
    (lambda g: g.update(features_made_with={"clap_sha256": "abc", "seed": "1"}), "other features"),
])
def test_decode_needs_the_gate(setup, change, message):
    path = setup["home"] / "gate.json"
    gate = json.loads(path.read_text())
    change(gate)
    path.write_text(json.dumps(gate))
    with pytest.raises(SystemExit, match=message):
        ed.main(setup["args"])
    assert not setup["out"].exists()


@needs_enclap
def test_decode_needs_the_gate_file_and_the_downloaded_weights(setup, monkeypatch):
    monkeypatch.setitem(ef.SHA256, "audiocaps", "1" * 64)
    with pytest.raises(SystemExit, match="not the ones the gate passed"):
        ed.main(setup["args"])
    (setup["home"] / "gate.json").unlink()
    with pytest.raises(SystemExit, match="no .*gate.json"):
        ed.main(setup["args"])


@needs_enclap
def test_decode_refuses_before_any_work(setup):
    args = setup["args"]
    with pytest.raises(SystemExit, match="other dataset"):
        ed.main([*args[:args.index("--dataset") + 1], "audiocaps", *args[args.index("--dataset") + 2:]])
    (setup["features"] / "clotho" / "clap" / "val" / "door.npy").unlink()
    with pytest.raises(SystemExit, match="1 clips have no clotho val features"):
        ed.main(args)
    assert not setup["out"].exists()


@needs_enclap
def test_home_check_needs_their_captions_in_order(setup):
    captions = setup["home"] / "captions.csv"
    df = pd.read_csv(captions, keep_default_na=False)
    df.iloc[::-1].to_csv(captions, index=False)
    with pytest.raises(SystemExit, match="one caption per clip"):
        ed.main(setup["args"])


@needs_enclap
def test_results_of_other_inputs_are_not_mixed(setup):
    ed.main(setup["args"])
    (setup["features"] / "features.txt").write_text("clap_sha256=abc\nseed=1\n")
    gate = json.loads((setup["home"] / "gate.json").read_text())
    gate["features_made_with"] = {"clap_sha256": "abc", "seed": "1"}
    (setup["home"] / "gate.json").write_text(json.dumps(gate))
    with pytest.raises(SystemExit, match="other inputs"):
        ed.main(setup["args"])


# ---------- the fusion ----------

def style_lm(folder: Path, seed: int, info_change=None) -> Path:
    """A tiny BART decoder as a causal LM, in EnCLAP's layout, with the 64-token vocabulary of the tiny EnCLAP."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import BartConfig, BartForCausalLM, PreTrainedTokenizerFast
    from style_prior import enclap_lm
    torch.manual_seed(seed)
    BartForCausalLM(BartConfig(vocab_size=64, d_model=16, decoder_layers=1, decoder_attention_heads=2,
                               decoder_ffn_dim=32, max_position_embeddings=64, is_decoder=True,
                               is_encoder_decoder=False, init_std=1.0)).save_pretrained(folder)
    bpe = Tokenizer(models.BPE(unk_token="<unk>"))
    bpe.pre_tokenizer = pre_tokenizers.Whitespace()
    bpe.train_from_iterator(["a dog barks"] * 5, trainers.BpeTrainer(special_tokens=["<s>", "<pad>", "</s>", "<unk>"]))
    PreTrainedTokenizerFast(tokenizer_object=bpe, pad_token="<pad>").save_pretrained(folder)
    info = {"set": folder.name, "n_captions": 10, "base_model": "tiny", "epochs": 1, "best_epoch": 1, "seed": seed,
            "heldout_loss": 1.0, **enclap_lm.layout(Tok()), **(info_change or {})}
    (folder / "style_lm.json").write_text(json.dumps(info))
    return folder


@pytest.fixture
def grid(setup, tmp_path):
    lms = tmp_path / "lms"
    target, prior = style_lm(lms / "clotho", 1), style_lm(lms / "audiocaps", 2)
    args = [*setup["args"], "--target_lm", str(target), "--prior", "none", "lm", "--prior_lm", str(prior),
            "--a", "0.6", "--b", "0.9", "--push", "0", "-1", "--eos_bias", "1", "-1"]
    return {**setup, "lms": lms, "grid_args": args}


@needs_enclap
def test_the_grid_writes_what_decode_writes(grid):
    ed.main(grid["grid_args"])
    out = grid["out"]
    names = {str(p.relative_to(out)) for p in out.rglob("preds_*.json")}
    for name in ("evaluation", "validation"):
        assert {f"base/preds_{name}.json", f"length/preds_{name}_eos1.json", f"length/preds_{name}_eos-1.json",
                f"mask/preds_{name}_alpha0.1.json", f"clotho/none/preds_{name}_a0_b0.9.json",
                f"clotho/none/preds_{name}_a0_b0.9_eos-1.json", f"clotho/lm/preds_{name}_a0.6_b0.9.json",
                f"clotho/lm/preds_{name}_a0.6_b0.9_eos-1.json"} <= names
    assert len(names) == 16
    record = json.loads((out / "clotho" / "lm" / "lms.json").read_text())
    assert record["prior"] == "lm" and record["prior_lm"]["path"].endswith("audiocaps")
    assert "prior_lm" not in json.loads((out / "clotho" / "none" / "lms.json").read_text())
    base = json.loads((out / "base" / "preds_evaluation.json").read_text())
    fused = json.loads((out / "clotho" / "lm" / "preds_evaluation_a0.6_b0.9.json").read_text())
    assert [p["prediction"] for p in fused.values()] != [p["prediction"] for p in base.values()]
    longer = json.loads((out / "length" / "preds_evaluation_eos-1.json").read_text())
    words = lambda preds: sum(len(p["prediction"].split()) for p in preds.values())
    assert words(longer) >= words(base)
    for prior, stem in (("none", "a0_b0.9"), ("lm", "a0.6_b0.9")):
        plain = json.loads((out / "clotho" / prior / f"preds_evaluation_{stem}.json").read_text())
        pushed = json.loads((out / "clotho" / prior / f"preds_evaluation_{stem}_eos-1.json").read_text())
        assert words(pushed) >= words(plain) and pushed != plain        # the push is in the fusion


@needs_enclap
def test_the_style_lm_sees_what_enclap_wrote(grid, monkeypatch):
    from style_prior import fusion
    contexts = []
    real_call = fusion.LMScorer.__call__

    def spy(self, input_ids):
        contexts.append((torch.cat([torch.tensor(self.prefix_ids).expand(input_ids.shape[0], -1),
                                    input_ids[:, self.suffix_start:]], dim=1), input_ids.clone()))
        return real_call(self, input_ids)
    monkeypatch.setattr(fusion.LMScorer, "__call__", spy)
    args = grid["grid_args"]
    ed.main([*args[:args.index("--prior")], "--prior", "none", "--b", "0.9", "--push", "0",
             "--sets", args[args.index("--sets") + 1], *[a for a in args[args.index("--output_dir"):args.index("--target_lm")]]])
    assert contexts
    for context, generated in contexts:
        assert context[:, :2].tolist() == [[2, 0]] * len(context)
        if generated.shape[1] >= 2:
            assert torch.equal(context, generated)          # EnCLAP's own [2, 0] and what follows: the same tokens


@needs_enclap
def test_lms_of_another_layout_are_refused(grid):
    style_lm(grid["lms"] / "gpt2_style", 3, {"layout": None, "prefix_ids": None, "base_prompt": "This audio"})
    args = grid["grid_args"]
    bad = [*args[:args.index("--target_lm") + 1], str(grid["lms"] / "gpt2_style"), *args[args.index("--target_lm") + 2:]]
    with pytest.raises(SystemExit, match="cannot be fused with EnCLAP"):
        ed.main(bad)
    style_lm(grid["lms"] / "other_vocab", 4, {"vocab_fingerprint": "0" * 16})
    bad = [*args[:args.index("--prior_lm") + 1], str(grid["lms"] / "other_vocab"), *args[args.index("--prior_lm") + 2:]]
    with pytest.raises(SystemExit, match="vocab_fingerprint"):
        ed.main(bad)
    assert not (grid["out"] / "home_check.json").exists()        # refused before anything was decoded


@needs_enclap
def test_grid_arguments_are_checked(grid):
    args = grid["grid_args"]
    no_prior_lm = [*args[:args.index("--prior_lm")], *args[args.index("--prior_lm") + 2:]]
    with pytest.raises(SystemExit, match="--prior lm needs --prior_lm"):
        ed.main(no_prior_lm)
    style_lm(grid["lms"] / "mask", 5)
    reserved = [*args[:args.index("--target_lm") + 1], str(grid["lms"] / "mask"), *args[args.index("--target_lm") + 2:]]
    with pytest.raises(SystemExit, match="distinct names"):
        ed.main(reserved)
    with pytest.raises(SystemExit):
        ed.main([*args, "--prior", "zero"])


@needs_enclap
def test_other_lms_are_not_mixed_in(grid):
    ed.main(grid["grid_args"])
    info_path = grid["lms"] / "clotho" / "style_lm.json"
    info = json.loads(info_path.read_text())
    info_path.write_text(json.dumps({**info, "heldout_loss": 0.5}))       # retrained
    with pytest.raises(SystemExit, match="other language models"):
        ed.main(grid["grid_args"])


@needs_enclap
def test_target_and_prior_are_not_swapped(grid):
    args = grid["grid_args"]
    target, prior = args.index("--target_lm") + 1, args.index("--prior_lm") + 1
    swapped = list(args)
    swapped[target], swapped[prior] = args[prior], args[target]
    with pytest.raises(SystemExit, match="learned the 'audiocaps' captions"):
        ed.main(swapped)
    assert not (grid["out"] / "home_check.json").exists()



@needs_enclap
def test_a_large_checkpoint_needs_its_own_gate(setup):
    args = setup["args"]
    checksums = setup["home"].parent / "checksums.txt"
    weights = Path(args[args.index("--checkpoint_dir") + 1]) / em.WEIGHTS
    checksums.write_text(f"{ef.sha256(weights)}  checkpoints/audiocaps/large/pytorch_model.bin\n")
    large = [*args, "--size", "large", "--checksums", str(checksums)]
    with pytest.raises(SystemExit, match="not of enclap-large-audiocaps"):      # the base gate does not count
        ed.main(large)
    gate = json.loads((setup["home"] / "gate.json").read_text())
    (setup["home"] / "gate.json").write_text(json.dumps({**gate, "checkpoint": "enclap-large-audiocaps"}))
    ed.main(large)
    assert "MODEL=enclap-large-audiocaps" in (setup["out"] / "inputs.txt").read_text().splitlines()
    assert json.loads((setup["out"] / "home_check.json").read_text())["checkpoint"] == "enclap-large-audiocaps"
    checksums.write_text(f"{'0' * 64}  checkpoints/audiocaps/large/pytorch_model.bin\n")
    with pytest.raises(SystemExit, match="not the ones the gate passed"):
        ed.main(large)
