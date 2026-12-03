"""style_prior.decode on a tiny finished run: the base check, the grid, what
is skipped on a second pass, and the guards against mixed results."""
import json
import shutil
from pathlib import Path

import pytest

from style_prior import decode


def copy_run(world, tmp_path, name="run"):
    run = tmp_path / name
    shutil.copytree(world["run"], run)
    return run


def run_decode(run, world, *extra):
    decode.main(["--run", str(run), "--sets", *world["sets"], "--no_score", "--device", "cpu", *extra])


def files(folder):
    return sorted(p.name for p in Path(folder).iterdir())


def predictions(path):
    return {k: v["prediction"] for k, v in json.loads(Path(path).read_text()).items()}


# ---------- the base check ----------

def test_plain_decoding_reproduces_what_evaluate_py_wrote(world, tmp_path, clean_env, capsys):
    """decode.py has its own copy of evaluate.py's loop; with no fusion the
    two must give the same file."""
    run = copy_run(world, tmp_path)
    run_decode(run, world)
    for name in ("val", "test"):
        assert json.loads((run / "style_prior" / "base" / f"preds_{name}.json").read_text()) == \
               json.loads((run / f"preds_{name}.json").read_text())
    out = capsys.readouterr().out
    assert "val: plain decoding reproduces the run's own captions for 3 of 3 clips" in out
    assert "no target LM given" in out
    record = (run / "style_prior" / "inputs.txt").read_text()
    assert f"FEAT_DIR={world['feats']}" in record and "DECODING=beams 3, length penalty 0, up to 60 new tokens" in record


def test_other_features_stop_it_and_leave_nothing_behind(world, tmp_path, clean_env):
    from style_prior.tests.conftest import write_features
    other = tmp_path / "features_other"
    write_features(other, seed=99)
    run = copy_run(world, tmp_path)
    with pytest.raises(SystemExit, match="STOPPED"):
        run_decode(run, world, "--feat_dir", str(other), "--target_lm")
    assert not (run / "style_prior" / "inputs.txt").exists()
    assert not list((run / "style_prior").rglob("*.json"))
    run_decode(run, world)                                  # and the run's own inputs work afterwards
    assert (run / "style_prior" / "base" / "preds_test.json").is_file()


def test_features_left_in_the_environment_are_not_used(world, tmp_path, monkeypatch):
    from style_prior.tests.conftest import write_features
    other = tmp_path / "features_other"
    write_features(other, seed=99)
    for name in ("FEAT_DIR", "CACHE_DIR", "LABELS_DIR"):
        monkeypatch.setenv(name, str(other))
    run = copy_run(world, tmp_path)
    run_decode(run, world)                                  # passes the base check: the run's own features
    assert f"FEAT_DIR={world['feats']}" in (run / "style_prior" / "inputs.txt").read_text()


def test_a_run_without_its_own_captions_is_decoded_but_not_verified(world, tmp_path, clean_env, capsys):
    run = copy_run(world, tmp_path)
    (run / "preds_val.json").unlink()
    run_decode(run, world)
    assert "so the inputs cannot be verified for val" in capsys.readouterr().out


def test_differing_counts_missing_and_extra_clips():
    own = {"a": {"prediction": "x"}, "b": {"prediction": "y"}}
    assert decode.differing(own, own) == 0
    assert decode.differing(own, {"a": {"prediction": "x"}}) == 1
    assert decode.differing(own, {**own, "c": {"prediction": "z"}}) == 1
    assert decode.differing(own, {"a": {"prediction": "x"}, "b": {"prediction": "other"}}) == 1


# ---------- the grid ----------

@pytest.fixture(scope="module")
def decoded(world, style_lms, tmp_path_factory):
    """One run decoded over a small grid."""
    run = tmp_path_factory.mktemp("decoded") / "run"
    shutil.copytree(world["run"], run)
    run_decode(run, world, "--target_lm", style_lms["short"], style_lms["long"],
               "--prior", "none", "zero", "lm", "--prior_lm", style_lms["all"],
               "--a", "0.3", "--b", "0.5", "2", "--eos_bias", "-3", "3", "0")
    return run


def test_grid_writes_one_file_per_setting_and_set(decoded):
    out = decoded / "style_prior"
    assert files(out) == ["base", "inputs.txt", "length", "long", "mask", "short"]
    assert files(out / "mask") == ["preds_test_alpha0.1.json", "preds_val_alpha0.1.json"]
    assert files(out / "base") == ["preds_test.json", "preds_val.json"]
    assert files(out / "length") == ["preds_test_eos-3.json", "preds_test_eos3.json",
                                     "preds_val_eos-3.json", "preds_val_eos3.json"]        # no eos 0: that is plain decoding
    for lm in ("short", "long"):
        assert files(out / lm) == ["lm", "none", "zero"]
        assert files(out / lm / "none") == ["lms.json", "preds_test_a0_b0.5.json", "preds_test_a0_b2.json",
                                            "preds_val_a0_b0.5.json", "preds_val_a0_b2.json"]
        for prior in ("zero", "lm"):
            assert files(out / lm / prior) == ["lms.json", "preds_test_a0.3_b0.5.json", "preds_test_a0.3_b2.json",
                                               "preds_val_a0.3_b0.5.json", "preds_val_a0.3_b2.json"]
    record = json.loads((out / "short" / "lm" / "lms.json").read_text())
    assert record["target_lm"]["set"] == "short" and record["prior_lm"]["set"] == "all" and record["alpha"] == 0.1
    assert "prior_lm" not in json.loads((out / "short" / "zero" / "lms.json").read_text())


def test_every_file_covers_every_clip_in_the_format_of_evaluate_py(decoded, world):
    own = json.loads((world["run"] / "preds_val.json").read_text())
    for path in (decoded / "style_prior").rglob("preds_val*.json"):
        preds = json.loads(path.read_text())
        assert set(preds) == set(own)
        for key, item in preds.items():
            assert set(item) == set(own[key]) and item["references"] == own[key]["references"]


def test_the_length_control_moves_caption_length_both_ways(decoded):
    def words(path):
        return sum(len(p.split()) for p in predictions(path).values())
    out = decoded / "style_prior"
    for name in ("val", "test"):
        assert words(out / "length" / f"preds_{name}_eos3.json") <= words(out / "base" / f"preds_{name}.json") \
               <= words(out / "length" / f"preds_{name}_eos-3.json")
    assert words(out / "length" / "preds_val_eos3.json") + words(out / "length" / "preds_test_eos3.json") \
        < words(out / "length" / "preds_val_eos-3.json") + words(out / "length" / "preds_test_eos-3.json")


def test_the_fusion_changes_captions_and_the_settings_differ(decoded):
    out = decoded / "style_prior"
    base = {**predictions(out / "base" / "preds_val.json"), **predictions(out / "base" / "preds_test.json")}
    def both(folder, stem):
        return {**predictions(folder / f"preds_val_{stem}.json"), **predictions(folder / f"preds_test_{stem}.json")}
    strong = {(lm, prior): both(out / lm / prior, "a0_b2" if prior == "none" else "a0.3_b2")
              for lm in ("short", "long") for prior in ("none", "zero", "lm")}
    assert all(p != base for p in strong.values())
    assert strong["short", "none"] != strong["long", "none"]            # the target LM matters
    assert strong["short", "none"] != strong["short", "zero"]           # so does the prior
    assert strong["short", "zero"] != strong["short", "lm"]


def test_each_setting_is_given_the_right_models_and_weights(world, style_lms, tokenizer, tmp_path, clean_env,
                                                            monkeypatch):
    """What decode.py hands to the fusion for every prior: which language
    model steers, what is subtracted, the weights, and where each model's
    context starts."""
    from style_prior import fusion
    from style_prior.lm_format import lm_prefix_ids, run_start_id
    from style_prior.tests.conftest import ENC_LEN, HIDDEN
    loaded, made = {}, []
    real_load = decode.load_style_lm

    def load(lm_dir, device):
        result = real_load(lm_dir, device)
        loaded[Path(lm_dir).name] = result[0]
        return result

    class Recording(fusion.PriorSwapLogitsProcessor):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            made.append(self)

    captioners = []
    real_captioner = decode.Captioner

    def captioner(*args):
        captioners.append(real_captioner(*args))
        return captioners[-1]

    monkeypatch.setattr(decode, "load_style_lm", load)
    monkeypatch.setattr(decode, "PriorSwapLogitsProcessor", Recording)
    monkeypatch.setattr(decode, "Captioner", captioner)
    run = copy_run(world, tmp_path)
    run_decode(run, world, "--sets", world["sets"][0], "--target_lm", style_lms["short"],
               "--prior", "none", "zero", "lm", "--prior_lm", style_lms["all"],
               "--a", "0.4", "--b", "0.7", "--alpha", "0.2")

    prefix = lm_prefix_ids(tokenizer, run_start_id(str(run), tokenizer))
    by_prior = {"none": made[0:3], "zero": made[3:6], "lm": made[6:9]}      # 3 val clips per setting
    assert len(made) == 9
    for prior, processors in by_prior.items():
        assert len({id(p) for p in processors}) == 3                        # a new processor for every clip
        for p in processors:
            assert (p.b, p.alpha, p.eos_id) == (0.7, 0.2, tokenizer.eos_token_id)
            assert p.a == (0.0 if prior == "none" else 0.4)
            assert isinstance(p.target, fusion.LMScorer) and p.target.lm is loaded["short"]
            # No retrieval: the LM's context is exactly the captioner's decoder input.
            assert p.target.prefix_ids == prefix and p.target.suffix_start == len(prefix)
    assert all(p.prior is None for p in by_prior["none"])
    for p in by_prior["zero"]:
        assert isinstance(p.prior, fusion.ZeroAudioScorer)
        assert p.prior.captioner is captioners[0].model and p.prior.feature_shape == (ENC_LEN, HIDDEN)
    for p in by_prior["lm"]:
        assert isinstance(p.prior, fusion.LMScorer) and p.prior.lm is loaded["all"]
        assert p.prior.prefix_ids == prefix and p.prior.suffix_start == len(prefix)
    assert loaded["all"] is not loaded["short"]


def test_a_second_pass_decodes_nothing_and_adds_only_what_is_new(decoded, world, style_lms, capsys):
    before = {p: p.stat().st_mtime_ns for p in (decoded / "style_prior").rglob("*.json")}
    run_decode(decoded, world, "--target_lm", style_lms["short"], "--prior", "none", "--b", "0.5", "1")
    out = capsys.readouterr().out
    assert "=== skip base / val (done)" in out and "=== skip short / prior none / a=0 b=0.5 / test (done)" in out
    assert out.count("clips in") == 2                                   # b=1 on val and test, nothing else
    assert all(p.stat().st_mtime_ns == t for p, t in before.items())
    assert (decoded / "style_prior" / "short" / "none" / "preds_val_a0_b1.json").is_file()


def test_results_are_not_mixed_with_other_inputs_or_other_lms(decoded, world, style_lms, tmp_path, clean_env):
    with pytest.raises(SystemExit, match="other inputs"):
        run_decode(decoded, world, "--train_csv", str(world["data"] / "val.csv"))
    with pytest.raises(SystemExit, match="other language models or settings"):
        run_decode(decoded, world, "--target_lm", style_lms["short"], "--b", "0.5", "--alpha", "0.2")
    retrained = tmp_path / "short"
    shutil.copytree(style_lms["short"], retrained)
    info = json.loads((retrained / "style_lm.json").read_text())
    (retrained / "style_lm.json").write_text(json.dumps({**info, "heldout_loss": info["heldout_loss"] + 1}))
    with pytest.raises(SystemExit, match="other language models or settings"):
        run_decode(decoded, world, "--target_lm", str(retrained), "--b", "0.5")


def test_results_with_no_record_of_their_inputs_are_not_added_to(world, tmp_path, clean_env):
    run = copy_run(world, tmp_path)
    (run / "style_prior" / "base").mkdir(parents=True)
    (run / "style_prior" / "base" / "preds_val.json").write_text("{}")
    with pytest.raises(SystemExit, match="no inputs.txt"):
        run_decode(run, world)


# ---------- what is refused ----------

def test_an_lm_trained_in_another_layout_is_refused(world, style_lms, tmp_path, clean_env):
    wrong = tmp_path / "wrong"
    shutil.copytree(style_lms["short"], wrong)
    info = json.loads((wrong / "style_lm.json").read_text())
    (wrong / "style_lm.json").write_text(json.dumps({**info, "eos_token_id": info["start_token_id"]}))
    run = copy_run(world, tmp_path)
    with pytest.raises(SystemExit, match="end-of-caption token"):
        run_decode(run, world, "--target_lm", str(wrong))
    assert not (run / "style_prior").exists()                 # found before anything is decoded


def test_a_prefix_model_is_refused_before_it_is_loaded(world, tmp_path, clean_env):
    from model.prefix_lm import AudioPrefixConfig
    run = copy_run(world, tmp_path)
    config = json.loads((run / "config.json").read_text())
    (run / "config.json").write_text(json.dumps({**config, "model_type": AudioPrefixConfig.model_type}))
    with pytest.raises(SystemExit, match="prefix model"):
        run_decode(run, world)
    assert not (run / "style_prior").exists()


def test_the_mask_control_is_decoded_only_with_a_fusion(world, style_lms, tmp_path, clean_env):
    run = copy_run(world, tmp_path)
    run_decode(run, world, "--eos_bias", "1")
    assert files(run / "style_prior") == ["base", "inputs.txt", "length"]
    run_decode(run, world, "--target_lm", style_lms["short"], "--b", "0.5", "--alpha", "0.25")
    assert files(run / "style_prior" / "mask") == ["preds_test_alpha0.25.json", "preds_val_alpha0.25.json"]


@pytest.mark.parametrize("extra, message", [
    (["--prior", "lm", "--target_lm", "x"], "--prior lm needs --prior_lm"),
    (["--target_lm", "a/short", "b/short"], "distinct names"),
    (["--target_lm", "somewhere/base"], "distinct names"),
    (["--target_lm", "somewhere/mask"], "distinct names"),
    (["--target_lm", "x", "--prior"], "--prior needs at least one"),
    (["--target_lm", "x", "--alpha", "0"], "--alpha"),
    (["--target_lm", "x", "--b", "-1"], "0 or more"),
    (["--target_lm", "x", "--push"], "--push needs at least one value"),
    (["--sets", "val:only_two_parts"], "name:csv:split"),
])
def test_bad_arguments(world, tmp_path, clean_env, extra, message):
    with pytest.raises(SystemExit, match=message):
        decode.main(["--run", str(world["run"]), "--no_score", "--device", "cpu", *extra])
    assert not (world["run"] / "style_prior").exists()


def test_missing_input_file_is_named(world, tmp_path, clean_env):
    run = copy_run(world, tmp_path)
    with pytest.raises(SystemExit, match="missing .*nowhere.csv"):
        decode.main(["--run", str(run), "--sets", "val:nowhere.csv:val", "--no_score", "--device", "cpu"])


# ---------- the length push inside the fusion ----------

@pytest.fixture(scope="module")
def pushed(world, style_lms, tmp_path_factory):
    run = tmp_path_factory.mktemp("pushed") / "run"
    shutil.copytree(world["run"], run)
    run_decode(run, world, "--target_lm", style_lms["long"], "--prior", "none", "lm", "--prior_lm", style_lms["all"],
               "--a", "0.3", "--b", "0.5", "--push", "-4", "0", "4")
    return run


def test_a_push_gets_its_own_files_and_no_push_keeps_the_old_names(pushed):
    out = pushed / "style_prior" / "long"
    for prior, a in (("none", "0"), ("lm", "0.3")):
        assert files(out / prior) == ["lms.json"] + [f"preds_{name}_a{a}_b0.5{push}.json"
                                                     for name in ("test", "val") for push in ("", "_eos-4", "_eos4")]


def test_a_push_moves_caption_length_with_the_language_models_in_place(pushed):
    def words(prior, stem):
        folder = pushed / "style_prior" / "long" / prior
        return sum(len(c.split()) for name in ("val", "test")
                   for c in predictions(folder / f"preds_{name}_{stem}.json").values())
    for prior, a in (("none", "0"), ("lm", "0.3")):
        shorter, none, longer = (words(prior, f"a{a}_b0.5{push}") for push in ("_eos4", "", "_eos-4"))
        assert shorter <= none <= longer and shorter < longer


def test_the_push_reaches_the_fusion_and_nothing_else(world, style_lms, tmp_path, clean_env, monkeypatch, capsys):
    from style_prior import fusion
    made = []

    class Recording(fusion.PriorSwapLogitsProcessor):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            made.append(self)

    monkeypatch.setattr(decode, "PriorSwapLogitsProcessor", Recording)
    run = copy_run(world, tmp_path)
    run_decode(run, world, "--sets", world["sets"][0], "--target_lm", style_lms["short"], "--prior", "none",
               "--b", "0.4", "0.7", "--push", "-2", "0", "-1", "--eos_bias", "-3")
    # Without a push first, over every pair of weights; then the weaker push, then the stronger.
    assert [(p.b, p.eos_bias) for p in made[::3]] == [(0.4, 0.0), (0.7, 0.0), (0.4, -1.0), (0.7, -1.0),
                                                      (0.4, -2.0), (0.7, -2.0)]
    out = capsys.readouterr().out
    assert "=== short / prior none / a=0 b=0.4 / val" in out and "=== short / prior none / a=0 b=0.7 push=-2 / val" in out
    # The length control and the limit alone are what they were: no language model, no push of this kind.
    assert files(run / "style_prior" / "length") == ["preds_val_eos-3.json"]
    assert files(run / "style_prior" / "mask") == ["preds_val_alpha0.1.json"]


def test_a_second_pass_adds_a_push_to_results_made_without_one(pushed, world, style_lms, capsys):
    before = {p: p.stat().st_mtime_ns for p in (pushed / "style_prior").rglob("*.json")}
    run_decode(pushed, world, "--target_lm", style_lms["long"], "--prior", "none", "--b", "0.5", "--push", "0", "-1")
    out = capsys.readouterr().out
    assert "=== skip long / prior none / a=0 b=0.5 / val (done)" in out
    assert out.count("clips in") == 2                                   # the new push on val and test
    assert all(p.stat().st_mtime_ns == t for p, t in before.items())


@pytest.mark.parametrize("a, b, push, stem", [(0.3, 0.6, 0.0, "a0.3_b0.6"), (0.0, 1.2, -1.0, "a0_b1.2_eos-1"),
                                              (0.6, 0.9, 0.5, "a0.6_b0.9_eos0.5")])
def test_fusion_stem(a, b, push, stem):
    from style_prior.summarize import FUSION_STEM
    import re
    assert decode.fusion_stem(a, b, push) == stem
    assert re.fullmatch(FUSION_STEM, stem)                              # the table finds what decode writes


@pytest.mark.parametrize("prior, a, b, pairs", [
    ("none", [0.3], [0.3, 0.6], [(0.0, 0.3), (0.0, 0.6)]),
    ("zero", [0.3], [0.3, 0.6], [(0.3, 0.3), (0.3, 0.6)]),
    ("lm", [0.0, 0.3], [0.0, 0.6], [(0.3, 0.0), (0.3, 0.6)]),       # a = 0 belongs to 'none'; b = 0 only removes the prior
    ("none", [0.3], [0.0], []),                                      # a = b = 0 is plain decoding
    ("zero", [0.5, 0.5], [1.0, 1.0], [(0.5, 1.0)]),
])
def test_fusion_grid(prior, a, b, pairs):
    assert decode.fusion_grid(prior, a, b) == pairs


@pytest.mark.parametrize("value, text", [(0.3, "0.3"), (1.0, "1"), (-2.0, "-2"), (0.0, "0"), (0.25, "0.25")])
def test_numbers_in_file_names(value, text):
    assert decode.fmt(value) == text
