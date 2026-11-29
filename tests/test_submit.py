"""Tests for scripts/submit.sh run naming and its guards.

Runs submit.sh with LOCAL=1 DRY_RUN=1, which prints the settings a job would
get without running it, so these need no GPU, Slurm or data.

Run: python -m pytest tests/test_submit.py -q
"""
import os
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SUBMIT = REPO_ROOT / "scripts" / "submit.sh"

# Variables a developer's shell may have exported that would change the result.
CLEARED = ["FEAT_DIR", "CACHE_DIR", "ENCODER_NAME", "DECODER_NAME", "RUN_NAME",
           "K", "SEED", "DEDUP", "XATTN", "TRAIN_DECODER", "PROMPT_DROPOUT", "TAG",
           "CLAP", "RUNS_DIR", "EVAL_SETS", "RECAP_ACCOUNT", "KEEP", "PATIENCE",
           "SNAPSHOT_EVERY", "EPOCHS", "RESUME_FROM", "CHECKPOINT_EVERY",
           "BEATS_CKPT", "POOL", "DATA_DIR", "MATCH_FEAT_DIR",
           "TRAIN_DIR", "EMB_DIR", "DATASTORE_DIR", "CAP", "DROP_PCT", "ARCH", "LR",
           "AUDIO_POOL", "AUDIO_MERGE", "LORA_R", "LORA_TARGETS", "LORA_DROPOUT", "PROJ_LR", "LORA_WARMUP",
           "LABELS", "LABELS_DIR", "ZERO_AUDIO", "LAYERS", "LAYER_MERGE",
           "RUN", "RUN_DIR", "LENGTH_PENALTIES", "SKIP_SPICE",
           "DECODE_FEAT_DIR", "DECODE_CACHE_DIR", "DECODE_LABELS_DIR", "DECODE_TRAIN_CSV", "LABELS_DIR", "CACHE_DIR"]


def submit(job, tmp_path, **env_vars):
    env = {k: v for k, v in os.environ.items() if k not in CLEARED}
    env.update(LOCAL="1", DRY_RUN="1", SCRATCH_RECAP=str(tmp_path / "recap"),
               AUDIO_DIR=str(tmp_path / "audio"))
    env.update({k: str(v) for k, v in env_vars.items()})
    return subprocess.run(["bash", str(SUBMIT), job], env=env,
                          capture_output=True, text=True)


def settings(result):
    assert result.returncode == 0, result.stderr
    return dict(line.split("=", 1) for line in result.stdout.splitlines()
                if "=" in line and not line.startswith(("bash ", "job:")))


@pytest.mark.parametrize("job, env_vars, name", [
    ("g1", {}, "g1_k0_s42"),
    ("g2", {}, "g2_k4_s42"),
    ("g2", {"K": 2, "DEDUP": 1}, "g2_k2_dedup_s42"),
    ("run-a", {}, "a_paper_k4_s42"),
    ("run-b", {}, "b_full_k4_s42"),
    ("run-c", {}, "c_paper_k0_s42"),
    ("run-a", {"SEED": 1}, "a_paper_k4_s1"),
])
def test_default_run_names_unchanged(tmp_path, job, env_vars, name):
    assert settings(submit(job, tmp_path, **env_vars))["RUN_NAME"] == name


@pytest.mark.parametrize("env_vars, name", [
    ({"XATTN": 28}, "a_paper_k4_x28_s42"),
    ({"XATTN": 3.5}, "a_paper_k4_x3.5_s42"),
    ({"XATTN": 7}, "a_paper_k4_s42"),            # the default adds nothing
    ({"TRAIN_DECODER": 1}, "a_paper_k4_ftdec_s42"),
    ({"TRAIN_DECODER": 0}, "a_paper_k4_s42"),
    ({"PROMPT_DROPOUT": 0.3}, "a_paper_k4_pd0.3_s42"),
    ({"PROMPT_DROPOUT": "0.0"}, "a_paper_k4_s42"),
    ({"DEDUP": 1, "XATTN": 14, "TAG": "try1"}, "a_paper_k4_dedup_x14_try1_s42"),
    ({"KEEP": "last"}, "a_paper_k4_last_s42"),
    ({"KEEP": "best"}, "a_paper_k4_s42"),
    ({"KEEP": "last", "XATTN": 28}, "a_paper_k4_x28_last_s42"),
])
def test_variant_suffixes(tmp_path, env_vars, name):
    assert settings(submit("run-a", tmp_path, **env_vars))["RUN_NAME"] == name


@pytest.mark.parametrize("env_vars", [
    {"XATTN": 5}, {"TRAIN_DECODER": "yes"}, {"KEEP": "first"},
    {"KEEP": "last", "PATIENCE": 5}, {"PROMPT_DROPOUT": "abc"},
    {"PROMPT_DROPOUT": 2}, {"TAG": "has space"}, {"TAG": "a/b"},
])
def test_bad_values_are_refused(tmp_path, env_vars):
    result = submit("run-a", tmp_path, **env_vars)
    assert result.returncode != 0


def test_cache_dir_override_needs_a_tag(tmp_path):
    full = tmp_path / "recap" / "features"
    refused = submit("run-a", tmp_path, CACHE_DIR=full)
    assert refused.returncode != 0 and "TAG" in refused.stderr
    s = settings(submit("run-a", tmp_path, CACHE_DIR=full, TAG="ds2"))
    assert s["RUN_NAME"] == "a_paper_k4_ds2_s42"
    assert s["CACHE_DIR"] == str(full)


def test_run_a_defaults_to_paper_caches(tmp_path):
    s = settings(submit("run-a", tmp_path))
    assert s["CACHE_DIR"] == str(tmp_path / "recap" / "features_paper")


@pytest.mark.parametrize("var, value", [
    ("FEAT_DIR", "/elsewhere/features"),
    ("ENCODER_NAME", "laion/clap-htsat-unfused"),
    ("DECODER_NAME", "gpt2-medium"),
])
def test_other_overrides_need_a_tag(tmp_path, var, value):
    result = submit("run-c", tmp_path, **{var: value})
    assert result.returncode != 0 and var in result.stderr
    assert submit("run-c", tmp_path, TAG="t", **{var: value}).returncode == 0


def test_overrides_equal_to_the_defaults_need_no_tag(tmp_path):
    recap = tmp_path / "recap"
    assert submit("run-a", tmp_path, FEAT_DIR=f"{recap}/features/",
                  CACHE_DIR=recap / "features_paper",
                  ENCODER_NAME="laion/clap-htsat-fused",
                  DECODER_NAME="gpt2").returncode == 0


def test_preprocessing_takes_a_feat_dir_without_a_tag(tmp_path):
    s = settings(submit("preprocess", tmp_path, FEAT_DIR=tmp_path / "f2",
                        CLAP="laion/clap-htsat-unfused"))
    assert s["FEAT_DIR"] == str(tmp_path / "f2")
    assert s["CLAP"] == "laion/clap-htsat-unfused"


def test_keep_last_turns_off_early_stopping(tmp_path):
    assert settings(submit("run-a", tmp_path))["PATIENCE"] == "5"
    s = settings(submit("run-a", tmp_path, KEEP="last"))
    assert s["PATIENCE"] == "0" and s["KEEP"] == "last" and s["EPOCHS"] == "100"
    assert settings(submit("run-a", tmp_path, KEEP="last", PATIENCE=0))["PATIENCE"] == "0"


def test_resume_from_needs_a_tag_and_a_checkpoint(tmp_path):
    ckpt = tmp_path / "run" / "snapshots" / "epoch050"
    ckpt.mkdir(parents=True)
    refused = submit("run-a", tmp_path, RESUME_FROM=ckpt, TAG="from50")
    assert refused.returncode != 0 and "not a full checkpoint" in refused.stderr
    (ckpt / "trainer_state.json").write_text("{}")
    model_only = submit("run-a", tmp_path, RESUME_FROM=ckpt, TAG="from50")
    assert model_only.returncode != 0 and "not a full checkpoint" in model_only.stderr
    (ckpt / "optimizer.pt").write_text("")
    (ckpt / "scheduler.pt").write_text("")
    no_tag = submit("run-a", tmp_path, RESUME_FROM=ckpt)
    assert no_tag.returncode != 0 and "RESUME_FROM" in no_tag.stderr
    s = settings(submit("run-a", tmp_path, RESUME_FROM=ckpt, TAG="from50", KEEP="last"))
    assert s["RUN_NAME"] == "a_paper_k4_last_from50_s42" and s["RESUME_FROM"] == str(ckpt)


def test_beats_features_defaults(tmp_path):
    got = settings(submit("beats-features", tmp_path, BEATS_CKPT=tmp_path / "b.pt"))
    assert got["FEAT_DIR"] == str(tmp_path / "recap" / "features_beats")
    assert got["DATA_DIR"] == "data/paper_split"
    assert got["BEATS_CKPT"] == str(tmp_path / "b.pt")
    assert got["MATCH_FEAT_DIR"] == str(tmp_path / "recap" / "features")
    got = settings(submit("beats-features", tmp_path, BEATS_CKPT="b.pt", POOL=1,
                          FEAT_DIR=tmp_path / "fb"))
    assert got["FEAT_DIR"] == str(tmp_path / "fb") and got["POOL"] == "1"


def test_beats_features_needs_a_checkpoint_and_audio(tmp_path):
    assert submit("beats-features", tmp_path).returncode != 0
    assert submit("beats-features", tmp_path, BEATS_CKPT="b.pt", AUDIO_DIR="").returncode != 0


def _train_dir(tmp_path, val_text=None):
    d = tmp_path / "expanded"
    d.mkdir(parents=True, exist_ok=True)
    (d / "train.csv").write_text("youtube_id,start_time,caption\n")
    for split in ("val", "test"):
        text = (REPO_ROOT / "data" / "paper_split" / f"{split}.csv").read_text()
        (d / f"{split}.csv").write_text(val_text if (val_text and split == "val") else text)
    return d


@pytest.mark.parametrize("job", ["run-a", "run-c"])
def test_train_dir_replaces_only_the_training_data(tmp_path, job):
    d = _train_dir(tmp_path)
    got = settings(submit(job, tmp_path, TRAIN_DIR=d, TAG="plus"))
    assert got["DATA_DIR"] == str(d)
    assert "data/paper_split/test.csv" in got["EVAL_SETS"] and got["RUN_NAME"].endswith("_plus_s42")
    assert submit(job, tmp_path, TRAIN_DIR=d).returncode != 0          # needs a TAG


def test_train_dir_must_keep_the_paper_val_and_test(tmp_path):
    d = _train_dir(tmp_path, val_text="youtube_id,start_time,caption\nx,0,other.\n")
    result = submit("run-a", tmp_path, TRAIN_DIR=d, TAG="plus")
    assert result.returncode != 0 and "differs" in result.stderr
    assert submit("g2", tmp_path, TRAIN_DIR=_train_dir(tmp_path / "ok"), TAG="x").returncode != 0


def test_expand_data_defaults(tmp_path):
    got = settings(submit("expand-data", tmp_path))
    assert got["EMB_DIR"] == str(tmp_path / "recap" / "features")
    assert got["DATASTORE_DIR"] == str(tmp_path / "recap" / "features_unfused")
    assert got["CACHE_DIR"] == str(tmp_path / "recap" / "features_unfused_plus")
    assert submit("expand-data", tmp_path, AUDIO_DIR="").returncode != 0


@pytest.mark.parametrize("job, name", [("run-a", "a_paper_k4_prefix_s42"), ("run-c", "c_paper_k0_prefix_s42")])
def test_prefix_arch_defaults(tmp_path, job, name):
    got = settings(submit(job, tmp_path, ARCH="prefix"))
    assert got["RUN_NAME"] == name and got["ARCH"] == "prefix"
    assert got["DECODER_NAME"] == "Qwen/Qwen2.5-1.5B"
    assert (got["EPOCHS"], got["PATIENCE"], got["LR"]) == ("20", "3", "1e-4")
    got = settings(submit(job, tmp_path, ARCH="prefix", EPOCHS=5, LR="2e-4"))
    assert (got["EPOCHS"], got["LR"]) == ("5", "2e-4")


def test_prefix_arch_rejects_cross_attention_settings(tmp_path):
    assert submit("run-a", tmp_path, ARCH="prefix", XATTN=28).returncode != 0
    assert submit("run-a", tmp_path, ARCH="prefix", TRAIN_DECODER=1).returncode != 0
    assert submit("run-a", tmp_path, ARCH="nope").returncode != 0
    # another LLM is a different model: it needs a TAG like any DECODER_NAME
    assert submit("run-a", tmp_path, ARCH="prefix", DECODER_NAME="meta-llama/Llama-3.2-1B").returncode != 0
    assert settings(submit("run-a", tmp_path, ARCH="prefix", DECODER_NAME="meta-llama/Llama-3.2-1B",
                           TAG="llama"))["RUN_NAME"] == "a_paper_k4_prefix_llama_s42"


def test_default_runs_keep_the_old_learning_rate(tmp_path):
    assert "LR" not in settings(submit("run-a", tmp_path))


@pytest.mark.parametrize("env, suffix", [
    (dict(AUDIO_POOL=2, AUDIO_MERGE="concat"), "_prefix_ap2c"),
    (dict(AUDIO_POOL=1), "_prefix_ap1"),
    (dict(AUDIO_MERGE="concat"), "_prefix_ap4c"),
    (dict(PROJ_LR="1e-3"), "_prefix_plr1e-3"),
    (dict(LORA_WARMUP=1), "_prefix_wu1"),
    (dict(LORA_TARGETS="attn", LORA_R=8, LORA_DROPOUT=0.1), "_prefix_r8_attn_ld0.1"),
    (dict(AUDIO_POOL=2, AUDIO_MERGE="concat", PROJ_LR="1e-3", LORA_WARMUP=1), "_prefix_ap2c_plr1e-3_wu1"),
    (dict(AUDIO_POOL=4, AUDIO_MERGE="mean", LORA_R=16, LORA_TARGETS="all", LORA_DROPOUT=0.05, LORA_WARMUP=0),
     "_prefix"),                                              # the defaults add nothing
])
def test_prefix_settings_show_in_the_run_name(tmp_path, env, suffix):
    got = settings(submit("run-c", tmp_path, ARCH="prefix", **env))
    assert got["RUN_NAME"] == f"c_paper_k0{suffix}_s42"
    for k, v in env.items():
        assert got[k] == str(v)


def test_prefix_settings_are_checked(tmp_path):
    for bad in (dict(AUDIO_POOL=3), dict(AUDIO_MERGE="max"), dict(LORA_TARGETS="mlp"), dict(LORA_R=0),
                dict(LORA_R="8.5"), dict(PROJ_LR="fast"), dict(LORA_WARMUP="one"), dict(LORA_DROPOUT="x")):
        assert submit("run-c", tmp_path, ARCH="prefix", **bad).returncode != 0, bad
    for only_prefix in (dict(AUDIO_POOL=2), dict(PROJ_LR="1e-3"), dict(LORA_WARMUP=1), dict(LORA_TARGETS="attn")):
        result = submit("run-c", tmp_path, **only_prefix)                 # GPT-2 run
        assert result.returncode != 0 and "ARCH=prefix" in result.stderr, only_prefix


@pytest.mark.parametrize("env, name", [
    (dict(LABELS=5), "c_paper_k0_lab5_s42"),
    (dict(LABELS=0), "c_paper_k0_s42"),
    (dict(ZERO_AUDIO=1), "c_paper_k0_noaudio_s42"),
    (dict(LABELS=5, ZERO_AUDIO=1, ARCH="prefix"), "c_paper_k0_lab5_noaudio_prefix_s42"),
    (dict(LABELS=3, ARCH="prefix", AUDIO_POOL=2, AUDIO_MERGE="concat"), "c_paper_k0_lab3_prefix_ap2c_s42"),
])
def test_labels_and_no_audio_show_in_the_run_name(tmp_path, env, name):
    got = settings(submit("run-c", tmp_path, **env))
    assert got["RUN_NAME"] == name
    for k, v in env.items():
        assert got[k] == str(v)


def test_labels_settings_are_checked_and_passed_on(tmp_path):
    for bad in (dict(LABELS="five"), dict(LABELS=-1), dict(ZERO_AUDIO=2)):
        assert submit("run-c", tmp_path, **bad).returncode != 0, bad
    got = settings(submit("run-a", tmp_path, LABELS=5, LABELS_DIR=tmp_path / "lab"))
    assert got["LABELS_DIR"] == str(tmp_path / "lab") and got["RUN_NAME"] == "a_paper_k4_lab5_s42"
    got = settings(submit("beats-features", tmp_path, BEATS_CKPT="b.pt", LAYERS="4,8,12",
                          FEAT_DIR=tmp_path / "fl"))
    assert got["LAYERS"] == "4,8,12" and got["FEAT_DIR"] == str(tmp_path / "fl")
    # LAYERS is for the features job; a training job would silently ignore it.
    result = submit("run-c", tmp_path, ARCH="prefix", LAYERS="4,8,12")
    assert result.returncode != 0 and "only applies to beats-features" in result.stderr
    result = submit("beats-features", tmp_path, BEATS_CKPT="b.pt", LAYERS="4-12", FEAT_DIR=tmp_path / "fl")
    assert result.returncode != 0 and "LAYERS must be" in result.stderr


def test_layer_merge_shows_in_the_run_name_and_is_checked(tmp_path):
    got = settings(submit("run-c", tmp_path, ARCH="prefix", LAYER_MERGE="concat", PROJ_LR="1e-3",
                          FEAT_DIR=tmp_path / "l", TAG="l4-8-12"))
    assert got["RUN_NAME"] == "c_paper_k0_prefix_plr1e-3_lcat_l4-8-12_s42" and got["LAYER_MERGE"] == "concat"
    assert settings(submit("run-c", tmp_path, ARCH="prefix", LAYER_MERGE="mix"))["RUN_NAME"] == "c_paper_k0_prefix_s42"
    assert submit("run-c", tmp_path, ARCH="prefix", LAYER_MERGE="sum").returncode != 0
    result = submit("run-c", tmp_path, LAYER_MERGE="concat")                  # a GPT-2 run
    assert result.returncode != 0 and "only applies with ARCH=prefix" in result.stderr
    # Features that are already there are checked at submission, not hours later.
    one, three = tmp_path / "one", tmp_path / "three"
    for folder, encoder in ((one, "beats b.pt pool=4"), (three, "beats b.pt pool=4 layers=4,8,12"),
                            (tmp_path / "single", "beats b.pt pool=4 layers=8")):
        folder.mkdir()
        (folder / "encoder.txt").write_text(encoder + "\n")
    for folder in (one, tmp_path / "single"):
        result = submit("run-c", tmp_path, ARCH="prefix", LAYER_MERGE="concat", FEAT_DIR=folder, TAG="x")
        assert result.returncode != 0 and "holds one encoder layer" in result.stderr
    assert submit("run-c", tmp_path, ARCH="prefix", LAYER_MERGE="concat", FEAT_DIR=three, TAG="x").returncode == 0
    assert submit("run-c", tmp_path, ARCH="prefix", FEAT_DIR=one, TAG="x").returncode == 0       # blending: no check


def _finished_run(folder):
    folder.mkdir(parents=True)
    for name in ("model.safetensors", "config.json", "settings.txt"):
        (folder / name).write_text("x")
    return folder


def test_decode_job_takes_a_finished_run(tmp_path):
    runs = tmp_path / "recap" / "runs"
    run = _finished_run(runs / "c_paper_k0_lab5_s42")
    result = submit("decode", tmp_path, RUN="c_paper_k0_lab5_s42")
    got = settings(result)
    assert "scripts/phoenix_decode.sbatch" in result.stdout
    assert got["RUN_DIR"] == str(run) and got["LENGTH_PENALTIES"] == "0 0.5 1" and got["SKIP_SPICE"] == "1"
    # The run's own settings decide the features and caches: nothing is passed as an override.
    assert not any(k.startswith("DECODE_") for k in got)
    assert got["EVAL_SETS"] == "val:data/paper_split/val.csv:val test:data/paper_split/test.csv:test"
    # A path works too, and folders or penalties given now are passed on.
    elsewhere = _finished_run(tmp_path / "elsewhere" / "run")
    got = settings(submit("decode", tmp_path, RUN=str(elsewhere) + "/", DECODE_FEAT_DIR=tmp_path / "f",
                          LENGTH_PENALTIES="0 1.5"))
    assert got["RUN_DIR"] == str(elsewhere) and got["DECODE_FEAT_DIR"] == str(tmp_path / "f")
    assert got["LENGTH_PENALTIES"] == "0 1.5"
    # FEAT_DIR is what training jobs take; here it is not an override.
    got = settings(submit("decode", tmp_path, RUN="c_paper_k0_lab5_s42", FEAT_DIR=tmp_path / "f"))
    assert not any(k.startswith("DECODE_") for k in got)


def test_decode_job_checks_its_inputs(tmp_path):
    run = _finished_run(tmp_path / "recap" / "runs" / "r")
    assert "set RUN" in submit("decode", tmp_path).stderr
    result = submit("decode", tmp_path, RUN="no_such_run")
    assert result.returncode != 0 and "not a finished run" in result.stderr
    (run / "model.safetensors").unlink()                       # a run still training
    result = submit("decode", tmp_path, RUN="r")
    assert result.returncode != 0 and "has no model.safetensors" in result.stderr
    (run / "model.safetensors").write_text("x")
    for bad in ("0 long", "-1", "0,1"):
        result = submit("decode", tmp_path, RUN="r", LENGTH_PENALTIES=bad)
        assert result.returncode != 0 and "LENGTH_PENALTIES must be" in result.stderr, bad


# ---- the decode job reads the run's own inputs ----

DECODE = REPO_ROOT / "scripts" / "phoenix_decode.sbatch"


def _decode_run(tmp_path, feat="features_beats", labels=True, k=0):
    """A finished run whose settings.txt records its folders, and those folders."""
    scratch = tmp_path / "recap"
    feats, caches = scratch / feat, scratch / "features_unfused"
    for folder in (feats, caches, scratch / "features"):
        folder.mkdir(parents=True, exist_ok=True)
        for split in ("val", "test"):
            for name in (f"audiocaps_{split}.hdf5", f"empty_{split}.json", f"retrieved_top4_{split}.json",
                         f"labels_{split}.json"):
                (folder / name).write_text("x")
    run = _finished_run(scratch / "runs" / "r")
    lines = [f"K={k}", "CACHE_K=4", "CACHE_VARIANT=", "DATA_DIR=data/paper_split", f"FEAT_DIR={feats}",
             f"CACHE_DIR={caches}", "EPOCHS=100", "ARCH=prefix", "AUDIO_POOL=4 AUDIO_MERGE=mean PROJ_LR=1e-3"]
    if labels:
        lines.append(f"LABELS=5 LABELS_DIR={feats}")
    (run / "settings.txt").write_text("\n".join(lines) + "\n")
    return scratch, run, feats, caches


def _decode(scratch, run, **env_vars):
    env = {k: v for k, v in os.environ.items() if k not in CLEARED}
    env.update(RUN_DIR=str(run), SCRATCH_RECAP=str(scratch), DRY_RUN="1", SKIP_CONDA="1")
    env.update({k: str(v) for k, v in env_vars.items()})
    return subprocess.run(["bash", str(DECODE)], env=env, capture_output=True, text=True, cwd=REPO_ROOT)


def test_decode_uses_the_folders_the_run_recorded(tmp_path):
    scratch, run, feats, caches = _decode_run(tmp_path)
    result = _decode(scratch, run)
    assert result.returncode == 0, result.stderr
    assert f"K=0 features: {feats}  caches: {caches}  labels: 5 from {feats}" in result.stdout
    assert "length penalties: 0 0.5 1" in result.stdout
    # FEAT_DIR, CACHE_DIR and LABELS_DIR left in the shell by a training job change nothing.
    other = scratch / "features"
    leaked = _decode(scratch, run, FEAT_DIR=other, CACHE_DIR=other, LABELS_DIR=other)
    assert leaked.returncode == 0 and leaked.stdout == result.stdout
    # The DECODE_* names are how another folder is given on purpose.
    chosen = _decode(scratch, run, DECODE_FEAT_DIR=other)
    assert f"K=0 features: {other}  caches: {caches}  labels: 5 from {feats}" in chosen.stdout


def test_decode_always_starts_with_penalty_zero(tmp_path):
    scratch, run, *_ = _decode_run(tmp_path, labels=False)
    for given, used in (("1", "0 1"), ("0.5 0 1.5", "0 0.5 1.5"), ("0.0 2", "0 2"), ("0", "0")):
        result = _decode(scratch, run, LENGTH_PENALTIES=given)
        assert f"length penalties: {used}\n" in result.stdout, (given, result.stdout, result.stderr)
    assert "labels: none" in result.stdout
    assert _decode(scratch, run, LENGTH_PENALTIES="0 x").returncode != 0


def test_decode_finds_a_copied_runs_folders_or_stops(tmp_path):
    scratch, run, feats, caches = _decode_run(tmp_path, k=3)
    text = (run / "settings.txt").read_text().replace(str(scratch), "/home/ubuntu/scratch/recap")
    (run / "settings.txt").write_text(text)                    # as recorded on another machine
    result = _decode(scratch, run)
    assert result.returncode == 0, result.stderr
    assert f"K=3 features: {feats}  caches: {caches}" in result.stdout
    assert result.stderr.count("is not on this machine; using") == 3
    (run / "settings.txt").write_text(text.replace("features_unfused", "features_gone"))
    result = _decode(scratch, run)
    assert result.returncode != 0 and "set DECODE_CACHE_DIR" in result.stderr
    # A file the run needs that is not there stops the job before any decoding.
    (run / "settings.txt").write_text(text)
    (caches / "retrieved_top4_test.json").unlink()
    result = _decode(scratch, run)
    assert result.returncode != 0 and "missing" in result.stderr
