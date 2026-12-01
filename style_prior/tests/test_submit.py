"""style_prior/submit.sh: what a job is given, and what it refuses.

Runs it with DRY_RUN=1, which prints the settings without running anything.
"""
import os
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SUBMIT = REPO_ROOT / "style_prior" / "submit.sh"
CLEARED = ["RUN", "RUN_DIR", "RUNS_DIR", "STYLE_DIR", "EVAL_SETS", "LMS", "BASE_LM", "LM_EPOCHS", "TARGETS",
           "PRIORS", "PRIOR_LM", "A", "B", "ALPHA", "EOS_BIAS", "SKIP_SPICE", "AFTER", "RECAP_ACCOUNT", "RECAP_QOS",
           "RECAP_GPU", "RECAP_CPUS", "RECAP_MEM", "NOTIFY_EMAIL", "LOCAL", "DRY_RUN", "STAGE",
           "DECODE_FEAT_DIR", "DECODE_CACHE_DIR", "DECODE_LABELS_DIR", "DECODE_TRAIN_CSV",
           "BEATS_CKPT", "VARIANTS", "VARIANT", "SPLIT", "CLOTHO_DIR", "CLOTHO_DATA", "CLOTHO_FEAT_ROOT", "DATASET",
           "DATASET_FEAT_DIR", "HOME_CHECK", "DECODE_OUT", "BY_STYLE", "COMPARE_LMS", "AUDIO_DIR", "CHECK_CSV",
           "CHECK_SPLIT"]


@pytest.fixture
def scratch(tmp_path):
    run = tmp_path / "recap" / "runs" / "c_paper_k0_beats-medium_s42"
    run.mkdir(parents=True)
    for f in ("model.safetensors", "config.json", "settings.txt"):
        (run / f).write_text("")
    return tmp_path / "recap"


def submit(job, scratch, *options, **env_vars):
    env = {k: v for k, v in os.environ.items() if k not in CLEARED}
    # As on the cluster: a training job's folders are still exported.
    env.update(DRY_RUN="1", SCRATCH_RECAP=str(scratch), RECAP_ACCOUNT="acct",
               FEAT_DIR="/left/over/features", CACHE_DIR="/left/over/features", LABELS_DIR="/left/over/labels")
    env.update({k: str(v) for k, v in env_vars.items()})
    return subprocess.run(["bash", str(SUBMIT), job, *options], env=env, capture_output=True, text=True)


def settings(result):
    assert result.returncode == 0, result.stderr
    return dict(line.split("=", 1) for line in result.stdout.splitlines()
                if "=" in line and not line.startswith(("sbatch ", "bash ")))


RUN = "c_paper_k0_beats-medium_s42"


def test_lms_job(scratch):
    result = submit("lms", scratch, RUN=RUN)
    assert settings(result) == {
        "STAGE": "lms", "RUN_DIR": f"{scratch}/runs/{RUN}", "LMS": "short long all", "BASE_LM": "gpt2",
        "LM_EPOCHS": "3", "EVAL_SETS": "val:data/paper_split/val.csv:val test:data/paper_split/test.csv:test"}
    command = result.stdout.splitlines()[0]
    assert command.startswith("sbatch --account=acct --qos=inferno --gres=gpu:a100:1 ")
    assert "--time=01:00:00" in command and "--job-name=recap-style-lms" in command
    assert command.endswith(" style_prior/phoenix_style_prior.sbatch")


def test_decode_job(scratch):
    result = submit("decode", scratch, "--exclude=node1", RUN=RUN, AFTER=123)
    assert settings(result) == {
        "STAGE": "decode", "RUN_DIR": f"{scratch}/runs/{RUN}", "TARGETS": "short long", "PRIORS": "none zero lm",
        "PRIOR_LM": "all", "A": "0.3", "B": "0.3 0.6", "ALPHA": "0.1", "EOS_BIAS": "-2 -1 1 2", "SKIP_SPICE": "1",
        "EVAL_SETS": "val:data/paper_split/val.csv:val test:data/paper_split/test.csv:test"}
    command = result.stdout.splitlines()[0]
    assert "--time=06:00:00" in command and "--dependency=afterok:123" in command
    assert command.endswith(" --exclude=node1 style_prior/phoenix_style_prior.sbatch")


def test_settings_can_be_changed(scratch):
    got = settings(submit("decode", scratch, RUN=RUN, TARGETS="short_1000", PRIORS="none", B="0.5 1", EOS_BIAS="",
                          STYLE_DIR="/elsewhere", DECODE_FEAT_DIR="/on/purpose"))
    assert (got["TARGETS"], got["PRIORS"], got["B"], got["EOS_BIAS"]) == ("short_1000", "none", "0.5 1", "")
    assert got["STYLE_DIR"] == "/elsewhere" and got["DECODE_FEAT_DIR"] == "/on/purpose"


def test_run_given_as_a_path(scratch, tmp_path):
    assert settings(submit("lms", scratch, RUN=f"{scratch}/runs/{RUN}/"))["RUN_DIR"] == f"{scratch}/runs/{RUN}"


def test_local_runs_the_job_script_directly(scratch):
    result = submit("decode", scratch, RUN=RUN, LOCAL=1, RECAP_ACCOUNT="")
    assert result.stdout.startswith("bash style_prior/phoenix_style_prior.sbatch 2>&1 | tee logs/recap-style-prior-decode-")
    assert settings(result)["STAGE"] == "decode"


@pytest.mark.parametrize("job, env_vars, message", [
    ("decode", {}, "set RUN"),
    ("decode", {"RUN": "no_such_run"}, "not a finished run"),
    ("decode", {"RUN": RUN, "PRIORS": "none audio"}, "PRIORS are none, zero and lm"),
    ("decode", {"RUN": RUN, "B": "0.3 big"}, "B must be numbers"),
    ("decode", {"RUN": RUN, "A": "-0.3"}, "A must be numbers"),
    ("decode", {"RUN": RUN, "EOS_BIAS": "1 x"}, "EOS_BIAS must be numbers"),
    ("decode", {"RUN": RUN, "AFTER": "soon"}, "AFTER must be a job id"),
    ("lms", {"RUN": RUN, "LM_EPOCHS": "0"}, "LM_EPOCHS"),
    ("train", {"RUN": RUN}, "unknown job"),
    ("lms", {"RUN": RUN, "RECAP_ACCOUNT": ""}, "set RECAP_ACCOUNT"),
])
def test_refused(scratch, job, env_vars, message):
    result = submit(job, scratch, **env_vars)
    assert result.returncode != 0
    assert message in result.stderr


def test_list(scratch):
    result = submit("list", scratch)
    assert result.returncode == 0 and "lms" in result.stdout and "decode" in result.stdout


def job_script(scratch, **env_vars):
    """The job script itself, up to the point where it would start working."""
    env = {k: v for k, v in os.environ.items() if k not in CLEARED}
    env.update(DRY_RUN="1", SCRATCH_RECAP=str(scratch), RUN_DIR=f"{scratch}/runs/{RUN}",
               FEAT_DIR="/left/over/features")
    env.update({k: str(v) for k, v in env_vars.items()})
    return subprocess.run(["bash", str(REPO_ROOT / "style_prior" / "phoenix_style_prior.sbatch")], env=env,
                          capture_output=True, text=True, cwd=REPO_ROOT)


def test_job_script_says_what_it_will_do(scratch):
    lms = job_script(scratch, STAGE="lms")
    assert lms.returncode == 0, lms.stderr
    assert f"style sets and language models: {scratch}/style_prior" in lms.stdout
    assert "language models: short long all (from gpt2, 3 epochs)" in lms.stdout
    decode = job_script(scratch, STAGE="decode", EOS_BIAS="")
    assert "targets: short long  priors: none zero lm  a: 0.3  b: 0.3 0.6  alpha: 0.1  eos bias: none" in decode.stdout
    assert "/left/over" not in lms.stdout + decode.stdout


def test_job_script_refuses_a_bad_stage_or_run(scratch):
    assert "STAGE must be lms or decode" in job_script(scratch, STAGE="train").stderr
    assert "not a finished run" in job_script(scratch, STAGE="lms", RUN_DIR="/nowhere").stderr


def test_decode_job_needs_the_language_models_first(scratch):
    result = job_script(scratch, STAGE="decode", DRY_RUN="0", SKIP_CONDA="1", ALLOW_CPU="1")
    assert result.returncode != 0
    assert f"no language model {scratch}/style_prior/lms/short: run the lms stage first" in result.stderr


# ---------- another dataset ----------

def test_clotho_prepare_and_lm_jobs(scratch):
    result = submit("clotho-prepare", scratch, RUN=RUN, BEATS_CKPT="/models/BEATs_x.pt")
    assert settings(result) == {
        "STAGE": "prepare", "RUN_DIR": f"{scratch}/runs/{RUN}", "BEATS_CKPT": "/models/BEATs_x.pt",
        "VARIANTS": "first10 windows", "CLOTHO_DATA": f"{scratch}/clotho",
        "CLOTHO_FEAT_ROOT": f"{scratch}/features_beats_clotho"}
    command = result.stdout.splitlines()[0]
    assert "--time=01:00:00" in command and "--job-name=recap-style-clotho-prepare" in command
    assert command.endswith(" style_prior/phoenix_clotho.sbatch")

    result = submit("clotho-lm", scratch, RUN=RUN, CLOTHO_DIR="/downloads/clotho")
    assert settings(result) == {
        "STAGE": "lm", "RUN_DIR": f"{scratch}/runs/{RUN}", "BASE_LM": "gpt2", "LM_EPOCHS": "3",
        "CLOTHO_DIR": "/downloads/clotho", "CLOTHO_DATA": f"{scratch}/clotho"}
    assert result.stdout.splitlines()[0].endswith(" style_prior/phoenix_clotho.sbatch")


def test_clotho_decode_jobs(scratch):
    run = f"{scratch}/runs/{RUN}"
    common = {"STAGE": "decode", "RUN_DIR": run, "PRIOR_LM": "all", "A": "0.3", "B": "0.3 0.6", "ALPHA": "0.1",
              "SKIP_SPICE": "1", "DATASET": "clotho", "HOME_CHECK": "val:data/paper_split/val.csv:val"}
    # Validation: plain decoding only, in a folder of its own.
    result = submit("clotho-decode", scratch, RUN=RUN, VARIANT="windows", SPLIT="val")
    assert settings(result) == {
        **common, "TARGETS": "", "PRIORS": "", "EOS_BIAS": "",
        "EVAL_SETS": f"validation:{scratch}/clotho/val.csv:val",
        "DATASET_FEAT_DIR": f"{scratch}/features_beats_clotho_windows",
        "DECODE_OUT": f"{run}/style_prior_clotho_windows_val"}
    # Evaluation: the grid, and the table with intervals at the end.
    result = submit("clotho-decode", scratch, RUN=RUN, VARIANT="first10")
    assert settings(result) == {
        **common, "TARGETS": "clotho long", "PRIORS": "lm", "EOS_BIAS": "-1 -2 -3 -4",
        "EVAL_SETS": f"evaluation:{scratch}/clotho/test.csv:test",
        "DATASET_FEAT_DIR": f"{scratch}/features_beats_clotho_first10",
        "DECODE_OUT": f"{run}/style_prior_clotho_first10", "BY_STYLE": "1"}
    command = result.stdout.splitlines()[0]
    assert "--job-name=recap-style-clotho-decode" in command
    assert command.endswith(" style_prior/phoenix_style_prior.sbatch")
    # The grid can be changed as for the run's own dataset.
    got = settings(submit("clotho-decode", scratch, RUN=RUN, VARIANT="windows", TARGETS="clotho", EOS_BIAS="-3 -5"))
    assert (got["TARGETS"], got["PRIORS"], got["EOS_BIAS"]) == ("clotho", "lm", "-3 -5")


@pytest.mark.parametrize("job, env_vars, message", [
    ("clotho-prepare", {"RUN": RUN}, "set BEATS_CKPT"),
    ("clotho-prepare", {"RUN": RUN, "BEATS_CKPT": "/m/b.pt", "VARIANTS": "first10 whole"}, "VARIANTS are first10 and windows"),
    ("clotho-prepare", {"RUN": RUN, "BEATS_CKPT": "/no/such.pt", "DRY_RUN": "0"}, "BEATS_CKPT=/no/such.pt not found"),
    ("clotho-lm", {"RUN": RUN, "LM_EPOCHS": "none"}, "LM_EPOCHS"),
    ("clotho-decode", {"RUN": RUN}, "set VARIANT"),
    ("clotho-decode", {"RUN": RUN, "VARIANT": "whole"}, "VARIANT is first10 or windows"),
    ("clotho-decode", {"RUN": RUN, "VARIANT": "windows", "SPLIT": "train"}, "SPLIT is val or test"),
    ("clotho-decode", {"RUN": RUN, "VARIANT": "windows", "DRY_RUN": "0"}, "run clotho-prepare first"),
    ("clotho-decode", {"VARIANT": "windows"}, "set RUN"),
])
def test_clotho_jobs_refused(scratch, job, env_vars, message):
    result = submit(job, scratch, **env_vars)
    assert result.returncode != 0
    assert message in result.stderr


def test_plain_decoding_of_the_runs_own_dataset_still_needs_a_target(scratch):
    result = submit("decode", scratch, RUN=RUN, TARGETS="")
    assert result.returncode != 0 and "TARGETS is empty" in result.stderr


def clotho_script(scratch, **env_vars):
    env = {k: v for k, v in os.environ.items() if k not in CLEARED}
    env.update(DRY_RUN="1", SCRATCH_RECAP=str(scratch), RUN_DIR=f"{scratch}/runs/{RUN}", PROJ="/project")
    env.update({k: str(v) for k, v in env_vars.items()})
    return subprocess.run(["bash", str(REPO_ROOT / "style_prior" / "phoenix_clotho.sbatch")], env=env,
                          capture_output=True, text=True, cwd=REPO_ROOT)


def test_clotho_job_script_says_what_it_will_do(scratch):
    prepare = clotho_script(scratch, STAGE="prepare", BEATS_CKPT="/models/BEATs_x.pt")
    assert prepare.returncode == 0, prepare.stderr
    assert "clotho files: /project/clotho" in prepare.stdout and f"caption files: {scratch}/clotho" in prepare.stdout
    assert f"features: {scratch}/features_beats_clotho_<variant> for: first10 windows" in prepare.stdout
    lm = clotho_script(scratch, STAGE="lm")
    assert f"language model: {scratch}/style_prior/lms/clotho (from gpt2, 3 epochs), compared with: all long" in lm.stdout
    assert "STAGE must be prepare or lm" in clotho_script(scratch, STAGE="decode").stderr
    assert "set BEATS_CKPT" in clotho_script(scratch, STAGE="prepare").stderr
    assert "not a finished run" in clotho_script(scratch, STAGE="lm", RUN_DIR="/nowhere").stderr


def test_decode_job_script_names_the_other_dataset(scratch):
    decode = job_script(scratch, STAGE="decode", TARGETS="", PRIORS="", EOS_BIAS="", DATASET="clotho",
                        DATASET_FEAT_DIR="/feats/clotho_windows", DECODE_OUT="/run/style_prior_clotho_windows_val")
    assert decode.returncode == 0, decode.stderr
    assert "targets: none  priors: none  a: 0.3  b: 0.3 0.6  alpha: 0.1  eos bias: none" in decode.stdout
    assert "dataset: clotho  features: /feats/clotho_windows  results: /run/style_prior_clotho_windows_val" in decode.stdout


def test_another_dataset_left_in_the_shell_does_not_reach_a_plain_decode_job(scratch, tmp_path):
    """With a stand-in for sbatch that prints what the job would be given."""
    fake = tmp_path / "bin" / "sbatch"
    fake.parent.mkdir()
    fake.write_text("#!/bin/bash\nenv | grep -E '^(STAGE|DATASET|DATASET_FEAT_DIR|HOME_CHECK|DECODE_OUT|BY_STYLE)=' | sort\n")
    fake.chmod(0o755)
    left_over = dict(DATASET="clotho", DATASET_FEAT_DIR="/left/over/clotho", HOME_CHECK="val:x:val",
                     DECODE_OUT="/left/over/out", BY_STYLE=1, DRY_RUN=0, PATH=f"{fake.parent}:{os.environ['PATH']}")
    plain = submit("decode", scratch, RUN=RUN, **left_over)
    assert plain.returncode == 0, plain.stderr
    assert plain.stdout.split() == ["STAGE=decode"]
    # clotho-decode sets the dataset, its features and the results folder itself; HOME_CHECK can be chosen.
    feats = scratch / "features_beats_clotho_windows"
    feats.mkdir()
    (feats / "clotho_test.hdf5").write_text("")
    (scratch / "clotho").mkdir()
    (scratch / "clotho" / "test.csv").write_text("")
    other = submit("clotho-decode", scratch, RUN=RUN, VARIANT="windows", **left_over)
    assert other.returncode == 0, other.stderr
    assert other.stdout.split() == ["BY_STYLE=1", "DATASET=clotho", f"DATASET_FEAT_DIR={feats}",
                                    f"DECODE_OUT={scratch}/runs/{RUN}/style_prior_clotho_windows",
                                    "HOME_CHECK=val:x:val", "STAGE=decode"]
