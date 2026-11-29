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
           "DECODE_FEAT_DIR", "DECODE_CACHE_DIR", "DECODE_LABELS_DIR", "DECODE_TRAIN_CSV"]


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
