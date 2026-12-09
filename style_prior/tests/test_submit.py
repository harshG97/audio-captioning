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
           "CHECK_SPLIT", "PUSH", "TUNED", "FENSE_DIR", "CHECKPOINT", "ENCLAP_ROOT", "FEATURES", "ENCLAP_ENV", "OUT_TAG", "CONDA_ENV", "DECODE_ARGS", "LM_ROOT", "LM_EPOCHS", "A_GRID", "B_GRID", "PUSH_GRID", "PRIOR_LM",
           "TARGETS", "PRIORS", "SIZE"]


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
        "PUSH": "0", "EVAL_SETS": "val:data/paper_split/val.csv:val test:data/paper_split/test.csv:test"}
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
    assert "STAGE must be lms, decode, confirm or fense" in job_script(scratch, STAGE="train").stderr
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
              "PUSH": "0", "SKIP_SPICE": "1", "DATASET": "clotho", "HOME_CHECK": "val:data/paper_split/val.csv:val"}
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


# ---------- tuning on validation, confirming on evaluation, FENSE ----------

def test_clotho_tune_job(scratch):
    run = f"{scratch}/runs/{RUN}"
    result = submit("clotho-tune", scratch, RUN=RUN, VARIANT="first10")
    assert settings(result) == {
        "STAGE": "decode", "RUN_DIR": run, "TARGETS": "clotho", "PRIORS": "none lm", "PRIOR_LM": "all",
        "A": "0.3 0.6", "B": "0.3 0.6 0.9 1.2", "PUSH": "0 -1 -2", "ALPHA": "0.1", "EOS_BIAS": "-1 -2 -3 -4",
        "SKIP_SPICE": "1", "DATASET": "clotho", "HOME_CHECK": "val:data/paper_split/val.csv:val",
        "EVAL_SETS": f"validation:{scratch}/clotho/val.csv:val",
        "DATASET_FEAT_DIR": f"{scratch}/features_beats_clotho_first10",
        "DECODE_OUT": f"{run}/style_prior_clotho_first10_val"}        # where plain decoding of validation already is
    command = result.stdout.splitlines()[0]
    assert "--time=07:00:00" in command and "--job-name=recap-style-clotho-tune" in command
    assert command.endswith(" style_prior/phoenix_style_prior.sbatch")
    # The grid can be widened; the job then decodes only what is new.
    got = settings(submit("clotho-tune", scratch, RUN=RUN, VARIANT="first10", B="1.5 1.8", PUSH="-3", A="0.9",
                          PRIORS="lm", SPLIT="test", BY_STYLE="1"))
    assert (got["B"], got["PUSH"], got["A"], got["PRIORS"]) == ("1.5 1.8", "-3", "0.9", "lm")
    assert got["EVAL_SETS"].startswith("validation:") and "BY_STYLE" not in got        # validation, whatever the shell says
    # Another time limit goes after the job name: sbatch takes the last one.
    command = submit("clotho-tune", scratch, "--time=05:00:00", RUN=RUN, VARIANT="first10").stdout.splitlines()[0]
    assert command.index("--time=07:00:00") < command.index("--time=05:00:00") < command.index("style_prior/phoenix")
    # No push at all is a choice too.
    assert settings(submit("clotho-tune", scratch, RUN=RUN, VARIANT="first10", PUSH="0"))["PUSH"] == "0"


def test_clotho_confirm_job(scratch):
    run = f"{scratch}/runs/{RUN}"
    result = submit("clotho-confirm", scratch, RUN=RUN, VARIANT="first10", TARGETS="long", B="9", PUSH="-9")
    assert settings(result) == {
        "STAGE": "confirm", "RUN_DIR": run, "PRIOR_LM": "all", "ALPHA": "0.1", "EOS_BIAS": "-1 -2 -3 -4",
        "SKIP_SPICE": "1", "DATASET": "clotho", "HOME_CHECK": "val:data/paper_split/val.csv:val",
        "EVAL_SETS": f"evaluation:{scratch}/clotho/test.csv:test",
        "DATASET_FEAT_DIR": f"{scratch}/features_beats_clotho_first10",
        "DECODE_OUT": f"{run}/style_prior_clotho_first10", "BY_STYLE": "1",
        "TUNED": f"{scratch}/style_prior/clotho_tuned_first10.json", "FENSE_DIR": f"{scratch}/style_prior/fense"}
    assert "--time=01:30:00" in result.stdout.splitlines()[0]
    got = settings(submit("clotho-confirm", scratch, RUN=RUN, VARIANT="windows", STYLE_DIR="/style", TUNED="/t.json"))
    assert (got["TUNED"], got["FENSE_DIR"]) == ("/t.json", "/style/fense")
    got = settings(submit("clotho-confirm", scratch, RUN=RUN, VARIANT="windows", STYLE_DIR="/style"))
    assert got["TUNED"] == "/style/clotho_tuned_windows.json"


def test_clotho_fense_job(scratch):
    run = f"{scratch}/runs/{RUN}"
    result = submit("clotho-fense", scratch, RUN=RUN, VARIANT="first10")
    assert settings(result) == {
        "STAGE": "fense", "RUN_DIR": run, "DATASET": "clotho", "HOME_CHECK": "val:data/paper_split/val.csv:val",
        "EVAL_SETS": f"evaluation:{scratch}/clotho/test.csv:test",
        "DATASET_FEAT_DIR": f"{scratch}/features_beats_clotho_first10",
        "DECODE_OUT": f"{run}/style_prior_clotho_first10", "FENSE_DIR": f"{scratch}/style_prior/fense"}
    assert "--time=00:30:00" in result.stdout.splitlines()[0]
    got = settings(submit("clotho-fense", scratch, RUN=RUN, VARIANT="first10", SPLIT="val", FENSE_DIR="/models/fense"))
    assert (got["DECODE_OUT"], got["FENSE_DIR"]) == (f"{run}/style_prior_clotho_first10_val", "/models/fense")
    assert got["EVAL_SETS"].startswith("validation:")


def clotho_files(scratch, split, variant="first10"):
    feats = scratch / f"features_beats_clotho_{variant}"
    feats.mkdir(exist_ok=True)
    (feats / f"clotho_{split}.hdf5").write_text("")
    (scratch / "clotho").mkdir(exist_ok=True)
    (scratch / "clotho" / f"{split}.csv").write_text("")


@pytest.mark.parametrize("job, env_vars, message", [
    ("clotho-tune", {"RUN": RUN}, "set VARIANT"),
    ("clotho-tune", {"RUN": RUN, "VARIANT": "first10", "PUSH": "strong"}, "PUSH must be numbers"),
    ("clotho-tune", {"RUN": RUN, "VARIANT": "first10", "B": "big"}, "B must be numbers"),
    ("clotho-tune", {"RUN": RUN, "VARIANT": "first10", "DRY_RUN": "0"}, "run clotho-prepare first"),
    ("clotho-confirm", {"RUN": RUN, "VARIANT": "whole"}, "VARIANT is first10 or windows"),
    ("clotho-confirm", {"RUN": RUN, "VARIANT": "first10", "DRY_RUN": "0"}, "pick the settings first (python -m style_prior.tune"),
    ("clotho-fense", {"RUN": RUN, "VARIANT": "first10", "SPLIT": "train"}, "SPLIT is val or test"),
])
def test_tuning_jobs_refused(scratch, job, env_vars, message):
    result = submit(job, scratch, **env_vars)
    assert result.returncode != 0
    assert message in result.stderr


def test_fense_is_refused_where_nothing_is_decoded(scratch):
    clotho_files(scratch, "test")
    result = submit("clotho-fense", scratch, RUN=RUN, VARIANT="first10", DRY_RUN=0)
    assert result.returncode != 0
    assert f"no {scratch}/runs/{RUN}/style_prior_clotho_first10: nothing is decoded there yet" in result.stderr


def test_what_reaches_the_tuning_jobs_is_what_submit_sets(scratch, tmp_path):
    """With a stand-in for sbatch that prints what the job would be given."""
    fake = tmp_path / "bin" / "sbatch"
    fake.parent.mkdir()
    fake.write_text("#!/bin/bash\nenv | grep -E '^(STAGE|DECODE_OUT|BY_STYLE|TUNED|PUSH|TARGETS|EOS_BIAS)=' | sort\n")
    fake.chmod(0o755)
    left_over = dict(BY_STYLE=1, TUNED="/left/over/tuned.json", DECODE_OUT="/left/over/out", DRY_RUN=0,
                     PATH=f"{fake.parent}:{os.environ['PATH']}")
    run = f"{scratch}/runs/{RUN}"
    for split in ("val", "test"):
        clotho_files(scratch, split)
    tune = submit("clotho-tune", scratch, RUN=RUN, VARIANT="first10", **left_over)
    assert tune.returncode == 0, tune.stderr
    assert tune.stdout.split("\n")[:-1] == [f"DECODE_OUT={run}/style_prior_clotho_first10_val", "EOS_BIAS=-1 -2 -3 -4",
                                            "PUSH=0 -1 -2", "STAGE=decode", "TARGETS=clotho"]
    # A plain decode job is given neither the picks nor the results folder left in the shell by a tuning session.
    plain = submit("decode", scratch, RUN=RUN, **left_over)
    assert plain.returncode == 0, plain.stderr
    assert plain.stdout.split("\n")[:-1] == ["EOS_BIAS=-2 -1 1 2", "PUSH=0", "STAGE=decode", "TARGETS=short long"]
    picks = tmp_path / "tuned.json"
    picks.write_text("{}")
    confirm = submit("clotho-confirm", scratch, RUN=RUN, VARIANT="first10", **{**left_over, "TUNED": picks})
    assert confirm.returncode == 0, confirm.stderr
    assert confirm.stdout.split("\n")[:-1] == ["BY_STYLE=1", f"DECODE_OUT={run}/style_prior_clotho_first10",
                                               "EOS_BIAS=-1 -2 -3 -4", "STAGE=confirm", f"TUNED={picks}"]


def test_job_script_says_what_the_new_stages_will_do(scratch):
    confirm = job_script(scratch, STAGE="confirm", TUNED="/style/tuned.json", EOS_BIAS="-1 -2", DATASET="clotho",
                         DATASET_FEAT_DIR="/feats/first10", DECODE_OUT="/run/style_prior_clotho_first10")
    assert confirm.returncode == 0, confirm.stderr
    assert f"picks: /style/tuned.json  alpha: 0.1  eos bias: -1 -2  FENSE models: {scratch}/style_prior/fense" in confirm.stdout
    assert "dataset: clotho  features: /feats/first10  results: /run/style_prior_clotho_first10" in confirm.stdout
    assert "set TUNED" in job_script(scratch, STAGE="confirm").stderr
    missing = job_script(scratch, STAGE="confirm", TUNED="/nowhere/tuned.json", DRY_RUN="0", SKIP_CONDA="1", ALLOW_CPU="1")
    assert missing.returncode != 0 and "no /nowhere/tuned.json: pick the settings first" in missing.stderr
    fense = job_script(scratch, STAGE="fense", DECODE_OUT="/run/style_prior_clotho_first10", FENSE_DIR="/models/fense")
    assert "FENSE of the results in: /run/style_prior_clotho_first10  models: /models/fense" in fense.stdout
    assert f"FENSE of the results in: {scratch}/runs/{RUN}/style_prior  models:" in job_script(scratch, STAGE="fense").stdout
    tune = job_script(scratch, STAGE="decode", TARGETS="clotho", PRIORS="none lm", PUSH="0 -1 -2", EOS_BIAS="-1")
    assert "targets: clotho  priors: none lm  a: 0.3  b: 0.3 0.6  alpha: 0.1  eos bias: -1  push: 0 -1 -2" in tune.stdout


def test_out_tag_gives_a_clotho_job_its_own_results_folder(scratch):
    run = f"{scratch}/runs/{RUN}"
    for job, extra, folder in (("clotho-confirm", {}, "style_prior_clotho_first10_a100"),
                               ("clotho-fense", {"SPLIT": "val"}, "style_prior_clotho_first10_val_a100"),
                               ("clotho-tune", {}, "style_prior_clotho_first10_val_a100"),
                               ("clotho-decode", {}, "style_prior_clotho_first10_a100")):
        got = settings(submit(job, scratch, RUN=RUN, VARIANT="first10", OUT_TAG="a100", **extra))
        assert got["DECODE_OUT"] == f"{run}/{folder}", job
    got = settings(submit("clotho-confirm", scratch, RUN=RUN, VARIANT="first10", OUT_TAG=""))
    assert got["DECODE_OUT"] == f"{run}/style_prior_clotho_first10"
    # Only the clotho jobs take it; a plain decode job keeps its own folder.
    assert "DECODE_OUT" not in settings(submit("decode", scratch, RUN=RUN, OUT_TAG="a100"))
    for bad in ("a/b", "a b", "../x"):
        result = submit("clotho-confirm", scratch, RUN=RUN, VARIANT="first10", OUT_TAG=bad)
        assert result.returncode != 0 and "OUT_TAG takes letters, digits" in result.stderr


# ---------- aac-metrics, on CPU ----------

def test_clotho_aac_job_runs_on_cpu_with_its_own_script(scratch):
    run = f"{scratch}/runs/{RUN}"
    result = submit("clotho-aac", scratch, RUN=RUN, VARIANT="first10", OUT_TAG="a100", RECAP_GPU="h100")
    assert settings(result) == {
        "STAGE": "aac", "RUN_DIR": run, "DATASET": "clotho", "HOME_CHECK": "val:data/paper_split/val.csv:val",
        "EVAL_SETS": f"evaluation:{scratch}/clotho/test.csv:test",
        "DATASET_FEAT_DIR": f"{scratch}/features_beats_clotho_first10",
        "DECODE_OUT": f"{run}/style_prior_clotho_first10_a100", "AAC_ENV": "aacm",
        "TUNED": f"{scratch}/style_prior/clotho_tuned_first10.json"}
    command = result.stdout.splitlines()[0]
    assert "--gres" not in command and "--mem=32G" in command and "--cpus-per-task=8" in command
    assert "--time=03:00:00" in command and command.endswith(" style_prior/phoenix_aac.sbatch")
    got = settings(submit("clotho-aac", scratch, RUN=RUN, VARIANT="first10", AAC_ENV="aac2", TUNED="/t.json"))
    assert (got["AAC_ENV"], got["TUNED"]) == ("aac2", "/t.json")


def test_clotho_aac_on_validation_has_no_picks_and_asks_for_more_time(scratch):
    result = submit("clotho-aac", scratch, RUN=RUN, VARIANT="first10", SPLIT="val", TUNED="/t.json")
    got = settings(result)
    assert got["DECODE_OUT"].endswith("/style_prior_clotho_first10_val") and "TUNED" not in got
    assert "give --time=08:00:00" in result.stdout
    longer = submit("clotho-aac", scratch, "--time=08:00:00", RUN=RUN, VARIANT="first10", SPLIT="val")
    assert "give --time" not in longer.stdout


def test_clotho_aac_needs_something_decoded(scratch):
    clotho_files(scratch, "test")
    result = submit("clotho-aac", scratch, RUN=RUN, VARIANT="first10", DRY_RUN=0)
    assert result.returncode != 0 and "nothing is decoded there yet" in result.stderr


def test_other_jobs_do_not_get_the_aac_settings(scratch):
    got = settings(submit("clotho-fense", scratch, RUN=RUN, VARIANT="first10", AAC_ENV="aac2"))
    assert "AAC_ENV" not in got and got["STAGE"] == "fense"
    command = submit("clotho-confirm", scratch, RUN=RUN, VARIANT="first10").stdout.splitlines()[0]
    assert "--gres=gpu:a100:1" in command and command.endswith("phoenix_style_prior.sbatch")


def test_job_script_aac_says_what_it_will_do(scratch):
    result = subprocess.run(["bash", "style_prior/phoenix_aac.sbatch"], capture_output=True, text=True, cwd=REPO_ROOT,
                            env=dict(os.environ, DECODE_OUT="/run/style_prior_clotho_first10_a100", TUNED="/t.json",
                                     DRY_RUN="1"))
    assert result.returncode == 0, result.stderr
    assert "results: /run/style_prior_clotho_first10_a100" in result.stdout and "picks: /t.json" in result.stdout
    assert "environments: aacm (aac-metrics), audio (the captioner)" in result.stdout
    missing = subprocess.run(["bash", "style_prior/phoenix_aac.sbatch"], capture_output=True, text=True, cwd=REPO_ROOT,
                             env={k: v for k, v in os.environ.items() if k != "DECODE_OUT"})
    assert missing.returncode != 0 and "set DECODE_OUT" in missing.stderr


def test_enclap_features_job(scratch):
    result = submit("enclap-features", scratch)
    assert settings(result) == {
        "STAGE": "features", "SCRATCH_RECAP": str(scratch), "ENCLAP_ROOT": f"{scratch}/enclap",
        "FEATURES": f"{scratch}/enclap/features"}
    command = result.stdout.splitlines()[0]
    assert command.startswith("sbatch --account=acct --qos=inferno --gres=gpu:a100:1 ")
    assert "--time=02:00:00" in command and command.endswith(" style_prior/phoenix_enclap.sbatch")


def test_enclap_repro_job(scratch):
    result = submit("enclap-repro", scratch, CHECKPOINT="clotho", RUN=RUN)
    got = settings(result)
    assert (got["STAGE"], got["CHECKPOINT"], got["FEATURES"]) == ("repro", "clotho", f"{scratch}/enclap/features")
    assert "RUN_DIR" not in got and "--time=01:00:00" in result.stdout.splitlines()[0]


def test_enclap_jobs_refuse(scratch):
    assert "set CHECKPOINT" in submit("enclap-repro", scratch).stderr
    assert "set CHECKPOINT" in submit("enclap-repro", scratch, CHECKPOINT="both").stderr
    assert "does not apply" in submit("enclap-features", scratch, CHECKPOINT="clotho").stderr
    for gpu in ("h200", "h100", "l40s"):
        result = submit("enclap-features", scratch, RECAP_GPU=gpu)
        assert result.returncode != 0 and "torch 1.13" in result.stderr
    assert submit("enclap-features", scratch, RECAP_GPU="v100").returncode == 0


def test_enclap_decode_job(scratch):
    result = submit("enclap-decode", scratch, CHECKPOINT="audiocaps", RECAP_GPU="h200")
    got = settings(result)
    assert (got["STAGE"], got["CHECKPOINT"], got["DATASET"]) == ("decode", "audiocaps", "clotho")
    assert got["EVAL_SETS"] == f"evaluation:{scratch}/clotho/test.csv:test"
    assert got["DECODE_OUT"] == f"{scratch}/enclap/audiocaps/style_prior_clotho"
    command = result.stdout.splitlines()[0]
    assert "--gres=gpu:h200:1" in command and "--time=01:00:00" in command      # the audio environment: any card
    got = settings(submit("enclap-decode", scratch, CHECKPOINT="clotho", SPLIT="val", OUT_TAG="a100"))
    assert (got["DATASET"], got["EVAL_SETS"]) == ("audiocaps", "validation:data/val.csv:val")
    assert got["DECODE_OUT"] == f"{scratch}/enclap/clotho/style_prior_audiocaps_val_a100"


def test_enclap_decode_refuses(scratch):
    assert "set CHECKPOINT" in submit("enclap-decode", scratch).stderr
    assert "SPLIT is val or test" in submit("enclap-decode", scratch, CHECKPOINT="clotho", SPLIT="train").stderr
    assert "OUT_TAG" in submit("enclap-decode", scratch, CHECKPOINT="clotho", OUT_TAG="a/b").stderr
    env_dry = {k: v for k, v in os.environ.items() if k not in CLEARED}
    env_dry.update(SCRATCH_RECAP=str(scratch), RECAP_ACCOUNT="acct", CHECKPOINT="clotho")
    result = subprocess.run(["bash", str(SUBMIT), "enclap-decode"], env=env_dry, capture_output=True, text=True)
    assert result.returncode != 0 and "enclap-repro first" in result.stderr     # no gate yet


def test_enclap_lms_tune_confirm_jobs(scratch):
    got = settings(submit("enclap-lms", scratch))
    assert (got["STAGE"], got["LM_ROOT"], got["LM_EPOCHS"]) == ("lms", f"{scratch}/enclap/lms", "3")
    assert "does not apply" in submit("enclap-lms", scratch, CHECKPOINT="clotho").stderr
    result = submit("enclap-tune", scratch, CHECKPOINT="audiocaps", SPLIT="test", A="9")
    got = settings(result)
    assert (got["STAGE"], got["TARGETS"], got["PRIOR_LM"], got["PRIORS"]) == ("decode", "clotho", "audiocaps", "none lm")
    assert (got["A"], got["B"], got["PUSH"], got["EOS_BIAS"]) == ("0.3 0.6 0.9", "0.3 0.6 0.9 1.2", "2 1 0 -1 -2 -3",
                                                                   "2 1 -1 -2 -3 -4")
    assert got["EVAL_SETS"] == f"validation:{scratch}/clotho/val.csv:val"      # always validation
    assert got["DECODE_OUT"] == f"{scratch}/enclap/audiocaps/style_prior_clotho_val"
    assert "--time=16:00:00" in result.stdout.splitlines()[0]
    wider = settings(submit("enclap-tune", scratch, CHECKPOINT="audiocaps", A_GRID="1.2", EOS_BIAS="3 4"))
    assert (wider["A"], wider["EOS_BIAS"]) == ("1.2", "3 4")
    got = settings(submit("enclap-confirm", scratch, CHECKPOINT="clotho"))
    assert (got["STAGE"], got["TUNED"]) == ("confirm", f"{scratch}/enclap/audiocaps_tuned_enclap-base.json")
    assert got["CONFIRM_ARGS"] == "--go 0.03 --stop 0.015 --fense_against plain"
    assert got["EVAL_SETS"] == "evaluation:data/test.csv:test"
    result = submit("enclap-aac", scratch, CHECKPOINT="clotho", SPLIT="val")
    assert "style_prior/phoenix_aac.sbatch" in result.stdout and "--gres" not in result.stdout.splitlines()[0]
    assert "TUNED" not in settings(result)
    assert settings(submit("enclap-fense", scratch, CHECKPOINT="clotho"))["STAGE"] == "fense"


def test_enclap_jobs_need_what_comes_before(scratch):
    env = {k: v for k, v in os.environ.items() if k not in CLEARED}
    env.update(SCRATCH_RECAP=str(scratch), RECAP_ACCOUNT="acct", CHECKPOINT="clotho")
    gate = scratch / "enclap" / "clotho" / "repro" / "gate.json"
    gate.parent.mkdir(parents=True)
    gate.write_text("{}")
    run = lambda job: subprocess.run(["bash", str(SUBMIT), job], env={**env, "DRY_RUN": "0"}, capture_output=True,
                                     text=True)
    assert "run style_prior/submit.sh enclap-lms first" in run("enclap-tune").stderr
    chained = subprocess.run(["bash", str(SUBMIT), "enclap-tune"], env={**env, "DRY_RUN": "1", "AFTER": "123"},
                             capture_output=True, text=True)
    assert chained.returncode == 0 and "--dependency=afterok:123" in chained.stdout
    assert "pick the settings first" in run("enclap-confirm").stderr
    assert "nothing is decoded there yet" in run("enclap-fense").stderr



def test_enclap_large(scratch):
    got = settings(submit("enclap-repro", scratch, CHECKPOINT="clotho", SIZE="large"))
    assert (got["STAGE"], got["SIZE"]) == ("repro", "large")
    got = settings(submit("enclap-tune", scratch, CHECKPOINT="audiocaps", SIZE="large"))
    assert got["DECODE_OUT"] == f"{scratch}/enclap/audiocaps-large/style_prior_clotho_val" and got["SIZE"] == "large"
    got = settings(submit("enclap-confirm", scratch, CHECKPOINT="clotho", SIZE="large"))
    assert got["TUNED"] == f"{scratch}/enclap/audiocaps_tuned_enclap-large.json"
    assert got["DECODE_OUT"] == f"{scratch}/enclap/clotho-large/style_prior_audiocaps"
    base = settings(submit("enclap-confirm", scratch, CHECKPOINT="clotho"))
    assert base["DECODE_OUT"] == f"{scratch}/enclap/clotho/style_prior_audiocaps" and base["SIZE"] == "base"
    assert "SIZE is base or large" in submit("enclap-tune", scratch, CHECKPOINT="clotho", SIZE="xl").stderr
