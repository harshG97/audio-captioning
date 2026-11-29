"""demo.check_against_run: passes when the demo's path matches the runs, and
says what differs when it does not."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from demo import check_against_run as check
from demo.tests.conftest import CLIPS, write_wavs

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def run_check(world, *extra, runs=("xattn", "prefix"), audio=None):
    check.main(["--run", *[str(world[r]) for r in runs], "--audio_dir", str(audio or world["audio"]),
                "--beats_checkpoint", world["beats"], "--device", "cpu", *extra])


def test_passes_on_the_runs_own_audio(world, clean_env, capsys):
    run_check(world)
    out = capsys.readouterr().out
    assert "PASSED" in out and "FAIL" not in out
    assert f"clips: {len(CLIPS)} of the {len(CLIPS)} test clips" in out
    assert f"ok    features: {len(CLIPS)} of {len(CLIPS)} clips the same" in out
    assert out.count("ok    labels") == 1                        # the two runs share one labels file
    for run in ("xattn", "prefix"):
        for penalty in ("0", "1"):
            assert f"ok    captions, {world[run].name}, penalty {penalty}: {len(CLIPS)} of {len(CLIPS)}" in out
    assert "s per window" in out


def test_other_audio_under_the_same_names_fails_and_shows_examples(world, tmp_path, clean_env, capsys):
    other = tmp_path / "audio"
    write_wavs(other, seed=99)
    with pytest.raises(SystemExit, match="FAILED: features"):
        run_check(world, audio=other)
    out = capsys.readouterr().out
    assert "FAIL  features: 0 of" in out and "PASSED" not in out
    assert "run:  " in out and "demo: " in out                  # a few differing captions are printed


def test_a_small_change_in_how_audio_is_read_is_caught(world, tmp_path, clean_env, capsys):
    """Quieter by a quarter: still plausible audio, and exactly the kind of
    silent mismatch this check exists for."""
    quiet = tmp_path / "audio"
    quiet.mkdir()
    for clip in CLIPS:
        data, sr = sf.read(world["audio"] / f"{clip}.wav")
        sf.write(quiet / f"{clip}.wav", 0.75 * data, sr)
    with pytest.raises(SystemExit, match="FAILED: features"):
        run_check(world, audio=quiet, runs=("xattn",), *["--penalties", "0"])
    assert "FAIL  features" in capsys.readouterr().out


def test_sample_size_and_named_clips(world, clean_env, capsys):
    run_check(world, "--n", "3", "--clips", "fff_20", "--penalties", "0", runs=("xattn",))
    out = capsys.readouterr().out
    assert "clips: 3 of the 6" in out and "3 of 3 clips the same" in out
    with pytest.raises(SystemExit, match="no audio or no stored caption for: zzz_0"):
        run_check(world, "--clips", "zzz_0")


def test_clips_without_audio_are_left_out(world, tmp_path, clean_env, capsys):
    part = tmp_path / "audio"
    part.mkdir()
    for clip in list(CLIPS)[:2]:
        shutil.copy(world["audio"] / f"{clip}.wav", part)
    run_check(world, "--penalties", "0", runs=("xattn",), audio=part)
    assert "clips: 2 of the 2 test clips with audio" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="none of the 6 test clips has a wav file"):
        run_check(world, audio=tmp_path)


def test_a_missing_penalty_file_is_noted_not_failed(world, clean_env, capsys):
    run_check(world, "--penalties", "0", "2", runs=("xattn",))
    out = capsys.readouterr().out
    assert "preds_test_lp2.json not found, so penalty 2 cannot be checked" in out and "PASSED" in out


def copy_world_feats(world, tmp_path, encoder_line):
    """A copy of a run that points at a copy of the features folder."""
    feats = tmp_path / "features_copy"
    shutil.copytree(world["feats"], feats)
    (feats / "encoder.txt").write_text(encoder_line + "\n")
    run = tmp_path / "run"
    shutil.copytree(world["xattn"], run)
    settings = (run / "settings.txt").read_text().replace(str(world["feats"]), str(feats))
    (run / "settings.txt").write_text(settings)
    return run


@pytest.mark.parametrize("encoder_line, message", [
    ("beats some_other_checkpoint.pt pool=4", "was made with some_other_checkpoint.pt"),
    ("beats tiny_beats.pt pool=4 layers=1,2", "several BEATs layers"),
    ("clap something", "cannot read"),
])
def test_features_made_another_way_are_refused(world, tmp_path, clean_env, encoder_line, message):
    run = copy_world_feats(world, tmp_path, encoder_line)
    with pytest.raises(SystemExit, match=message):
        check.main(["--run", str(run), "--audio_dir", str(world["audio"]), "--beats_checkpoint", world["beats"],
                    "--device", "cpu"])


def test_another_pooling_is_read_from_the_features_folder_and_then_fails_the_comparison(world, tmp_path, clean_env):
    run = copy_world_feats(world, tmp_path, "beats tiny_beats.pt pool=2")
    with pytest.raises(SystemExit, match="FAILED: features"):
        check.main(["--run", str(run), "--audio_dir", str(world["audio"]), "--beats_checkpoint", world["beats"],
                    "--device", "cpu", "--penalties"])


def test_folders_left_in_the_environment_are_not_used(world, tmp_path, monkeypatch, capsys):
    other = tmp_path / "features_other"
    shutil.copytree(world["feats"], other)
    with __import__("h5py").File(other / "audiocaps_test.hdf5", "a") as f:
        for clip in f:
            f[clip][...] = 0.0
    for name in ("FEAT_DIR", "CACHE_DIR", "LABELS_DIR"):
        monkeypatch.setenv(name, str(other))
    run_check(world, "--penalties", "0", runs=("xattn",))
    assert f"features: {world['feats']}" in capsys.readouterr().out


def test_helpers():
    a = np.ones((4, 3), dtype=np.float32)
    assert check.relative_difference(a, a) == 0.0
    assert check.relative_difference(a * 1.01, a) == pytest.approx(0.01, rel=1e-3)
    assert check.relative_difference(a[:2], a) == float("inf")
    assert check.same_labels([["speech", 0.9], ["dog", 0.2]], [["speech", 0.9004], ["dog", 0.2], ["rain", 0.1]])
    assert not check.same_labels([["dog", 0.9], ["speech", 0.2]], [["speech", 0.9], ["dog", 0.2]])
    assert not check.same_labels([["speech", 0.8]], [["speech", 0.9]])
    assert not check.same_labels([["speech", 0.9]], [])
    assert check.own_captions("run", "test", "0") == Path("run/preds_test.json")
    assert check.own_captions("run", "test", "0.0") == Path("run/preds_test.json")
    assert check.own_captions("run", "test", "1") == Path("run/decode/preds_test_lp1.json")
    assert check.own_captions("run", "val", "0.5") == Path("run/decode/preds_val_lp0.5.json")


# ---------- the job script ----------

def job(world, **env_vars):
    env = {k: v for k, v in os.environ.items()
           if k not in ("RUNS", "AUDIO_DIR", "BEATS_CKPT", "CLIPS", "N", "PENALTIES", "PROJ", "DRY_RUN")}
    env.update(DRY_RUN="1", SCRATCH_RECAP=str(world["scratch"]), FEAT_DIR="/left/over/features")
    env.update({k: str(v) for k, v in env_vars.items()})
    return subprocess.run(["bash", str(REPO_ROOT / "demo" / "phoenix_check.sbatch")], env=env,
                          capture_output=True, text=True, cwd=REPO_ROOT)


def test_job_script_says_what_it_will_check(world):
    result = job(world, RUNS=f"{world['xattn'].name} {world['prefix']}/", AUDIO_DIR=world["audio"],
                 BEATS_CKPT=world["beats"])
    assert result.returncode == 0, result.stderr
    assert f"runs: {world['xattn']} {world['prefix']}" in result.stdout
    assert "clips: 50, always including: dxow2DcTrwk_70 9dLLsZVRSZI_110 0ury8KHQdL4_480  penalties: 0 1" in result.stdout
    assert "/left/over" not in result.stdout
    none = job(world, RUNS=world["xattn"].name, AUDIO_DIR=world["audio"], BEATS_CKPT=world["beats"], CLIPS="", N=5)
    assert "clips: 5, always including: none" in none.stdout


@pytest.mark.parametrize("env_vars, message", [
    ({"AUDIO_DIR": "/tmp"}, "set BEATS_CKPT"),
    ({"AUDIO_DIR": "/tmp", "BEATS_CKPT": "/nowhere/beats.pt", "RUNS": "no_such_run"}, "not a finished run"),
    ({"AUDIO_DIR": "/nowhere", "BEATS_CKPT": "/nowhere/beats.pt"}, "no audio folder"),
    ({"AUDIO_DIR": "/tmp", "BEATS_CKPT": "/nowhere/beats.pt"}, "no BEATs checkpoint"),
])
def test_job_script_refuses(world, env_vars, message):
    if "RUNS" not in env_vars:
        env_vars = {"RUNS": world["xattn"].name, **env_vars}
    result = job(world, **env_vars)
    assert result.returncode != 0 and message in result.stderr


def test_job_script_runs_the_check(world):
    result = job(world, DRY_RUN="0", SKIP_CONDA="1", ALLOW_CPU="1", RUNS=world["xattn"].name,
                 AUDIO_DIR=world["audio"], BEATS_CKPT=world["beats"], CLIPS="fff_20", N=3, PENALTIES="0")
    assert result.returncode == 0, result.stderr[-2000:]
    assert "PASSED" in result.stdout and "3 of 3 clips the same" in result.stdout
    bad = job(world, DRY_RUN="0", SKIP_CONDA="1", ALLOW_CPU="1", RUNS=world["xattn"].name,
              AUDIO_DIR=world["audio"], BEATS_CKPT=world["beats"], CLIPS="not_a_clip_0", N=3, PENALTIES="0")
    assert bad.returncode != 0 and "no audio or no stored caption" in bad.stderr
