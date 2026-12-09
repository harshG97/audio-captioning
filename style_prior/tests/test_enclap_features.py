"""style_prior/enclap_features.py: EnCLAP's inputs, their test CSV pointed at them, and the gate.

The encoders are stood in for by a fake (EnCodec and CLAP are not installed here); everything
around them runs as on PACE.
"""
import ast
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from style_prior import enclap_features as ef

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SBATCH = REPO_ROOT / "style_prior" / "phoenix_enclap.sbatch"


def fake_encoder(frames=20, calls=None):
    def encode(audio):
        if calls is not None:
            calls.append(audio)
        seed = sum(Path(audio).name.encode())
        rng = np.random.default_rng(seed)
        return (rng.integers(0, 1024, size=(frames, 16)).astype(np.int64),
                rng.standard_normal(512).astype(np.float32))
    return encode


@pytest.fixture
def audiocaps(tmp_path):
    audio = tmp_path / "ac_audio"
    audio.mkdir()
    rows = []
    for ytid, start in (("abc", 30), ("a_b", 0), ("zz9", 120)):
        (audio / f"{ytid}_{start}.wav").write_bytes(b"x")
        rows += [{"audiocap_id": i, "youtube_id": ytid, "start_time": start, "caption": f"cap {i}"} for i in range(5)]
    rows.append({"audiocap_id": 99, "youtube_id": None, "start_time": None, "caption": "no clip"})
    csv = tmp_path / "test.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    return csv, audio


@pytest.fixture
def clotho(tmp_path):
    audio = tmp_path / "evaluation"
    audio.mkdir()
    rows = []
    for name in ("Santa Motor.wav", "rain, light.wav"):
        (audio / name).write_bytes(b"x")
        rows += [{"file_name": name, "caption": f"c {i}."} for i in range(5)]
    csv = tmp_path / "clotho_test.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    return csv, audio


# ---------- the clips ----------

def test_clips_audiocaps_one_per_clip_in_order(audiocaps):
    csv, audio = audiocaps
    got = ef.clips(csv, "audiocaps", audio)
    assert [i for i, _ in got] == ["abc_30", "a_b_0", "zz9_120"]
    assert got[1][1] == os.path.join(str(audio), "a_b_0.wav")


def test_clips_clotho_by_file_name(clotho):
    csv, audio = clotho
    assert ef.clips(csv, "clotho", audio) == [("Santa Motor", os.path.join(str(audio), "Santa Motor.wav")),
                                              ("rain, light", os.path.join(str(audio), "rain, light.wav"))]


def test_clips_stop_on_missing_audio(audiocaps):
    csv, audio = audiocaps
    (audio / "zz9_120.wav").unlink()
    with pytest.raises(SystemExit, match="1 of 3 clips"):
        ef.clips(csv, "audiocaps", audio)


def test_parse_set():
    assert ef.parse_set("clotho:val:a.csv:/x") == ("clotho", "val", "a.csv", "/x")
    for bad in ("clotho:train:a.csv:/x", "esc:val:a.csv:/x", "clotho:val:a.csv"):
        with pytest.raises(SystemExit):
            ef.parse_set(bad)


# ---------- the files ----------

def test_make_set_writes_their_layout_and_continues(tmp_path, audiocaps):
    csv, audio = audiocaps
    out = tmp_path / "features"
    calls = []
    counts = ef.make_set(out, "audiocaps", "test", ef.clips(csv, "audiocaps", audio), fake_encoder(calls=calls))
    assert counts == {"clips": 3, "made": 3}
    codes = np.load(out / "audiocaps" / "encodec" / "test" / "a_b_0.npy")
    assert codes.shape == (20, 16) and codes.dtype == np.int64
    assert np.load(out / "audiocaps" / "clap" / "test" / "a_b_0.npy").shape == (512,)
    listed = pd.read_csv(out / "audiocaps" / "clips_test.csv")
    assert listed["access_id"].tolist() == ["abc_30", "a_b_0", "zz9_120"] and set(listed["frames"]) == {20}
    assert not list(out.rglob("*.part"))
    # again: nothing encoded, the same files
    before = {p: p.read_bytes() for p in out.rglob("*.npy")}
    calls.clear()
    counts = ef.make_set(out, "audiocaps", "test", ef.clips(csv, "audiocaps", audio), fake_encoder(calls=calls))
    assert counts == {"clips": 3, "made": 0} and calls == []
    assert {p: p.read_bytes() for p in out.rglob("*.npy")} == before


def test_make_set_makes_only_what_is_missing(tmp_path, audiocaps):
    csv, audio = audiocaps
    out = tmp_path / "features"
    clip_list = ef.clips(csv, "audiocaps", audio)
    ef.make_set(out, "audiocaps", "test", clip_list, fake_encoder())
    (out / "audiocaps" / "clap" / "test" / "abc_30.npy").unlink()
    calls = []
    assert ef.make_set(out, "audiocaps", "test", clip_list, fake_encoder(calls=calls))["made"] == 1
    assert [Path(c).name for c in calls] == ["abc_30.wav"]


@pytest.mark.parametrize("codes, embedding, message", [
    (np.zeros((20, 8), np.int64), np.zeros(512, np.float32), "frames x 16"),
    (np.zeros((20, 16), np.int32), np.zeros(512, np.float32), "int64"),
    (np.zeros((0, 16), np.int64), np.zeros(512, np.float32), "frames x 16"),
    (np.full((20, 16), 1024, np.int64), np.zeros(512, np.float32), "outside"),
    (np.full((20, 16), -1, np.int64), np.zeros(512, np.float32), "outside"),
    (np.zeros((20, 16), np.int64), np.zeros(768, np.float32), "512"),
    (np.zeros((20, 16), np.int64), np.zeros(512, np.float64), "float32"),
    (np.zeros((20, 16), np.int64), np.full(512, np.nan, np.float32), "finite"),
])
def test_make_set_refuses_what_enclap_does_not_read(tmp_path, audiocaps, codes, embedding, message):
    csv, audio = audiocaps
    out = tmp_path / "features"
    with pytest.raises(SystemExit, match=message):
        ef.make_set(out, "audiocaps", "test", ef.clips(csv, "audiocaps", audio), lambda a: (codes, embedding))
    assert not list(out.rglob("*.npy"))


def test_make_set_checks_files_made_before(tmp_path, audiocaps):
    csv, audio = audiocaps
    out = tmp_path / "features"
    clip_list = ef.clips(csv, "audiocaps", audio)
    ef.make_set(out, "audiocaps", "test", clip_list, fake_encoder())
    np.save(out / "audiocaps" / "encodec" / "test" / "zz9_120.npy", np.zeros((20, 16), np.int32))
    with pytest.raises(SystemExit, match="int64"):
        ef.make_set(out, "audiocaps", "test", clip_list, fake_encoder())


def test_save_leaves_no_file_when_cut_off(tmp_path, monkeypatch):
    def broken(f, array):
        f.write(b"half")
        raise KeyboardInterrupt
    monkeypatch.setattr(ef.np, "save", broken)
    with pytest.raises(KeyboardInterrupt):
        ef.save(tmp_path / "a" / "x.npy", np.zeros(3))
    assert not (tmp_path / "a" / "x.npy").exists()


def test_guard_record(tmp_path):
    out = tmp_path / "features"
    now = {"torch": "1.13.1", "clap_sha256": "abc", "seed": "0"}
    ef.guard_record(out, now)
    assert ef.read_record(out / "features.txt") == now
    ef.guard_record(out, dict(now))                      # the same: fine
    with pytest.raises(SystemExit, match="another way"):
        ef.guard_record(out, {**now, "clap_sha256": "def"})
    with pytest.raises(SystemExit, match="another way"):
        ef.guard_record(out, {**now, "torch": "2.0"})


def test_features_command(tmp_path, audiocaps, clotho, monkeypatch):
    ac_csv, ac_audio = audiocaps
    cl_csv, cl_audio = clotho
    clap = tmp_path / "clap.pt"
    clap.write_bytes(b"clap weights")
    monkeypatch.setitem(ef.SHA256, "clap", hashlib.sha256(b"clap weights").hexdigest())
    monkeypatch.setattr(ef, "record", lambda ckpt, repo: {"clap_sha256": ef.sha256(ckpt), "seed": "0"})
    monkeypatch.setattr(ef, "make_encoder", lambda ckpt, device: fake_encoder())
    out = tmp_path / "features"
    args = ["features", "--out", str(out), "--clap_ckpt", str(clap), "--enclap_dir", str(tmp_path),
            "--device", "cpu", "--set", f"audiocaps:test:{ac_csv}:{ac_audio}", "--set", f"clotho:test:{cl_csv}:{cl_audio}"]
    assert ef.main(args) == 0
    assert (out / "clotho" / "encodec" / "test" / "rain, light.npy").is_file()
    assert (out / "features.txt").is_file()
    with pytest.raises(SystemExit, match="once"):
        ef.main(args + ["--set", f"clotho:test:{cl_csv}:{cl_audio}"])


def test_features_command_checks_everything_before_any_work(tmp_path, audiocaps, clotho, monkeypatch):
    ac_csv, ac_audio = audiocaps
    cl_csv, cl_audio = clotho
    clap = tmp_path / "clap.pt"
    clap.write_bytes(b"clap weights")
    monkeypatch.setitem(ef.SHA256, "clap", hashlib.sha256(b"clap weights").hexdigest())
    monkeypatch.setattr(ef, "record", lambda ckpt, repo: {"seed": "0"})
    monkeypatch.setattr(ef, "make_encoder", lambda ckpt, device: fake_encoder())
    (cl_audio / "Santa Motor.wav").unlink()
    out = tmp_path / "features"
    with pytest.raises(SystemExit, match="no audio"):
        ef.main(["features", "--out", str(out), "--clap_ckpt", str(clap), "--enclap_dir", str(tmp_path), "--device",
                 "cpu", "--set", f"audiocaps:test:{ac_csv}:{ac_audio}", "--set", f"clotho:test:{cl_csv}:{cl_audio}"])
    assert not out.exists()


def test_features_command_refuses_another_clap(tmp_path, audiocaps):
    ac_csv, ac_audio = audiocaps
    clap = tmp_path / "clap.pt"
    clap.write_bytes(b"some other weights")
    with pytest.raises(SystemExit, match="not the CLAP checkpoint"):
        ef.main(["features", "--out", str(tmp_path / "f"), "--clap_ckpt", str(clap), "--enclap_dir", str(tmp_path),
                 "--device", "cpu", "--set", f"audiocaps:test:{ac_csv}:{ac_audio}"])


# ---------- their test CSV ----------

def their_csv(path, names):
    rows = [{"file_path": n, **{c: f"{n} {c}" for c in ef.CAPTIONS}} for n in names]
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


@pytest.fixture
def made(tmp_path, audiocaps, clotho):
    out = tmp_path / "features"
    ac_csv, ac_audio = audiocaps
    cl_csv, cl_audio = clotho
    ef.make_set(out, "audiocaps", "test", ef.clips(ac_csv, "audiocaps", ac_audio), fake_encoder())
    ef.make_set(out, "clotho", "test", ef.clips(cl_csv, "clotho", cl_audio), fake_encoder())
    return out


def test_gate_csv_audiocaps(tmp_path, made):
    theirs = their_csv(tmp_path / "theirs.csv", ["test/Yzz9.npy", "test/Ya_b.npy"])
    out = tmp_path / "repro" / "test_ours.csv"
    assert ef.gate_csv(theirs, "audiocaps", made, out) == {"clips": 2, "split": "test"}
    got = pd.read_csv(out)
    assert got["file_path"].tolist() == ["test/zz9_120.npy", "test/a_b_0.npy"]
    assert got["caption_3"].tolist() == ["test/Yzz9.npy caption_3", "test/Ya_b.npy caption_3"]
    for p in got["file_path"]:                                  # what their evaluate.py opens
        assert (made / "audiocaps" / "encodec" / p).is_file() and (made / "audiocaps" / "clap" / p).is_file()


def test_gate_csv_clotho(tmp_path, made):
    theirs = their_csv(tmp_path / "theirs.csv", ["test/rain, light.npy", "test/Santa Motor.npy"])
    out = tmp_path / "test_ours.csv"
    ef.gate_csv(theirs, "clotho", made, out)
    assert pd.read_csv(out)["file_path"].tolist() == ["test/rain, light.npy", "test/Santa Motor.npy"]


def test_gate_csv_needs_every_clip_of_theirs(tmp_path, made):
    theirs = their_csv(tmp_path / "theirs.csv", ["test/Yabc.npy", "test/Ynot_ours.npy"])
    with pytest.raises(SystemExit, match="1 of 2 clips are not among ours"):
        ef.gate_csv(theirs, "audiocaps", made, tmp_path / "o.csv")


def test_gate_csv_refuses_an_ambiguous_clip(tmp_path, made):
    listed = made / "audiocaps" / "clips_test.csv"
    df = pd.read_csv(listed)
    pd.concat([df, pd.DataFrame([{"access_id": "abc_40", "audio": "x", "frames": 20}])]).to_csv(listed, index=False)
    theirs = their_csv(tmp_path / "theirs.csv", ["test/Yabc.npy"])
    with pytest.raises(SystemExit, match="1 match two of ours"):
        ef.gate_csv(theirs, "audiocaps", made, tmp_path / "o.csv")


def test_gate_csv_refuses_the_same_clip_twice(tmp_path, made):
    theirs = their_csv(tmp_path / "theirs.csv", ["test/Yabc.npy", "test/Yabc.npy"])
    with pytest.raises(SystemExit, match="same clip"):
        ef.gate_csv(theirs, "audiocaps", made, tmp_path / "o.csv")


def test_gate_csv_needs_the_features(tmp_path, made):
    (made / "audiocaps" / "clap" / "test" / "abc_30.npy").unlink()
    theirs = their_csv(tmp_path / "theirs.csv", ["test/Yabc.npy"])
    with pytest.raises(SystemExit, match="no clap features"):
        ef.gate_csv(theirs, "audiocaps", made, tmp_path / "o.csv")
    with pytest.raises(SystemExit, match="make the clotho val features"):
        ef.gate_csv(their_csv(tmp_path / "v.csv", ["valid/x.npy"]), "clotho", made, tmp_path / "o.csv")


def test_gate_csv_refuses_other_csvs(tmp_path, made):
    bad = tmp_path / "bad.csv"
    pd.DataFrame([{"file_path": "test/Yabc.npy", "caption": "x"}]).to_csv(bad, index=False)
    with pytest.raises(SystemExit, match="caption_1"):
        ef.gate_csv(bad, "audiocaps", made, tmp_path / "o.csv")
    with pytest.raises(SystemExit, match="split"):
        ef.gate_csv(their_csv(tmp_path / "m.csv", ["test/Yabc.npy", "valid/Yzz9.npy"]), "audiocaps", made, tmp_path / "o")
    with pytest.raises(SystemExit, match="Y<youtube id>"):
        ef.gate_csv(their_csv(tmp_path / "n.csv", ["test/abc.npy"]), "audiocaps", made, tmp_path / "o")


# ---------- the gate ----------

LOG = """> Loading Model...
Load Checkpoint...
100%|##########| 957/957 [03:10<00:00,  5.02it/s]
> Evaluating predictions...
{'meteor': 0.2471, 'cider_d': 0.7712, 'spice': 0.1859, 'spider': 0.4785}
> Saved prediction at  /x/captions.csv
"""


def test_read_scores(tmp_path):
    log = tmp_path / "evaluate.log"
    log.write_text(LOG)
    assert ef.read_scores(log) == {"meteor": 0.2471, "cider_d": 0.7712, "spice": 0.1859, "spider": 0.4785}
    log.write_text(LOG + "{'meteor': 0.1, 'cider_d': 0.5}\n")          # the last one counts
    assert ef.read_scores(log)["cider_d"] == 0.5
    log.write_text(LOG.replace("cider_d", "cider"))
    with pytest.raises(SystemExit, match="no scores"):
        ef.read_scores(log)


@pytest.mark.parametrize("checkpoint, ours, passed", [
    ("audiocaps", 0.7712, True), ("audiocaps", 0.750, True), ("audiocaps", 0.810, True),
    ("audiocaps", 0.7499, False), ("audiocaps", 0.8101, False),
    ("clotho", 0.431, True), ("clotho", 0.4309, False), ("clotho", 0.4911, False)])
def test_verdict(checkpoint, ours, passed):
    assert ef.verdict(checkpoint, ours)["passed"] is passed


@pytest.mark.parametrize("checkpoint, ours, passed", [
    ("audiocaps", 0.773, True), ("audiocaps", 0.7729, False), ("audiocaps", 0.833, True),
    ("clotho", 0.396, True), ("clotho", 0.461, False), ("clotho", 0.3959, False)])
def test_verdict_large(checkpoint, ours, passed):
    assert ef.verdict(checkpoint, ours, "large")["passed"] is passed


DIGEST_A, DIGEST_B = "a" * 64, "b" * 64


@pytest.mark.parametrize("text", [
    f"{DIGEST_A}  checkpoints/audiocaps/large/pytorch_model.bin\n{DIGEST_B}  checkpoints/clotho/large/pytorch_model.bin\n",
    f"{DIGEST_B} *./checkpoints/clotho/large/pytorch_model.bin\n{DIGEST_A} *./checkpoints/audiocaps/large/pytorch_model.bin\n",
    f"checkpoints/audiocaps/large/pytorch_model.bin {DIGEST_A.upper()}\n",
])
def test_large_weights_are_checked_against_checksums(tmp_path, text):
    path = tmp_path / "checksums.txt"
    path.write_text(text + f"{DIGEST_B}  checkpoints/audiocaps/base/pytorch_model.bin\n")
    assert ef.expected_sha256("audiocaps", "large", path) == DIGEST_A
    assert ef.expected_sha256("audiocaps", "base", path) == ef.SHA256["audiocaps"]      # base: pinned here


def test_checksums_must_name_the_large_weights_once(tmp_path):
    path = tmp_path / "checksums.txt"
    path.write_text(f"{DIGEST_A}  checkpoints/clotho/large/pytorch_model.bin\n")
    with pytest.raises(SystemExit, match="0 sha256"):
        ef.expected_sha256("audiocaps", "large", path)
    path.write_text(f"{DIGEST_A}  a/audiocaps/large/pytorch_model.bin\n{DIGEST_B}  b/audiocaps/large/pytorch_model.bin\n")
    with pytest.raises(SystemExit, match="2 sha256"):
        ef.expected_sha256("audiocaps", "large", path)
    with pytest.raises(SystemExit, match="no checksums file"):
        ef.expected_sha256("audiocaps", "large", tmp_path / "none.txt")


def test_fixed_numbers():
    # From the plan (enclap-extension-plan.md) and the paper's Tables 1 and 2: changing them is changing the rule.
    assert ef.PUBLISHED == {("audiocaps", "base"): 0.780, ("clotho", "base"): 0.461,
                            ("audiocaps", "large"): 0.803, ("clotho", "large"): 0.426} and ef.TOLERANCE == 0.03
    assert ef.SHA256["clap"].startswith("fb171dd9") and ef.SHA256["audiocaps"].startswith("2b5d868f")
    assert ef.SHA256["clotho"].startswith("e8de649a")


@pytest.fixture
def repro(tmp_path, made, monkeypatch):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "pytorch_model.bin").write_bytes(b"weights")
    clap = tmp_path / "clap.pt"
    clap.write_bytes(b"clap")
    monkeypatch.setitem(ef.SHA256, "audiocaps", hashlib.sha256(b"weights").hexdigest())
    monkeypatch.setitem(ef.SHA256, "clap", hashlib.sha256(b"clap").hexdigest())
    (made / "features.txt").write_text("seed=0\n")
    test_csv = tmp_path / "test_ours.csv"
    ef.gate_csv(their_csv(tmp_path / "theirs.csv", ["test/Yabc.npy", "test/Yzz9.npy"]), "audiocaps", made, test_csv)
    captions = tmp_path / "captions.csv"
    pd.DataFrame({"file_path": pd.read_csv(test_csv)["file_path"], "prediction": ["A dog barks.", "Rain falls."]}
                 ).to_csv(captions, index=False)
    log = tmp_path / "evaluate.log"
    log.write_text(LOG)
    args = ["gate", "--checkpoint", "audiocaps", "--checkpoint_dir", str(ckpt), "--clap_ckpt", str(clap),
            "--test_csv", str(test_csv), "--captions", str(captions), "--log", str(log), "--features", str(made),
            "--enclap_dir", str(tmp_path), "--out", str(tmp_path / "gate.json")]
    return args, tmp_path


def test_gate_passes(repro):
    args, tmp = repro
    assert ef.main(args) == 0
    gate = json.loads((tmp / "gate.json").read_text())
    assert gate["passed"] and gate["ours"] == 0.7712 and gate["published"] == 0.78 and gate["clips"] == 2
    assert gate["checkpoint"] == "enclap-base-audiocaps" and gate["features_made_with"] == {"seed": "0"}


def test_gate_fails(repro):
    args, tmp = repro
    (tmp / "evaluate.log").write_text(LOG.replace("0.7712", "0.7012"))
    assert ef.main(args) == 1
    assert json.loads((tmp / "gate.json").read_text())["passed"] is False


def test_gate_refuses_other_weights(repro):
    args, tmp = repro
    (tmp / "ckpt" / "pytorch_model.bin").write_bytes(b"other weights")
    with pytest.raises(SystemExit, match="not the enclap-base-audiocaps checkpoint"):
        ef.main(args)
    assert not (tmp / "gate.json").exists()


def test_gate_needs_a_caption_per_clip(repro):
    args, tmp = repro
    captions = tmp / "captions.csv"
    df = pd.read_csv(captions)
    df.iloc[::-1].to_csv(captions, index=False)
    with pytest.raises(SystemExit, match="in its order"):
        ef.main(args)
    df.iloc[:1].to_csv(captions, index=False)
    with pytest.raises(SystemExit, match="in its order"):
        ef.main(args)
    df.assign(prediction=["A dog barks.", ""]).to_csv(captions, index=False)
    with pytest.raises(SystemExit, match="empty"):
        ef.main(args)
    df.rename(columns={"prediction": "caption"}).to_csv(captions, index=False)
    with pytest.raises(SystemExit, match="save_path"):
        ef.main(args)


# ---------- where it runs ----------

def test_runs_in_python_39_without_the_encoders():
    source = (REPO_ROOT / "style_prior" / "enclap_features.py").read_text()
    ast.parse(source, feature_version=(3, 9))
    ast.parse((REPO_ROOT / "data" / "access_id.py").read_text(), feature_version=(3, 9))
    code = ("import sys, style_prior.enclap_features; "
            "heavy = {'torch', 'encodec', 'laion_clap', 'librosa', 'torchaudio', 'transformers'} & set(sys.modules); "
            "sys.exit(f'imported {heavy}' if heavy else 0)")
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr + result.stdout


def sbatch(**env_vars):
    env = {k: v for k, v in os.environ.items()
           if k not in ("STAGE", "CHECKPOINT", "FEATURES", "ENCLAP_ROOT", "ENCLAP_DIR", "CKPT_DIR", "DATASET",
                        "DECODE_OUT", "EVAL_SETS", "CLAP_CKPT", "TARGETS", "PRIORS", "PRIOR_LM", "A", "B", "PUSH",
                        "EOS_BIAS", "TUNED", "LM_ROOT", "CONFIRM_ARGS", "SIZE", "CKPT_DIR")}
    env.update(DRY_RUN="1", **env_vars)
    return subprocess.run(["bash", str(SBATCH)], env=env, cwd=REPO_ROOT, capture_output=True, text=True)


def test_sbatch_dry_run(tmp_path):
    result = sbatch(STAGE="features", SCRATCH_RECAP=str(tmp_path))
    assert result.returncode == 0, result.stderr
    assert f"features: {tmp_path}/enclap/features" in result.stdout
    result = sbatch(STAGE="repro", CHECKPOINT="clotho", SCRATCH_RECAP=str(tmp_path))
    assert result.returncode == 0, result.stderr
    assert f"their test CSV: {tmp_path}/enclap/code/csv/clotho/test.csv" in result.stdout
    assert f"results: {tmp_path}/enclap/clotho/repro" in result.stdout
    assert sbatch(STAGE="repro", CHECKPOINT="both").returncode != 0
    assert sbatch(STAGE="repro").returncode != 0
    assert sbatch(STAGE="decode").returncode != 0


def test_sbatch_dry_run_decode(tmp_path):
    result = sbatch(STAGE="decode", CHECKPOINT="clotho", DATASET="audiocaps", DECODE_OUT=str(tmp_path / "out"),
                    EVAL_SETS="evaluation:data/test.csv:test", SCRATCH_RECAP=str(tmp_path))
    assert result.returncode == 0, result.stderr
    assert f"home check: {tmp_path}/enclap/clotho/repro" in result.stdout
    assert sbatch(STAGE="decode", CHECKPOINT="clotho", SCRATCH_RECAP=str(tmp_path)).returncode != 0


def test_sbatch_dry_run_lms_grid_confirm(tmp_path):
    result = sbatch(STAGE="lms", SCRATCH_RECAP=str(tmp_path))
    assert result.returncode == 0, result.stderr
    assert f"LMs: {tmp_path}/enclap/lms" in result.stdout
    common = dict(CHECKPOINT="clotho", DATASET="audiocaps", DECODE_OUT=str(tmp_path / "out"),
                  EVAL_SETS="validation:data/val.csv:val", SCRATCH_RECAP=str(tmp_path))
    result = sbatch(STAGE="decode", TARGETS="audiocaps", PRIORS="none lm", PRIOR_LM="clotho", A="0.3", B="0.3",
                    PUSH="0", EOS_BIAS="1", **common)
    assert result.returncode == 0, result.stderr
    assert "grid: targets audiocaps  priors none lm (prior LM clotho)" in result.stdout
    assert sbatch(STAGE="confirm", PRIOR_LM="clotho", **common).returncode != 0          # no TUNED
    result = sbatch(STAGE="confirm", PRIOR_LM="clotho", TUNED="t.json", **common)
    assert result.returncode == 0 and "picks: t.json" in result.stdout



def test_gate_of_a_large_checkpoint(repro):
    args, tmp = repro
    (tmp / "checksums.txt").write_text(f"{hashlib.sha256(b'weights').hexdigest()}  checkpoints/audiocaps/large/"
                                       "pytorch_model.bin\n")
    large = [*args, "--size", "large", "--checksums", str(tmp / "checksums.txt")]
    assert ef.main(large) == 1                                  # 0.7712 against 0.803: more than 0.03 below
    gate = json.loads((tmp / "gate.json").read_text())
    assert gate["checkpoint"] == "enclap-large-audiocaps" and gate["published"] == 0.803
    (tmp / "checksums.txt").write_text(f"{'0' * 64}  checkpoints/audiocaps/large/pytorch_model.bin\n")
    with pytest.raises(SystemExit, match="not the enclap-large-audiocaps checkpoint"):
        ef.main(large)



def test_sbatch_dry_run_large(tmp_path):
    result = sbatch(STAGE="repro", CHECKPOINT="clotho", SIZE="large", SCRATCH_RECAP=str(tmp_path))
    assert result.returncode == 0, result.stderr
    assert f"checkpoint: {tmp_path}/enclap/checkpoints/clotho/large" in result.stdout
    assert f"results: {tmp_path}/enclap/clotho-large/repro" in result.stdout
    result = sbatch(STAGE="decode", CHECKPOINT="audiocaps", SIZE="large", DATASET="clotho",
                    DECODE_OUT=str(tmp_path / "o"), EVAL_SETS="evaluation:data/test.csv:test", SCRATCH_RECAP=str(tmp_path))
    assert f"home check: {tmp_path}/enclap/audiocaps-large/repro" in result.stdout
    assert sbatch(STAGE="repro", CHECKPOINT="clotho", SIZE="xl").returncode != 0


def test_checksums_are_found_beside_the_checkpoints(tmp_path, monkeypatch):
    root = tmp_path / "enclap"
    folder = root / "checkpoints" / "clotho" / "large"
    folder.mkdir(parents=True)
    (root / "checksums.txt").write_text(f"{DIGEST_A}  checkpoints/clotho/large/pytorch_model.bin\n")
    assert ef.default_checksums(folder) == root / "checksums.txt"
    assert ef.expected_sha256("clotho", "large", ef.default_checksums(folder)) == DIGEST_A
    linked = tmp_path / "elsewhere"
    linked.symlink_to(root / "checkpoints")             # links are not followed: the file is where the path says
    assert ef.default_checksums(linked / "clotho" / "large") == tmp_path / "checksums.txt"
    monkeypatch.chdir(tmp_path)
    ef.default_checksums("ckpt")                                            # a short relative path does not crash
    assert ef.expected_sha256("clotho", "base", ef.default_checksums("x")) == ef.SHA256["clotho"]
