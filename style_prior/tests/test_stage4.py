"""Stage 4: a captioner trained on Clotho, decoded on AudioCaps.

The tiny world's run stands in for the Clotho captioner: its weights are
copied, and its settings point at a Clotho folder made by style_prior.clotho_run.
The main project's evaluate.py writes its own captions from that folder, as
the training job would.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from style_prior import clotho_run, confirm, decode, run_settings, train_style_lm, tune
from style_prior.tests.conftest import ENC_LEN, HIDDEN, TRAIN, evaluate_run

REPO = Path(__file__).resolve().parent.parent.parent
ENCODER = "beats BEATs_x.pt pool=4"
CLIPS = {
    "train": {f"dev {i}.wav": [c, c.replace("a ", "one ", 1)] for i, c in enumerate(TRAIN[:8])},
    "val": {"rain on roof.wav": ["rain falls on a roof.", "rain on a roof."],
            "bird, song.wav": ["birds chirp nearby.", "a bird sings."],
            "old door.wav": ["a door closes.", "an old door creaks."]},
    "test": {"engine idle.wav": ["an engine idles.", "a motor runs."],
             "cat 2.wav": ["a cat meows.", "a cat cries."]},
}
RECIPE = ("K=0\nCACHE_K=4\nCACHE_VARIANT=\nDATA_DIR=data/paper_split\nFEAT_DIR=/x/features_beats\n"
          "CACHE_DIR=/x/features_beats\nEPOCHS=100\nBATCH=32\nLR=5e-5\nPROMPT_DROPOUT=0.0\nPATIENCE=5\nSEED=2\n"
          "ENCODER_NAME=laion/clap-htsat-fused\nDECODER_NAME=gpt2-medium\nXATTN=7\nTRAIN_DECODER=0\n")


def write_split(data: Path, feats: Path, split: str, clips: dict, seed: int) -> None:
    pd.DataFrame([{"file_name": name, "caption": c} for name, refs in clips.items() for c in refs]
                 ).to_csv(data / f"{split}.csv", index=False)
    rng = np.random.default_rng(seed)
    with h5py.File(feats / f"clotho_{split}.hdf5", "w") as f:
        for name in clips:
            f.create_dataset(Path(name).stem, data=(3 * rng.standard_normal((ENC_LEN, HIDDEN))).astype(np.float32))


def make_clotho(root: Path, clips=CLIPS) -> dict:
    """Caption files as style_prior.clotho_captions writes them, first10 features, and the AudioCaps runs' folder."""
    data, feats, like = root / "clotho", root / "features_beats_clotho_first10", root / "features_beats"
    for folder in (data, feats, like):
        folder.mkdir(parents=True, exist_ok=True)
    for seed, (split, these) in enumerate(clips.items()):
        write_split(data, feats, split, these, seed)
    (feats / "features.txt").write_text(f"{ENCODER} variant=first10 dataset=clotho\n")
    (like / "encoder.txt").write_text(ENCODER + "\n")
    return {"data": data, "feats": feats, "like": like, "out": root / "clotho_run_first10"}


def build(paths: dict) -> dict:
    return clotho_run.build_inputs(str(paths["data"]), str(paths["feats"]), str(paths["like"]), str(paths["out"]))


@pytest.fixture(scope="module")
def stage4(world, style_lms, tmp_path_factory):
    """A Clotho captioner (the tiny run's weights, trained-on-Clotho settings), its Clotho LM, and AudioCaps features."""
    root = tmp_path_factory.mktemp("stage4")
    paths = make_clotho(root)
    build(paths)
    inputs = paths["out"]
    run = root / "runs" / "c_clotho_k0_tiny_s42"
    shutil.copytree(world["run"], run)
    for name in ("preds_val.json", "preds_test.json"):
        (run / name).unlink()
    (run / "settings.txt").write_text(RECIPE.replace("data/paper_split", str(inputs)).replace("/x/features_beats", str(inputs))
                                      .replace("SEED=2", "SEED=42"))
    for split in ("val", "test"):
        evaluate_run(run, inputs, inputs, split)      # the main project's evaluate.py, on the folder as laid out
    style = root / "style_prior"
    (style / "lms").mkdir(parents=True)
    (style / "lms" / "all").symlink_to(style_lms["all"])
    (root / "clotho.json").write_text(json.dumps(pd.read_csv(inputs / "train.csv")["caption"].tolist()))
    train_style_lm.main(["--captions", str(root / "clotho.json"), "--captioner", str(run), "--base_model", world["gpt2"],
                         "--output_dir", str(style / "lms" / "clotho"), "--epochs", "8", "--lr", "3e-3",
                         "--batch_size", "4", "--heldout", "0.2", "--device", "cpu"])
    ac = root / "features_beats_full"
    ac.mkdir()
    for split in ("val", "test"):
        shutil.copy(world["feats"] / f"audiocaps_{split}.hdf5", ac)
    (ac / "encoder.txt").write_text(ENCODER + "\n")
    return {**paths, "run": run, "root": root, "style": style, "ac": ac,
            "home": f"val:{inputs / 'val.csv'}:val", "lms": style / "lms"}


def decode_ac(stage4, world, run, out, *extra, split="val", name="validation", score=False):
    data = world["data"]
    decode.main(["--run", str(run), "--sets", f"{name}:{data / f'{split}.csv'}:{split}", "--dataset", "audiocaps",
                 "--dataset_feat_dir", str(stage4["ac"]), "--home_check", stage4["home"], "--output_dir", str(out),
                 "--device", "cpu", *([] if score else ["--no_score"]), *extra])
    return out


def copy(run: Path, tmp_path: Path, name: str = "run") -> Path:
    target = tmp_path / name
    shutil.copytree(run, target, ignore=shutil.ignore_patterns("style_prior_*"))
    return target


# ---------- the folder the training job reads ----------

def test_the_inputs_folder(stage4):
    out = stage4["out"]
    for split, clips in CLIPS.items():
        frame = pd.read_csv(out / f"{split}.csv")
        assert list(frame.columns) == ["access_id", "file_name", "caption"]
        assert list(dict.fromkeys(frame["access_id"])) == [Path(n).stem for n in clips]
        assert frame["caption"].tolist() == [c for refs in clips.values() for c in refs]
        link = out / f"audiocaps_{split}.hdf5"
        assert link.is_symlink() and link.resolve() == (stage4["feats"] / f"clotho_{split}.hdf5").resolve()
        assert json.loads((out / f"empty_{split}.json").read_text()) == {Path(n).stem: [] for n in clips}
    assert (out / "encoder.txt").read_text() == ENCODER + "\n"
    assert not (out / "clap.txt").exists()          # the AudioCaps runs' folder has none here
    assert (out / "dataset.txt").read_text().split()[:2] == ["clotho", "variant=first10"]
    assert run_settings.dataset_of(str(out)) == "clotho"
    assert run_settings.dataset_of(str(stage4["like"])) == "audiocaps"


def test_building_again_keeps_everything(tmp_path, capsys):
    paths = make_clotho(tmp_path)
    (paths["like"] / "clap.txt").write_text("laion/clap-htsat-fused\n")
    first = build(paths)
    assert set(first["files"].values()) == {"written"} and "clap.txt" in first["files"]
    assert first["clips"] == {"train": 8, "val": 3, "test": 2}
    again = build(paths)
    assert set(again["files"].values()) == {"kept"}
    clotho_run.main(["inputs", "--clotho_data", str(paths["data"]), "--features", str(paths["feats"]),
                     "--like", str(paths["like"]), "--output_dir", str(paths["out"])])
    printed = capsys.readouterr().out
    assert "kept" in printed and "clips: train 8, val 3, test 2  (variant first10)" in printed


def test_what_is_there_is_never_changed(tmp_path):
    paths = make_clotho(tmp_path)
    build(paths)
    frame = pd.read_csv(paths["data"] / "train.csv")
    frame.loc[0, "caption"] = "something else."
    frame.to_csv(paths["data"] / "train.csv", index=False)
    with pytest.raises(SystemExit, match="train.csv differs from what would be written now"):
        build(paths)
    paths = make_clotho(tmp_path / "b")
    build(paths)
    (paths["out"] / "audiocaps_val.hdf5").unlink()
    (paths["out"] / "audiocaps_val.hdf5").symlink_to(paths["feats"] / "clotho_test.hdf5")
    with pytest.raises(SystemExit, match="audiocaps_val.hdf5 points to .*clotho_test.hdf5"):
        build(paths)
    (paths["out"] / "audiocaps_val.hdf5").unlink()
    shutil.copy(paths["feats"] / "clotho_val.hdf5", paths["out"] / "audiocaps_val.hdf5")
    with pytest.raises(SystemExit, match="is a file, not a link"):
        build(paths)


@pytest.mark.parametrize("names, message", [
    (["007.wav", "12.wav"], "the clip id '007' reads back as '7'"),     # a column of numbers only is read as numbers
    (["NA.wav", "rain.wav"], "the clip id 'NA' reads back as None"),
])
def test_names_pandas_would_read_otherwise_are_refused(tmp_path, names, message):
    clips = {**CLIPS, "test": {name: ["a clip.", "one clip."] for name in names}}
    with pytest.raises(SystemExit, match=message):
        build(make_clotho(tmp_path, clips))


def test_names_that_look_like_numbers_among_others_are_kept(tmp_path):
    clips = {**CLIPS, "val": {**CLIPS["val"], "007.wav": ["a clip.", "one clip."]}}
    paths = make_clotho(tmp_path, clips)
    build(paths)
    assert "007" in set(pd.read_csv(paths["out"] / "val.csv")["access_id"])


def test_a_name_with_a_comma_is_read_back_as_written(stage4):
    assert "bird, song" in set(pd.read_csv(stage4["out"] / "val.csv")["access_id"])


def test_refusals(tmp_path):
    paths = make_clotho(tmp_path / "a")
    with h5py.File(paths["feats"] / "clotho_val.hdf5", "a") as f:
        del f["old door"]
        f.create_dataset("stray", data=np.zeros((ENC_LEN, HIDDEN), np.float32))
    with pytest.raises(SystemExit, match="1 without features \\(e.g. old door\\), 1 others \\(e.g. stray\\)"):
        build(paths)

    paths = make_clotho(tmp_path / "b")
    (paths["feats"] / "features.txt").write_text("beats BEATs_other.pt pool=4 variant=first10 dataset=clotho\n")
    with pytest.raises(SystemExit, match="was made with 'beats BEATs_other.pt pool=4', but"):
        build(paths)
    (paths["feats"] / "features.txt").write_text(f"{ENCODER} variant=first10 dataset=audiocaps\n")
    with pytest.raises(SystemExit, match="these are audiocaps clips"):
        build(paths)
    (paths["feats"] / "features.txt").write_text(ENCODER + "\n")
    with pytest.raises(SystemExit, match="not '<encoder> variant=<v> dataset=<d>'"):
        build(paths)
    (paths["feats"] / "features.txt").unlink()
    with pytest.raises(SystemExit, match="no features.txt"):
        build(paths)

    paths = make_clotho(tmp_path / "c")
    (paths["like"] / "encoder.txt").unlink()
    with pytest.raises(SystemExit, match="has no encoder.txt"):
        build(paths)

    paths = make_clotho(tmp_path / "d", {**CLIPS, "test": {**CLIPS["test"], "dev 2.wav": ["a door.", "a door shuts."]}})
    with pytest.raises(SystemExit, match="1 clips are in both train and test, e.g. dev 2"):
        build(paths)

    paths = make_clotho(tmp_path / "e")
    with pytest.raises(SystemExit, match="a folder of its own"):
        clotho_run.build_inputs(str(paths["data"]), str(paths["feats"]), str(paths["like"]), str(paths["feats"]))
    (paths["data"] / "test.csv").unlink()
    with pytest.raises(SystemExit, match="no .*test.csv"):
        build(paths)


def test_the_main_projects_dataset_reads_the_folder(stage4, tokenizer):
    from data.recap_dataset import RecapDataset
    out = stage4["out"]
    for split, clips in CLIPS.items():
        ds = RecapDataset(csv_path=str(out / f"{split}.csv"), hdf5_path=str(out / f"audiocaps_{split}.hdf5"),
                          retrieval_cache_path=str(out / f"empty_{split}.json"), tokenizer=tokenizer)
        assert len(ds) == sum(len(refs) for refs in clips.values())        # every caption, none skipped
    own = json.loads((stage4["run"] / "preds_val.json").read_text())
    assert set(own) == {"rain on roof", "bird, song", "old door"}
    assert own["bird, song"]["references"] == CLIPS["val"]["bird, song.wav"]


# ---------- the recipe ----------

def reference_run(tmp_path: Path, text: str = RECIPE) -> Path:
    ref = tmp_path / "runs" / "c_paper_k0_beats-medium_s2"
    ref.mkdir(parents=True)
    (ref / "settings.txt").write_text(text)
    return ref


def test_the_recipe_is_the_reference_runs_with_folders_and_seed_replaced(stage4, tmp_path):
    ref = reference_run(tmp_path)
    made = clotho_run.recipe(str(ref), str(stage4["out"]), 42, str(tmp_path / "runs"))
    inputs = str(stage4["out"].resolve())
    assert made["run_name"] == "c_clotho_k0_beats-medium_s42"
    want = RECIPE.replace("data/paper_split", inputs).replace("/x/features_beats", inputs).replace("SEED=2", "SEED=42")
    assert made["settings"] + "\n" == want
    env = made["env"]
    assert env["EVAL_SETS"] == f"val:{inputs}/val.csv:val test:{inputs}/test.csv:test"
    assert env["RUNS_DIR"] == str(tmp_path / "runs") and env["K"] == "0" and env["CACHE_VARIANT"] == ""
    assert {k: env[k] for k in clotho_run.DEFAULTS} == clotho_run.DEFAULTS


def test_the_training_job_writes_the_settings_the_recipe_says(stage4, tmp_path):
    """scripts/phoenix_train.sbatch run with the recipe's exports, with what the shell may have
    left over, up to the first python call (a stand-in that fails): its settings.txt is the recipe's."""
    ref = reference_run(tmp_path)
    made = clotho_run.recipe(str(ref), str(stage4["out"]), 7, str(tmp_path / "runs"))
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "python").write_text("#!/bin/sh\nexit 3\n")
    (fake / "python").chmod(0o755)
    env = dict(os.environ, SKIP_CONDA="1", PATH=f"{fake}:{os.environ['PATH']}",
               LABELS="5", ZERO_AUDIO="1", KEEP="last", CACHE_VARIANT="_dedup", PATIENCE="1", ARCH="prefix")
    env.update(made["env"])        # the recipe sets every one of them; nothing left over survives
    result = subprocess.run(["bash", str(REPO / "scripts" / "phoenix_train.sbatch")], env=env, cwd=REPO,
                            capture_output=True, text=True)
    assert result.returncode == 3, result.stderr[-2000:]
    written = (tmp_path / "runs" / "c_clotho_k0_beats-medium_s7" / "settings.txt").read_text()
    assert written.strip() == made["settings"]


@pytest.mark.parametrize("change, message", [
    (lambda t: t + "LABELS=5 LABELS_DIR=/x\n", "it also sets LABELS"),
    (lambda t: t.replace("K=0\n", "K=3\n"), "trained with K=3 retrieved captions: give --caches"),
    (lambda t: t.replace("XATTN=7\n", ""), "its keys are"),
    (lambda t: t + "KEEP=last\nSNAPSHOT_EVERY=0\nCHECKPOINT_EVERY=20\n", "it also sets KEEP"),
])
def test_a_reference_beyond_the_k0_recipe_is_refused(stage4, tmp_path, change, message):
    ref = reference_run(tmp_path, change(RECIPE))
    with pytest.raises(SystemExit, match=message):
        clotho_run.recipe(str(ref), str(stage4["out"]), 1)


def test_the_recipe_needs_a_clotho_folder(stage4, tmp_path):
    ref = reference_run(tmp_path)
    with pytest.raises(SystemExit, match="not a folder made by style_prior.clotho_run inputs"):
        clotho_run.recipe(str(ref), str(stage4["like"]), 1)
    other = tmp_path / "windows"
    shutil.copytree(stage4["out"], other, symlinks=True)
    (other / "dataset.txt").write_text("clotho variant=windows\n")
    assert clotho_run.recipe(str(ref), str(other), 1)["run_name"] == "c_clotho_k0_beats-medium-windows_s1"


def test_the_recipe_as_shell_lines(stage4, tmp_path, capsys):
    ref = reference_run(tmp_path)
    clotho_run.main(["recipe", "--from", str(ref), "--inputs", str(stage4["out"]), "--seed", "1"])
    lines = capsys.readouterr().out.splitlines()
    assert "export RUN_NAME=c_clotho_k0_beats-medium_s1" in lines and "export CACHE_VARIANT=''" in lines
    assert any(line.startswith("export EVAL_SETS='val:") for line in lines)


# ---------- decoding on AudioCaps ----------

def test_a_clotho_run_decodes_audiocaps(world, stage4, tmp_path, clean_env, capsys):
    run = copy(stage4["run"], tmp_path)
    out = decode_ac(stage4, world, run, run / "style_prior_audiocaps_val", "--target_lm", str(stage4["lms"] / "all"),
                    "--prior", "none", "lm", "--prior_lm", str(stage4["lms"] / "clotho"), "--a", "0.3", "--b", "0.3",
                    "--push", "1", "0", "-1", "--eos_bias", "1", "-1")
    printed = capsys.readouterr().out
    assert "val: plain decoding reproduces the run's own captions for 3 of 3 clips" in printed
    assert "dataset: audiocaps" in printed
    record = (out / "inputs.txt").read_text().splitlines()
    assert "DATASET=audiocaps" in record and f"DATASET_FEATURES={ENCODER}" in record
    assert f"HOME_CHECK={stage4['home']}" in record
    base = json.loads((out / "base" / "preds_validation.json").read_text())
    assert set(base) == {"v0_0", "v1_0", "v2_0"}
    assert base["v1_0"]["references"] == ["rain falls.", "rain falls on a roof."]
    names = sorted(str(p.relative_to(out)) for p in out.rglob("preds_*.json"))
    assert names == ["all/lm/preds_validation_a0.3_b0.3.json", "all/lm/preds_validation_a0.3_b0.3_eos-1.json",
                     "all/lm/preds_validation_a0.3_b0.3_eos1.json", "all/none/preds_validation_a0_b0.3.json",
                     "all/none/preds_validation_a0_b0.3_eos-1.json", "all/none/preds_validation_a0_b0.3_eos1.json",
                     "base/preds_validation.json", "length/preds_validation_eos-1.json",
                     "length/preds_validation_eos1.json", "mask/preds_validation_alpha0.1.json"]
    lms = json.loads((out / "all" / "lm" / "lms.json").read_text())
    assert lms["prior_lm"]["path"].endswith("clotho") and lms["target_lm"]["path"].endswith("all")


def test_a_positive_push_ends_captions_sooner(world, stage4, tmp_path, clean_env):
    run = copy(stage4["run"], tmp_path)
    out = decode_ac(stage4, world, run, run / "out", "--eos_bias", "6", "-6")
    words = {stem: np.mean([len(v["prediction"].split()) for v in
                            json.loads((out / "length" / f"preds_validation_eos{stem}.json").read_text()).values()])
             for stem in ("6", "-6")}
    assert words["6"] < words["-6"]


def test_what_decoding_another_dataset_refuses(world, stage4, tmp_path, clean_env):
    run = copy(stage4["run"], tmp_path)
    # The run's own dataset is Clotho: AudioCaps features cannot be the "other" dataset under the name clotho.
    with pytest.raises(SystemExit, match="for another dataset than the run's own, but .* was trained on clotho"):
        decode.main(["--run", str(run), "--sets", stage4["home"], "--dataset", "clotho", "--dataset_feat_dir",
                     str(stage4["ac"]), "--home_check", stage4["home"], "--output_dir", str(tmp_path / "x"),
                     "--no_score", "--device", "cpu"])
    # An AudioCaps run is not decoded on AudioCaps as if it were another dataset.
    audiocaps_run = tmp_path / "ac_run"
    shutil.copytree(world["run"], audiocaps_run)
    with pytest.raises(SystemExit, match="trained on audiocaps and --dataset is audiocaps"):
        decode.main(["--run", str(audiocaps_run), "--sets", *world["sets"], "--dataset", "audiocaps",
                     "--dataset_feat_dir", str(stage4["ac"]), "--home_check", world["sets"][0],
                     "--output_dir", str(tmp_path / "y"), "--no_score", "--device", "cpu"])
    # AudioCaps features made with another encoder than the one the Clotho features were checked against.
    (stage4["ac"] / "encoder.txt").write_text("beats BEATs_other.pt pool=4\n")
    try:
        with pytest.raises(SystemExit, match="made with 'beats BEATs_other.pt pool=4', but the run was trained on "
                                             "features made with 'beats BEATs_x.pt pool=4'"):
            decode_ac(stage4, world, run, run / "z")
        (stage4["ac"] / "encoder.txt").unlink()
        with pytest.raises(SystemExit, match="has no features.txt .* and no encoder.txt"):
            decode_ac(stage4, world, run, run / "z")
    finally:
        (stage4["ac"] / "encoder.txt").write_text(ENCODER + "\n")
    # The home check is the run's own Clotho validation, and it must reproduce the run's captions.
    own = json.loads((run / "preds_val.json").read_text())
    own["old door"]["prediction"] = own["bird, song"]["prediction"] = own["rain on roof"]["prediction"] = "x"
    (run / "preds_val.json").write_text(json.dumps(own))
    with pytest.raises(SystemExit, match="STOPPED: plain decoding does not give the run's own captions for val"):
        decode_ac(stage4, world, run, run / "w")
    assert not (run / "w" / "base").exists()


def test_the_record_of_existing_folders_is_unchanged(world):
    """Folders decoded before stage 4 must still match what decode records now."""
    inputs = run_settings.resolve(str(world["run"]), scratch=str(world["scratch"]))
    assert inputs.dataset == "audiocaps"
    other = decode.OtherDataset("clotho", "/f")
    assert decode.inputs_record(inputs, [("val", "v.csv", "val")]).splitlines()[0].startswith("FEAT_DIR=")
    assert other.name == "clotho" and other.features("val") == "/f/clotho_val.hdf5"


# ---------- tuning and confirming ----------

@pytest.mark.skipif(shutil.which("java") is None, reason="scoring needs Java")
def test_picks_carry_their_dataset_and_confirm_holds_them_to_it(world, stage4, tmp_path, clean_env):
    folders = []
    grid = ["--target_lm", str(stage4["lms"] / "all"), "--prior", "none", "lm", "--prior_lm",
            str(stage4["lms"] / "clotho"), "--a", "0.3", "--b", "0.3", "--push", "0", "1", "--eos_bias", "1"]
    for seed in ("a", "b"):
        run = copy(stage4["run"], tmp_path, seed)
        folders.append(decode_ac(stage4, world, run, run / "style_prior_audiocaps_val", *grid, score=True))
    record = tune.choose([str(f) for f in folders])
    assert record["dataset"] == "audiocaps" and record["target"] == "all"
    assert record["grid"]["push"] == [0.0, 1.0] and record["grid"]["eos_bias"] == [0.0, 1.0]
    tuned = tmp_path / "audiocaps_tuned_first10.json"
    tune.main([*map(str, folders), "--output", str(tuned)])

    # A folder decoded on another dataset cannot be tuned with these.
    odd = tmp_path / "odd"
    shutil.copytree(folders[1], odd)
    text = (odd / "inputs.txt").read_text()
    (odd / "inputs.txt").write_text(text.replace("DATASET=audiocaps", "DATASET=clotho"))
    with pytest.raises(SystemExit, match="decoded on different datasets"):
        tune.choose([str(folders[0]), str(odd)])

    # The picks on test.
    run = folders[0].parent
    picked = json.loads(tuned.read_text())
    test_out = run / "style_prior_audiocaps"
    for pick in {(p["prior"], p["a"], p["b"], p["push"]) for p in picked["picks"].values()}:
        prior, a, b, push = pick
        extra = ["--prior_lm", str(stage4["lms"] / "clotho")] if prior == "lm" else []
        decode_ac(stage4, world, run, test_out, "--target_lm", str(stage4["lms"] / "all"), "--prior", prior, *extra,
                  "--a", str(a), "--b", str(b), "--push", str(push), "--eos_bias", "1", split="test",
                  name="evaluation", score=True)
    result = confirm.analyse(str(test_out), str(tuned), resamples=200)
    assert result["n_clips"] == 3 and "rule" in result
    with pytest.raises(SystemExit, match="the set the picks were chosen on"):
        confirm.analyse(str(folders[0]), str(tuned), resamples=200)
    (test_out / "inputs.txt").write_text((test_out / "inputs.txt").read_text().replace("DATASET=audiocaps",
                                                                                     "DATASET=clotho"))
    with pytest.raises(SystemExit, match="were made on audiocaps, but .* was decoded on clotho"):
        confirm.analyse(str(test_out), str(tuned), resamples=200)
    # Picks made before stage 4 say nothing of their dataset, and are not held to one.
    old = {k: v for k, v in picked.items() if k != "dataset"}
    (tmp_path / "old.json").write_text(json.dumps(old))
    assert confirm.analyse(str(test_out), str(tmp_path / "old.json"), resamples=200)["n_clips"] == 3


# ---------- the jobs ----------

def submit(env_extra: dict, *job, tmp_path: Path) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items()
           if k not in ("RUN", "SEED", "TUNED", "DATASTORE", "RETRIEVER", "OUT_TAG", "A", "B", "PUSH", "EOS_BIAS",
                        "TARGETS", "PRIORS", "PRIOR_LM", "SPLIT", "STYLE_DIR")}
    env.update(LOCAL="1", DRY_RUN="1")
    env.update(env_extra)
    return subprocess.run(["bash", str(REPO / "style_prior" / "submit.sh"), *job], env=env, cwd=REPO,
                          capture_output=True, text=True)


def shown(result) -> dict:
    return dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line and not line.startswith(" "))


def test_the_tuning_job_as_submitted(world, stage4, tmp_path):
    base = {"RUN": str(stage4["run"]), "SCRATCH_RECAP": str(stage4["root"]), "AC_FEAT_DIR": str(stage4["ac"]),
            "AC_DATA": str(world["data"])}
    result = submit(base, "ac-tune", tmp_path=tmp_path)
    assert result.returncode == 0, result.stderr
    got = shown(result)
    assert got["TARGETS"] == "all" and got["PRIORS"] == "none lm" and got["PRIOR_LM"] == "clotho"
    assert got["A"] == "0.3 0.6 0.9" and got["B"] == "0.3 0.6 0.9 1.2"
    assert got["PUSH"] == "2 1 0 -1 -2 -3" and got["EOS_BIAS"] == "2 1 -1 -2 -3 -4"
    assert got["DATASET"] == "audiocaps" and got["DATASET_FEAT_DIR"] == str(stage4["ac"])
    assert got["HOME_CHECK"] == f"val:{stage4['out'].resolve()}/val.csv:val"
    assert got["EVAL_SETS"] == f"validation:{world['data']}/val.csv:val"
    assert got["DECODE_OUT"] == f"{stage4['run']}/style_prior_audiocaps_val"
    assert got["CONFIRM_ARGS"] == "--go 0.03 --stop 0.015 --fense_against plain"

    result = submit({**base, "TUNED": str(tmp_path / "t.json")}, "ac-confirm", tmp_path=tmp_path)
    got = shown(result)
    assert result.returncode == 0 and got["DECODE_OUT"] == f"{stage4['run']}/style_prior_audiocaps"
    assert got["EVAL_SETS"] == f"evaluation:{world['data']}/test.csv:test" and got["TUNED"] == str(tmp_path / "t.json")
    result = submit({**base, "DRY_RUN": "0", "LOCAL": "0", "RECAP_ACCOUNT": "x"}, "ac-confirm", tmp_path=tmp_path)
    assert result.returncode == 1 and "audiocaps_tuned_first10.json: pick the settings first" in result.stderr


def test_the_jobs_take_clotho_runs_only(world, stage4, tmp_path):
    base = {"SCRATCH_RECAP": str(stage4["root"]), "AC_FEAT_DIR": str(stage4["ac"]), "AC_DATA": str(world["data"])}
    result = submit({**base, "RUN": str(world["run"])}, "ac-tune", tmp_path=tmp_path)
    assert result.returncode == 1 and "was not trained on Clotho" in result.stderr
    result = submit({**base, "RUN": str(stage4["run"]), "RETRIEVER": "laion"}, "ac-tune", tmp_path=tmp_path)
    assert result.returncode == 1 and "trained without retrieval: RETRIEVER and DATASTORE do not apply" in result.stderr
    result = submit({**base, "RUN": str(stage4["run"])}, "ac-decode", tmp_path=tmp_path)
    assert result.returncode == 1 and "ac-decode is for runs with retrieval" in result.stderr


def test_the_training_job_as_submitted(stage4, tmp_path):
    ref = reference_run(tmp_path)
    leftovers = {"K": "3", "LABELS": "5", "FEAT_DIR": "/left/over", "ENCODER_NAME": "something-else",
                 "PATIENCE": "1", "KEEP": "last"}
    result = submit({**leftovers, "SEED": "42", "RECIPE_FROM": str(ref), "CLOTHO_RUN_INPUTS": str(stage4["out"]),
                     "SCRATCH_RECAP": str(tmp_path)}, "clotho-train", tmp_path=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "bash scripts/phoenix_train.sbatch" in result.stdout
    got = shown(result)
    inputs = str(stage4["out"].resolve())
    assert got["RUN_NAME"] == "c_clotho_k0_beats-medium_s42" and got["SEED"] == "42"
    assert got["K"] == "0" and got["LABELS"] == "0" and got["KEEP"] == "best" and got["PATIENCE"] == "5"
    assert got["FEAT_DIR"] == got["DATA_DIR"] == got["CACHE_DIR"] == inputs
    assert got["ENCODER_NAME"] == "laion/clap-htsat-fused" and got["DECODER_NAME"] == "gpt2-medium"
    assert got["SKIP_SPICE"] == "0" and got["RUNS_DIR"] == str(tmp_path / "runs")
    assert "the run's settings.txt will read:" in result.stdout and f"  DATA_DIR={inputs}" in result.stdout
    result = submit({"RECIPE_FROM": str(ref), "SCRATCH_RECAP": str(tmp_path)}, "clotho-train", tmp_path=tmp_path)
    assert result.returncode == 1 and "set SEED" in result.stderr
    result = submit({"SEED": "1", "RECIPE_FROM": str(ref), "CLOTHO_RUN_INPUTS": str(stage4["like"]),
                     "SCRATCH_RECAP": str(tmp_path)}, "clotho-train", tmp_path=tmp_path)
    assert result.returncode == 1 and "not a folder made by style_prior.clotho_run inputs" in result.stderr


def test_the_features_job_as_submitted(world, tmp_path):
    result = submit({"RUN": str(world["run"]), "BEATS_CKPT": "/m/BEATs_x.pt", "SCRATCH_RECAP": str(tmp_path)},
                    "clotho-trainset", tmp_path=tmp_path)
    assert result.returncode == 0, result.stderr
    got = shown(result)
    assert got["SPLITS"] == "train val test" and got["VARIANTS"] == "first10"
    assert got["RUN_INPUTS_ROOT"] == f"{tmp_path}/clotho_run"
    result = submit({"RUN": str(world["run"]), "BEATS_CKPT": "/m/BEATs_x.pt", "SCRATCH_RECAP": str(tmp_path),
                     "SPLITS": "train"}, "clotho-prepare", tmp_path=tmp_path)
    assert shown(result)["VARIANTS"] == "first10 windows"
    assert "SPLITS" not in shown(result) or shown(result)["SPLITS"] == "val test"


def test_the_decode_stage_of_the_job_script_on_audiocaps(world, stage4, tmp_path):
    """The Slurm decode stage as submit.sh ac-tune sets it up, on a small grid: AudioCaps is the other dataset."""
    run = copy(stage4["run"], tmp_path)
    out = run / "style_prior_audiocaps_val"
    env = dict(os.environ, STAGE="decode", RUN_DIR=str(run), SCRATCH_RECAP=str(stage4["root"]),
               STYLE_DIR=str(stage4["style"]), DATASET="audiocaps", DATASET_FEAT_DIR=str(stage4["ac"]),
               HOME_CHECK=stage4["home"], EVAL_SETS=f"validation:{world['data'] / 'val.csv'}:val", DECODE_OUT=str(out),
               TARGETS="all", PRIORS="lm", PRIOR_LM="clotho", A="0.3", B="0.3", PUSH="0 2", EOS_BIAS="2",
               SKIP_CONDA="1", ALLOW_CPU="1", HF_HOME=str(tmp_path / "hf"))
    for name in ("DRY_RUN", "SLURM_JOB_ID", "BY_STYLE", "ALPHA", "DECODE_FEAT_DIR", "DECODE_CACHE_DIR",
                 "DECODE_LABELS_DIR", "DECODE_TRAIN_CSV"):
        env.pop(name, None)
    result = subprocess.run(["bash", str(REPO / "style_prior" / "phoenix_style_prior.sbatch")], env=env, cwd=REPO,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-3000:]
    assert f"dataset: audiocaps  features: {stage4['ac']}" in result.stdout
    assert "val: plain decoding reproduces the run's own captions for 3 of 3 clips" in result.stdout
    labels = [line.split("|")[0].strip() for line in (out / "summary.txt").read_text().splitlines()[3:]]
    assert labels == ["plain decoding", "length control, eos +2", "allowed tokens only, alpha=0.1",
                      "all LM, prior lm, a=0.3 b=0.3", "all LM, prior lm, a=0.3 b=0.3 push=2"]
    assert "DATASET=audiocaps" in (out / "inputs.txt").read_text()


def test_the_features_stage_of_the_job_script_names_the_inputs_folder(world, tmp_path):
    env = dict(os.environ, STAGE="prepare", RUN_DIR=str(world["run"]), BEATS_CKPT="/m/BEATs_x.pt", DRY_RUN="1",
               SPLITS="train val test", VARIANTS="first10", RUN_INPUTS_ROOT=str(tmp_path / "clotho_run"))
    result = subprocess.run(["bash", str(REPO / "style_prior" / "phoenix_clotho.sbatch")], env=env, cwd=REPO,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "splits: train val test" in result.stdout
    assert f"inputs of a captioner trained on Clotho: {tmp_path / 'clotho_run'}_<variant>" in result.stdout
    result = subprocess.run(["bash", str(REPO / "style_prior" / "phoenix_clotho.sbatch")],
                            env=dict(env, SPLITS="dev"), cwd=REPO, capture_output=True, text=True)
    assert result.returncode == 1 and "SPLITS are train, val and test" in result.stderr
    env.pop("SPLITS")
    result = subprocess.run(["bash", str(REPO / "style_prior" / "phoenix_clotho.sbatch")], env=env, cwd=REPO,
                            capture_output=True, text=True)
    assert "splits: val test" in result.stdout and "trained on Clotho" not in result.stdout


def test_a_clotho_run_decodes_its_own_sets_by_default(stage4, tmp_path, clean_env, capsys):
    run = copy(stage4["run"], tmp_path)
    decode.main(["--run", str(run), "--sets", stage4["home"], "--no_score", "--device", "cpu"])
    assert "val: plain decoding reproduces the run's own captions for 3 of 3 clips" in capsys.readouterr().out
    base = json.loads((run / "style_prior" / "base" / "preds_val.json").read_text())
    assert set(base) == {"rain on roof", "bird, song", "old door"}
    assert "DATASET=" not in (run / "style_prior" / "inputs.txt").read_text()


# ---------- with retrieval: a captioner trained on Clotho with retrieved captions ----------

DRCAP = "drcap-clap sha256=abc"
CLOTHO_DEV = ["water flows in a stream.", "a door slams shut.", "wind howls outside.", "a bird sings.",
              "footsteps on gravel.", "a crowd murmurs."]
AC_TRAIN = ["a dog barks.", "a car passes by.", "people talk.", "a bell rings.", "rain falls.", "a man speaks."]
KR_RECIPE = RECIPE.replace("K=0\n", "K=3\n").replace("CACHE_DIR=/x/features_beats\n", "CACHE_DIR={home}\n")


def caches_for(folder: Path, clips_by_name: dict, captions: list, identity: str = DRCAP) -> Path:
    """retrieved_top4_<name>.json for each name: four captions per clip, starting at a different one."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "retriever.txt").write_text(identity + "\n")
    for name, clips in clips_by_name.items():
        (folder / f"retrieved_top4_{name}.json").write_text(json.dumps(
            {clip: (captions * 2)[i % len(captions):i % len(captions) + 4] for i, clip in enumerate(clips)}))
    return folder


@pytest.fixture(scope="module")
def kr4(world, stage4, tmp_path_factory):
    """The Clotho captioner made into one trained with K=3 retrieved Clotho captions (its own captions written by
    evaluate.py with its caches), the reference AudioCaps run it copies, and the AudioCaps caches it is decoded with."""
    root = tmp_path_factory.mktemp("kr4")
    inputs = stage4["out"]
    clotho_caches = caches_for(root / "clotho_run_drcap",
                               {s: [Path(n).stem for n in CLIPS[s]] for s in ("train", "val", "test")}, CLOTHO_DEV)
    run = root / "runs" / "a_clotho_k3_tiny_s42"
    shutil.copytree(stage4["run"], run)
    config = json.loads((run / "config.json").read_text())
    config.update(rag=True, retrieval_k=3, retrieval_strategy="topk")
    (run / "config.json").write_text(json.dumps(config))
    (run / "settings.txt").write_text(f"K=3\nCACHE_K=4\nCACHE_VARIANT=\nDATA_DIR={inputs}\nFEAT_DIR={inputs}\n"
                                      f"CACHE_DIR={clotho_caches}\nSEED=42\n")
    for split in ("val", "test"):
        subprocess.run([sys.executable, str(REPO / "evaluate.py"), "--checkpoint", str(run),
                        "--csv_path", str(inputs / f"{split}.csv"), "--hdf5_path", str(inputs / f"audiocaps_{split}.hdf5"),
                        "--retrieval_cache", str(clotho_caches / f"retrieved_top4_{split}.json"),
                        "--output_path", str(run / f"preds_{split}.json"), "--device", "cpu"],
                       check=True, cwd=REPO, capture_output=True)
    ac_ids = {}
    for split in ("val", "test"):
        frame = pd.read_csv(world["data"] / f"{split}.csv")
        ac_ids[split] = list(dict.fromkeys(frame["youtube_id"] + "_" + frame["start_time"].astype(str)))
    ac_caches = caches_for(root / "audiocaps_retrieval_drcap",
                           {f"ds-ac_{s}": ac_ids[s] for s in ac_ids}, AC_TRAIN)
    caches_for(ac_caches, {f"ds-clotho_{s}": ac_ids[s] for s in ac_ids}, CLOTHO_DEV)
    home = caches_for(root / "features_drcap", {}, AC_TRAIN)        # the reference run's caches: retriever.txt only
    return {"run": run, "clotho_caches": clotho_caches, "ac_caches": ac_caches, "home": home, "root": root}


def kr_reference(tmp_path: Path, kr4: dict) -> Path:
    ref = tmp_path / "runs" / "a_paper_k3_beats-medium-drcap_s42"
    ref.mkdir(parents=True)
    (ref / "settings.txt").write_text(KR_RECIPE.format(home=kr4["home"]))
    return ref


def test_the_kr_recipe_takes_the_clotho_caches(stage4, kr4, tmp_path):
    ref = kr_reference(tmp_path, kr4)
    made = clotho_run.recipe(str(ref), str(stage4["out"]), 42, caches=str(kr4["clotho_caches"]))
    inputs = str(stage4["out"].resolve())
    assert made["run_name"] == "a_clotho_k3_beats-medium-drcap_s42"
    assert made["env"]["K"] == "3" and made["env"]["CACHE_K"] == "4"
    assert made["env"]["CACHE_DIR"] == str(kr4["clotho_caches"].resolve()) and made["env"]["FEAT_DIR"] == inputs
    assert f"CACHE_DIR={kr4['clotho_caches'].resolve()}" in made["settings"].splitlines()
    with pytest.raises(SystemExit, match="give --caches"):
        clotho_run.recipe(str(ref), str(stage4["out"]), 42)
    k0 = reference_run(tmp_path / "k0")
    with pytest.raises(SystemExit, match="trained without retrieval: --caches does not apply"):
        clotho_run.recipe(str(k0), str(stage4["out"]), 42, caches=str(kr4["clotho_caches"]))
    assert clotho_run.recipe(str(k0), str(stage4["out"]), 42)["env"]["CACHE_DIR"] == inputs


def test_the_kr_recipe_checks_the_caches(stage4, kr4, tmp_path):
    ref = kr_reference(tmp_path, kr4)
    other = tmp_path / "laion_caches"
    shutil.copytree(kr4["clotho_caches"], other)
    (other / "retriever.txt").write_text("laion/clap-htsat-unfused\n")
    with pytest.raises(SystemExit, match="made with retriever 'laion/clap-htsat-unfused', but the reference run"):
        clotho_run.recipe(str(ref), str(stage4["out"]), 1, caches=str(other))
    (other / "retriever.txt").write_text(DRCAP + "\n")
    train = json.loads((other / "retrieved_top4_train.json").read_text())
    del train["dev 3"]
    train["dev 4"] = train["dev 4"][:2]
    (other / "retrieved_top4_train.json").write_text(json.dumps(train))
    with pytest.raises(SystemExit, match="1 of the 8 clips of train have no entry \\(e.g. dev 3\\), 1 fewer than 3"):
        clotho_run.recipe(str(ref), str(stage4["out"]), 1, caches=str(other))
    train = json.loads((kr4["clotho_caches"] / "retrieved_top4_train.json").read_text())
    (other / "retrieved_top4_train.json").write_text(json.dumps({**train, "dev 4": train["dev 4"][:2]}))
    with pytest.raises(SystemExit, match="0 of the 8 clips of train have no entry, 1 fewer than 3 captions"):
        clotho_run.recipe(str(ref), str(stage4["out"]), 1, caches=str(other))
    (other / "retrieved_top4_test.json").unlink()
    (other / "retrieved_top4_train.json").write_text(json.dumps({**train, "dev 3": CLOTHO_DEV[:4], "dev 4": CLOTHO_DEV[:4]}))
    with pytest.raises(SystemExit, match="no .*retrieved_top4_test.json"):
        clotho_run.recipe(str(ref), str(stage4["out"]), 1, caches=str(other))
    shutil.rmtree(kr4["home"].parent / "nohome", ignore_errors=True)
    (tmp_path / "x" / "runs" / "a_paper_k3_beats-medium-drcap_s42").mkdir(parents=True)
    (tmp_path / "x" / "runs" / "a_paper_k3_beats-medium-drcap_s42" / "settings.txt").write_text(
        KR_RECIPE.format(home=tmp_path / "nohome"))
    with pytest.raises(SystemExit, match="has no retriever.txt or clap.txt"):
        clotho_run.recipe(str(tmp_path / "x" / "runs" / "a_paper_k3_beats-medium-drcap_s42"), str(stage4["out"]), 1,
                          caches=str(kr4["clotho_caches"]))


def test_the_training_job_writes_the_kr_settings(stage4, kr4, tmp_path):
    ref = kr_reference(tmp_path, kr4)
    made = clotho_run.recipe(str(ref), str(stage4["out"]), 7, str(tmp_path / "runs"), caches=str(kr4["clotho_caches"]))
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "python").write_text("#!/bin/sh\nexit 3\n")
    (fake / "python").chmod(0o755)
    env = dict(os.environ, SKIP_CONDA="1", PATH=f"{fake}:{os.environ['PATH']}", CACHE_VARIANT="_dedup", K="0")
    env.update(made["env"])
    result = subprocess.run(["bash", str(REPO / "scripts" / "phoenix_train.sbatch")], env=env, cwd=REPO,
                            capture_output=True, text=True)
    assert result.returncode == 3, result.stderr[-2000:]
    written = (tmp_path / "runs" / "a_clotho_k3_beats-medium-drcap_s7" / "settings.txt").read_text()
    assert written.strip() == made["settings"]


def test_a_clotho_retrieval_run_decodes_audiocaps(world, stage4, kr4, tmp_path, clean_env, capsys):
    run = copy(kr4["run"], tmp_path)
    out = decode_ac(stage4, world, run, run / "style_prior_audiocaps_ds-ac_val", "--dataset_cache_dir",
                    str(kr4["ac_caches"]), "--datastore", "ac", "--target_lm", str(stage4["lms"] / "all"),
                    "--prior", "lm", "--prior_lm", str(stage4["lms"] / "clotho"), "--a", "0.3", "--b", "0.3",
                    "--eos_bias", "1")
    printed = capsys.readouterr().out
    assert "val: plain decoding reproduces the run's own captions for 3 of 3 clips" in printed
    record = (out / "inputs.txt").read_text().splitlines()
    assert "DATASET=audiocaps" in record and f"DATASET_CACHE_DIR={kr4['ac_caches']}" in record
    assert "DATASTORE=ds-ac" in record and f"RETRIEVER={DRCAP}" in record
    assert tune.retrieval_of(out) is not None
    base = json.loads((out / "base" / "preds_validation.json").read_text())
    assert set(base) == {"v0_0", "v1_0", "v2_0"}

    # Caches of another retriever, and a run's own caches missing a clip: refused.
    odd = tmp_path / "odd"
    shutil.copytree(kr4["ac_caches"], odd)
    (odd / "retriever.txt").write_text("laion/clap-htsat-unfused\n")
    with pytest.raises(SystemExit, match="A captioner is decoded only with its own retriever"):
        decode_ac(stage4, world, run, run / "x", "--dataset_cache_dir", str(odd), "--datastore", "ac")
    with pytest.raises(SystemExit, match="trained with 3 retrieved captions in its prompt: decoding audiocaps needs"):
        decode_ac(stage4, world, run, run / "y")


def kr_submit_base(world, stage4, kr4) -> dict:
    return {"RUN": str(kr4["run"]), "SCRATCH_RECAP": str(kr4["root"]), "AC_FEAT_DIR": str(stage4["ac"]),
            "AC_DATA": str(world["data"]), "RETRIEVER": "drcap"}


def test_the_retrieval_jobs_as_submitted(world, stage4, kr4, tmp_path):
    base = kr_submit_base(world, stage4, kr4)
    run = kr4["run"]
    sbatch = {"DRY_RUN": "1", "LOCAL": "0", "RECAP_ACCOUNT": "x"}
    result = submit({**base, **sbatch, "DATASTORE": "ac"}, "ac-tune", tmp_path=tmp_path)
    assert result.returncode == 0, result.stderr
    got = shown(result)
    assert got["DECODE_OUT"] == f"{run}/style_prior_audiocaps_ds-ac_val" and got["DATASTORE"] == "ac"
    assert got["DATASET_CACHE_DIR"] == f"{kr4['root']}/audiocaps_retrieval_drcap"
    assert got["CONFIRM_ARGS"] == "--go 0.02 --stop 0.01 --fense_against length"
    assert got["PUSH"] == "2 1 0 -1 -2 -3" and got["PRIOR_LM"] == "clotho" and got["TARGETS"] == "all"
    assert "--time=16:00:00" in result.stdout

    result = submit({**base, **sbatch, "DATASTORE": "ac"}, "ac-confirm", tmp_path=tmp_path)
    got = shown(result)
    assert got["TUNED"].endswith("/style_prior/audiocaps_tuned_first10_kr-drcap.json")
    assert got["DECODE_OUT"] == f"{run}/style_prior_audiocaps_ds-ac" and "--time=03:00:00" in result.stdout

    result = submit({**base, **sbatch, "DATASTORE": "clotho"}, "ac-decode", tmp_path=tmp_path)
    assert result.returncode == 0, result.stderr
    got = shown(result)
    assert got["DECODE_OUT"] == f"{run}/style_prior_audiocaps_ds-clotho" and got["TARGETS"] == ""
    assert got["EVAL_SETS"] == f"evaluation:{world['data']}/test.csv:test" and "--time=01:00:00" in result.stdout

    result = submit({**base, **sbatch, "DATASTORE": "clotho"}, "ac-aac", tmp_path=tmp_path)
    assert result.returncode == 0 and "TUNED" not in shown(result)

    for job, store, message in (("ac-tune", "clotho", "DATASTORE=clotho is decoded plain only"),
                                ("ac-confirm", "clotho", "DATASTORE=clotho is decoded plain only"),
                                ("ac-decode", "ac", "with DATASTORE=ac use ac-tune and ac-confirm"),
                                ("ac-tune", "", "set DATASTORE to ac (the target) or clotho (the source)")):
        result = submit({**base, "DATASTORE": store}, job, tmp_path=tmp_path)
        assert result.returncode == 1 and message in result.stderr, (job, store, result.stderr)
    result = submit({**base, "RETRIEVER": "", "DATASTORE": "ac"}, "ac-tune", tmp_path=tmp_path)
    assert result.returncode == 1 and "set RETRIEVER to laion or drcap" in result.stderr
    result = submit({**base, "DATASTORE": "ac", "DRY_RUN": "0", "LOCAL": "0", "RECAP_ACCOUNT": "x",
                     "SCRATCH_RECAP": str(tmp_path)}, "ac-tune", tmp_path=tmp_path)
    assert result.returncode == 1 and "retrieved_top4_ds-ac_val.json: run style_prior/submit.sh retrieval-reverse-drcap first" in result.stderr


def test_the_kr_training_job_as_submitted(stage4, kr4, tmp_path):
    ref = kr_reference(tmp_path, kr4)
    result = submit({"SEED": "1", "RECIPE_FROM": str(ref), "CLOTHO_RUN_INPUTS": str(stage4["out"]),
                     "CLOTHO_CACHES": str(kr4["clotho_caches"]), "SCRATCH_RECAP": str(tmp_path)},
                    "clotho-train", tmp_path=tmp_path)
    assert result.returncode == 0, result.stderr
    got = shown(result)
    assert got["RUN_NAME"] == "a_clotho_k3_beats-medium-drcap_s1" and got["K"] == "3"
    assert got["CACHE_DIR"] == str(kr4["clotho_caches"].resolve())
    assert f"  CACHE_DIR={kr4['clotho_caches'].resolve()}" in result.stdout
    result = submit({"SEED": "1", "RECIPE_FROM": str(ref), "CLOTHO_RUN_INPUTS": str(stage4["out"]),
                     "SCRATCH_RECAP": str(tmp_path)}, "clotho-train", tmp_path=tmp_path)
    assert result.returncode == 1 and "give --caches" in result.stderr


def test_the_reverse_retrieval_job(tmp_path):
    result = submit({"SCRATCH_RECAP": str(tmp_path), "DRY_RUN": "1", "LOCAL": "0", "RECAP_ACCOUNT": "x"},
                    "retrieval-reverse-drcap", tmp_path=tmp_path)
    assert result.returncode == 0, result.stderr
    got = shown(result)
    assert got["STAGE"] == "reverse-drcap" and "--time=03:00:00" in result.stdout
    env = dict(os.environ, STAGE="reverse-drcap", DRY_RUN="1", SCRATCH_RECAP=str(tmp_path))
    result = subprocess.run(["bash", str(REPO / "style_prior" / "phoenix_retrieval.sbatch")], env=env, cwd=REPO,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert f"check: {tmp_path}/clotho_retrieval_drcap/check_drcap.json" in result.stdout
    assert f"Clotho training caches: {tmp_path}/clotho_run_drcap" in result.stdout
    assert f"AudioCaps caches: {tmp_path}/audiocaps_retrieval_drcap  (clips: data/val.csv, data/test.csv" in result.stdout
    result = subprocess.run(["bash", str(REPO / "style_prior" / "phoenix_retrieval.sbatch")],
                            env=dict(env, STAGE="reverse-other"), cwd=REPO, capture_output=True, text=True)
    assert result.returncode == 1 and "STAGE must be laion or drcap, or reverse-laion or reverse-drcap" in result.stderr


def test_the_reverse_retrieval_job_runs_both_commands_into_their_folders(tmp_path):
    """The job script itself (not a dry run), with a stand-in python that records what it is asked to run."""
    scratch, proj = tmp_path / "recap", tmp_path / "proj"
    for folder in ("clotho", "clotho_retrieval_drcap", "features_unfused", "clotho_run_drcap", "audiocaps_retrieval_drcap"):
        (scratch / folder).mkdir(parents=True)
    for split in ("train", "val", "test"):
        (scratch / "clotho" / f"{split}.csv").write_text("file_name,caption\n")
    (scratch / "features_unfused" / "retrieved_top4_test.json").write_text("{}")
    (scratch / "clotho_retrieval_drcap" / "check_drcap.json").write_text('{"passed": true}')
    (proj / "clotho" / "development").mkdir(parents=True)
    drcap = tmp_path / "drcap"
    (drcap / "DRCap" / "clap" / "logging").mkdir(parents=True)
    (drcap / "DRCap" / "clap" / "best_model.pt").write_text("x")
    (drcap / "DRCap" / "clap" / "logging" / "output.txt").write_text("x")
    (drcap / "roberta-base").mkdir()
    (drcap / "roberta-base" / "config.json").write_text("{}")
    fake, log = tmp_path / "bin", tmp_path / "calls.txt"
    fake.mkdir()
    (fake / "python").write_text(f'#!/bin/sh\necho "$@" >> {log}\nexit 0\n')
    (fake / "python").chmod(0o755)
    env = dict(os.environ, STAGE="reverse-drcap", SCRATCH_RECAP=str(scratch), PROJ=str(proj), DRCAP_DIR=str(drcap),
               SKIP_CONDA="1", PATH=f"{fake}:{os.environ['PATH']}", HF_HOME=str(tmp_path / "hf"))
    env.pop("DRY_RUN", None)
    result = subprocess.run(["bash", str(REPO / "style_prior" / "phoenix_retrieval.sbatch")], env=env, cwd=REPO,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]
    calls = [line for line in log.read_text().splitlines() if line.startswith("-m style_prior.retrieve")]
    assert len(calls) == 2
    assert calls[0].startswith("-m style_prior.retrieve clotho-train --retriever drcap")
    assert f"--check_dir {scratch}/clotho_retrieval_drcap" in calls[0] and f"--out_dir {scratch}/clotho_run_drcap" in calls[0]
    assert f"--audio_train {proj}/clotho/development" in calls[0] and "--checkpoint" in calls[0]
    assert calls[1].startswith("-m style_prior.retrieve audiocaps-eval --retriever drcap")
    assert f"--out_dir {scratch}/audiocaps_retrieval_drcap" in calls[1] and "--ac_data data " in calls[1]
    assert "--ac_train_csv data/paper_split/train.csv" in calls[1]


def test_a_name_in_both_val_and_test_is_kept(tmp_path, capsys):
    """Clotho has two names in both validation and evaluation (different recordings); those sets are separate files."""
    clips = {**CLIPS, "test": {**CLIPS["test"], "old door.wav": ["a door.", "a door shuts."]}}
    paths = make_clotho(tmp_path, clips)
    made = build(paths)
    assert made["clips"] == {"train": 8, "val": 3, "test": 3}
    assert "note: 1 names are in both val and test (separate files, so kept), e.g. old door" in capsys.readouterr().out
    assert "old door" in json.loads((paths["out"] / "empty_test.json").read_text())
