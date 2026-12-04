"""Stage 3: a captioner trained with retrieved captions, decoded on Clotho with its
own retriever's caches; and the jobs that make those caches and run it."""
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

from style_prior import decode
from style_prior.tests.conftest import ENC_LEN, HIDDEN, REPO_ROOT, TRAIN
from style_prior.tests.test_submit import CLEARED, settings, submit

LAION = "laion/clap-htsat-unfused"
CLOTHO_CLIPS = {"rain on roof.wav": ["rain falls on a roof while wind blows.", "a heavy rain falls."],
                "old door.wav": ["a door closes.", "a door creaks then closes slowly."],
                "bird, song.wav": ["birds chirp nearby.", "birds sing as wind blows through the trees."]}


def evaluate_with(run: Path, data: Path, feats: Path, cache: Path, split: str) -> None:
    subprocess.run([sys.executable, str(REPO_ROOT / "evaluate.py"), "--checkpoint", str(run),
                    "--csv_path", str(data / f"{split}.csv"), "--hdf5_path", str(feats / f"audiocaps_{split}.hdf5"),
                    "--retrieval_cache", str(cache), "--output_path", str(run / f"preds_{split}.json"),
                    "--device", "cpu"], check=True, cwd=REPO_ROOT, capture_output=True)


@pytest.fixture
def kr(world, tmp_path):
    """The tiny run, made into one trained with K=3 retrieved captions from LAION caches, with its own
    captions written by evaluate.py with those caches; Clotho features; and Clotho caches."""
    run = tmp_path / "runs" / "a_tiny_k3_s42"
    shutil.copytree(world["run"], run)
    config = json.loads((run / "config.json").read_text())
    config.update(rag=True, retrieval_k=3, retrieval_strategy="topk")
    (run / "config.json").write_text(json.dumps(config))
    home_caches = tmp_path / "features_unfused"
    home_caches.mkdir()
    (home_caches / "clap.txt").write_text(LAION + "\n")
    for split in ("val", "test"):
        clips = pd.read_csv(world["data"] / f"{split}.csv")
        ids = (clips["youtube_id"] + "_" + clips["start_time"].astype(str)).drop_duplicates()
        (home_caches / f"retrieved_top4_{split}.json").write_text(
            json.dumps({clip: TRAIN[i:i + 4] for i, clip in enumerate(ids)}))
    (run / "settings.txt").write_text(f"K=3\nCACHE_K=4\nCACHE_VARIANT=\nDATA_DIR={world['data']}\n"
                                      f"FEAT_DIR={world['feats']}\nCACHE_DIR={home_caches}\nSEED=42\n")
    for split in ("val", "test"):
        evaluate_with(run, world["data"], world["feats"], home_caches / f"retrieved_top4_{split}.json", split)

    (world["feats"] / "encoder.txt").write_text("beats BEATs_x.pt pool=4\n")
    data, feats = tmp_path / "clotho", tmp_path / "features_clotho_first10"
    data.mkdir()
    feats.mkdir()
    pd.DataFrame([{"file_name": name, "caption": c} for name, refs in CLOTHO_CLIPS.items() for c in refs]
                 ).to_csv(data / "test.csv", index=False)
    rng = np.random.default_rng(5)
    with h5py.File(feats / "clotho_test.hdf5", "w") as f:
        for name in CLOTHO_CLIPS:
            f.create_dataset(Path(name).stem, data=(3 * rng.standard_normal((ENC_LEN, HIDDEN))).astype(np.float32))
    (feats / "features.txt").write_text("beats BEATs_x.pt pool=4 variant=first10 dataset=clotho\n")
    caches = tmp_path / "clotho_retrieval_laion"
    caches.mkdir()
    (caches / "retriever.txt").write_text(LAION + "\n")
    clotho_dev = ["water flows in a stream.", "a door slams shut.", "wind howls outside.", "a bird sings.",
                  "footsteps on gravel."]
    ac = ["a dog barks.", "a car passes by.", "people talk.", "a bell rings.", "rain falls."]
    for name, captions in (("clotho", clotho_dev), ("ac", ac)):
        (caches / f"retrieved_top4_ds-{name}_test.json").write_text(json.dumps(
            {Path(clip).stem: captions[i:i + 4] if i < 2 else captions[1:5] for i, clip in enumerate(CLOTHO_CLIPS)}))
    return {"run": run, "home_caches": home_caches, "csv": data / "test.csv", "feats": feats, "caches": caches,
            "clotho_dev": clotho_dev, "ac": ac}


def decode_kr(kr, world, *extra, datastore="clotho", out=None, cache_dir=None):
    out = out or kr["run"] / f"style_prior_clotho_first10_ds-{datastore}"
    args = ["--run", str(kr["run"]), "--sets", f"evaluation:{kr['csv']}:test", "--dataset", "clotho",
            "--dataset_feat_dir", str(kr["feats"]), "--home_check", world["sets"][0], "--output_dir", str(out),
            "--device", "cpu", "--no_score"]
    if datastore:
        args += ["--datastore", datastore]
    if cache_dir is not False:
        args += ["--dataset_cache_dir", str(cache_dir or kr["caches"])]
    decode.main([*args, *extra])
    return out


def record_prompts(monkeypatch):
    prompts = []
    real = decode.build_prompt

    def spy(captions, labels=None):
        prompt = real(captions, labels)
        prompts.append(prompt)
        return prompt
    monkeypatch.setattr(decode, "build_prompt", spy)
    return prompts


def test_a_retrieval_run_decodes_clotho_with_its_own_retrievers_caches(world, kr, clean_env, monkeypatch, capsys):
    prompts = record_prompts(monkeypatch)
    out = decode_kr(kr, world)
    printed = capsys.readouterr().out
    assert "val: plain decoding reproduces the run's own captions for 3 of 3 clips" in printed
    assert f"retrieval: {kr['caches']}, datastore ds-clotho ({LAION})" in printed
    clotho_prompts = prompts[3:]                       # the first three are the home check's AudioCaps clips
    assert len(clotho_prompts) == 3
    entries = json.loads((kr["caches"] / "retrieved_top4_ds-clotho_test.json").read_text())
    for prompt, clip in zip(clotho_prompts, (Path(c).stem for c in CLOTHO_CLIPS)):
        assert prompt.startswith("Similar audios sound like") and prompt.endswith("This audio sounds like")
        assert all(c in prompt for c in entries[clip][:3]) and entries[clip][3] not in prompt     # K=3 of 4
    assert all(c in "".join(prompts[:3]) for c in TRAIN[:3])           # the home check used the run's own caches
    preds = json.loads((out / "base" / "preds_evaluation.json").read_text())
    assert set(preds) == {"rain on roof", "old door", "bird, song"}
    record = (out / "inputs.txt").read_text().splitlines()
    assert f"DATASET_CACHE_DIR={kr['caches']}" in record and "DATASTORE=ds-clotho" in record
    assert f"RETRIEVER={LAION}" in record and f"CACHE_DIR={kr['home_caches']}" in record

    # The other datastore: its own folder, its own prompts.
    prompts.clear()
    decode_kr(kr, world, datastore="ac")
    assert len(prompts) == 6                                           # a new folder: the home check again, then Clotho
    assert all(any(c in p for c in kr["ac"]) and not any(c in p for c in kr["clotho_dev"]) for p in prompts[3:])
    # Never two datastores in one folder.
    with pytest.raises(SystemExit, match="holds results made with other inputs"):
        decode_kr(kr, world, datastore="ac", out=out)


def test_the_fusion_runs_on_a_retrieval_prompt(world, kr, style_lms, clean_env):
    out = decode_kr(kr, world, "--target_lm", style_lms["long"], "--prior", "none", "lm", "--prior_lm",
                    style_lms["all"], "--a", "0.3", "--b", "0.3", "--push", "0", "-1", "--eos_bias", "-2")
    for path in ("long/lm/preds_evaluation_a0.3_b0.3.json", "long/lm/preds_evaluation_a0.3_b0.3_eos-1.json",
                 "long/none/preds_evaluation_a0_b0.3.json", "length/preds_evaluation_eos-2.json"):
        assert len(json.loads((out / path).read_text())) == 3


def test_what_a_retrieval_run_needs_on_clotho(world, kr, clean_env, tmp_path):
    with pytest.raises(SystemExit, match="needs --dataset_cache_dir and --datastore"):
        decode_kr(kr, world, cache_dir=False)
    with pytest.raises(SystemExit, match="needs --dataset_cache_dir and --datastore"):
        decode_kr(kr, world, datastore=None)
    (tmp_path / "empty").mkdir()
    (tmp_path / "empty" / "retriever.txt").write_text(LAION + "\n")
    with pytest.raises(SystemExit, match="missing .*retrieved_top4_ds-clotho_test.json"):
        decode_kr(kr, world, cache_dir=tmp_path / "empty")
    # Another retriever's caches, or caches that do not say whose they are.
    (kr["caches"] / "retriever.txt").write_text("drcap-clap sha256=abc\n")
    with pytest.raises(SystemExit, match="was made with retriever 'drcap-clap sha256=abc'.*'laion/clap-htsat-unfused'"):
        decode_kr(kr, world)
    (kr["caches"] / "retriever.txt").unlink()
    with pytest.raises(SystemExit, match="decoded only with its own retriever"):
        decode_kr(kr, world)
    (kr["caches"] / "retriever.txt").write_text(LAION + "\n")
    (kr["home_caches"] / "clap.txt").unlink()
    with pytest.raises(SystemExit, match="trained on caches made with 'None'"):
        decode_kr(kr, world)
    (kr["home_caches"] / "clap.txt").write_text(LAION + "\n")
    # A clip without an entry.
    entries = json.loads((kr["caches"] / "retrieved_top4_ds-clotho_test.json").read_text())
    del entries["old door"]
    (kr["caches"] / "retrieved_top4_ds-clotho_test.json").write_text(json.dumps(entries))
    with pytest.raises(SystemExit, match="1 clips of .* have no entry in .* e.g. old door"):
        decode_kr(kr, world)
    # Deduplicated training caches.
    settings_txt = (kr["run"] / "settings.txt").read_text()
    (kr["run"] / "settings.txt").write_text(settings_txt.replace("CACHE_VARIANT=\n", "CACHE_VARIANT=_dedup\n"))
    with pytest.raises(SystemExit, match="'_dedup' caches"):
        decode_kr(kr, world)


def test_settings_and_checkpoint_must_agree_about_retrieval(world, kr, clean_env):
    config = json.loads((kr["run"] / "config.json").read_text())
    (kr["run"] / "config.json").write_text(json.dumps({**config, "rag": False}))
    with pytest.raises(SystemExit, match="settings.txt says K=3, but the checkpoint was trained without"):
        decode_kr(kr, world)
    assert not (kr["run"] / "style_prior_clotho_first10_ds-clotho").exists()


def test_a_run_without_retrieval_takes_no_caches(world, clean_env, tmp_path):
    run = tmp_path / "run"
    shutil.copytree(world["run"], run)
    (world["feats"] / "encoder.txt").write_text("beats BEATs_x.pt pool=4\n")
    feats = tmp_path / "f"
    feats.mkdir()
    (feats / "features.txt").write_text("beats BEATs_x.pt pool=4 variant=first10 dataset=clotho\n")
    base = ["--run", str(run), "--sets", f"evaluation:{world['data'] / 'test.csv'}:test", "--dataset", "clotho",
            "--dataset_feat_dir", str(feats), "--home_check", world["sets"][0], "--output_dir", str(tmp_path / "o"),
            "--no_score", "--device", "cpu"]
    with pytest.raises(SystemExit, match="trained without retrieval: --dataset_cache_dir and --datastore do not apply"):
        decode.main([*base, "--datastore", "clotho"])
    with pytest.raises(SystemExit, match="go with a --dataset other than the run's own"):
        decode.main(["--run", str(run), "--sets", *world["sets"], "--no_score", "--device", "cpu",
                     "--datastore", "clotho"])


# ---------- the jobs ----------

@pytest.fixture
def scratch(tmp_path):
    root = tmp_path / "recap"
    for name, k in (("c_paper_k0_beats-medium_s42", 0), ("a_paper_k3_beats-medium-official_s42", 3)):
        run = root / "runs" / name
        run.mkdir(parents=True)
        for f in ("model.safetensors", "config.json"):
            (run / f).write_text("")
        (run / "settings.txt").write_text(f"K={k}\nCACHE_K=4\nSEED=42\n")
    return root


K0, KR = "c_paper_k0_beats-medium_s42", "a_paper_k3_beats-medium-official_s42"


def test_retrieval_jobs_need_no_run(scratch):
    for retriever in ("laion", "drcap"):
        result = submit(f"retrieval-{retriever}", scratch, RUN="left-over")
        got = settings(result)
        assert got == {"STAGE": retriever, "SCRATCH_RECAP": str(scratch)}
        command = result.stdout.splitlines()[0]
        assert "--gres=gpu:a100:1" in command and "--time=03:00:00" in command
        assert command.endswith(" style_prior/phoenix_retrieval.sbatch")
    got = settings(submit("retrieval-drcap", scratch, DRCAP_DIR="/m", FEATURES_DRCAP="/f", CACHE_LIKE="/l"))
    assert (got["DRCAP_DIR"], got["FEATURES_DRCAP"], got["CACHE_LIKE"]) == ("/m", "/f", "/l")


def kr_files(scratch, split, retriever="laion", datastore="clotho"):
    feats = scratch / "features_beats_clotho_first10"
    feats.mkdir(exist_ok=True)
    (feats / f"clotho_{split}.hdf5").write_text("")
    (scratch / "clotho").mkdir(exist_ok=True)
    (scratch / "clotho" / f"{split}.csv").write_text("")
    caches = scratch / f"clotho_retrieval_{retriever}"
    caches.mkdir(exist_ok=True)
    (caches / f"retrieved_top4_ds-{datastore}_{split}.json").write_text("{}")


def test_a_retrieval_run_is_decoded_with_a_retriever_and_a_datastore(scratch):
    run = f"{scratch}/runs/{KR}"
    for missing, message in (({}, "set RETRIEVER to laion or drcap"), ({"RETRIEVER": "laion"}, "set DATASTORE to clotho or ac"),
                             ({"RETRIEVER": "bm25", "DATASTORE": "clotho"}, "set RETRIEVER"),
                             ({"RETRIEVER": "laion", "DATASTORE": "wavcaps"}, "set DATASTORE")):
        result = submit("clotho-decode", scratch, RUN=KR, VARIANT="first10", **missing)
        assert result.returncode != 0 and message in result.stderr
    got = settings(submit("clotho-decode", scratch, RUN=KR, VARIANT="first10", RETRIEVER="laion", DATASTORE="clotho"))
    assert got["DECODE_OUT"] == f"{run}/style_prior_clotho_first10_ds-clotho"
    assert got["DATASET_CACHE_DIR"] == f"{scratch}/clotho_retrieval_laion" and got["DATASTORE"] == "clotho"
    assert got["CONFIRM_ARGS"] == "--go 0.02 --stop 0.01 --fense_against length"
    assert (got["TARGETS"], got["PRIORS"]) == ("clotho long", "lm")
    # Arm C: AudioCaps captions as the datastore, plain decoding only.
    got = settings(submit("clotho-decode", scratch, RUN=KR, VARIANT="first10", RETRIEVER="drcap", DATASTORE="ac"))
    assert got["DECODE_OUT"] == f"{run}/style_prior_clotho_first10_ds-ac"
    assert got["DATASET_CACHE_DIR"] == f"{scratch}/clotho_retrieval_drcap"
    assert (got["TARGETS"], got["PRIORS"], got["EOS_BIAS"]) == ("", "", "")
    # A run without retrieval refuses them, and is decoded as before.
    refused = submit("clotho-decode", scratch, RUN=K0, VARIANT="first10", RETRIEVER="laion", DATASTORE="clotho")
    assert refused.returncode != 0 and "trained without retrieval: RETRIEVER and DATASTORE do not apply" in refused.stderr
    plain = settings(submit("clotho-decode", scratch, RUN=K0, VARIANT="first10"))
    assert plain["DECODE_OUT"] == f"{scratch}/runs/{K0}/style_prior_clotho_first10"
    assert not {"DATASET_CACHE_DIR", "DATASTORE", "CONFIRM_ARGS"} & set(plain)
    # Missing caches are named before anything is submitted.
    missing = submit("clotho-decode", scratch, RUN=KR, VARIANT="first10", RETRIEVER="laion", DATASTORE="clotho", DRY_RUN=0)
    assert missing.returncode != 0 and "run clotho-prepare first" in missing.stderr
    kr_files(scratch, "test")
    missing = submit("clotho-decode", scratch, RUN=KR, VARIANT="first10", RETRIEVER="laion", DATASTORE="ac", DRY_RUN=0)
    assert missing.returncode != 0
    assert f"no {scratch}/clotho_retrieval_laion/retrieved_top4_ds-ac_test.json: run style_prior/submit.sh retrieval-laion first" in missing.stderr


def test_stage3_tuning_and_confirming(scratch):
    run = f"{scratch}/runs/{KR}"
    result = submit("clotho-tune", scratch, RUN=KR, VARIANT="first10", RETRIEVER="laion", DATASTORE="clotho")
    got = settings(result)
    assert got["DECODE_OUT"] == f"{run}/style_prior_clotho_first10_ds-clotho_val"
    assert (got["A"], got["B"], got["PUSH"], got["PRIORS"], got["EOS_BIAS"]) == (
        "0.3 0.6 0.9", "0.3 0.6 0.9 1.2", "0 -1 -2 -3", "none lm", "-1 -2 -3 -4")     # the plan's 64 settings
    assert "--time=16:00:00" in result.stdout.splitlines()[0]
    command = submit("clotho-tune", scratch, "--time=20:00:00", RUN=KR, VARIANT="first10", RETRIEVER="laion",
                     DATASTORE="clotho").stdout.splitlines()[0]
    assert "--time=20:00:00" in command and "--time=16:00:00" not in command
    for job in ("clotho-tune", "clotho-confirm"):
        refused = submit(job, scratch, RUN=KR, VARIANT="first10", RETRIEVER="laion", DATASTORE="ac")
        assert refused.returncode != 0 and "tuning and confirming use DATASTORE=clotho" in refused.stderr
    result = submit("clotho-confirm", scratch, RUN=KR, VARIANT="first10", RETRIEVER="drcap", DATASTORE="clotho")
    assert "--time=03:00:00" in result.stdout.splitlines()[0]
    assert "--time=01:30:00" in submit("clotho-confirm", scratch, RUN=K0, VARIANT="first10").stdout.splitlines()[0]
    got = settings(result)
    assert got["TUNED"] == f"{scratch}/style_prior/clotho_tuned_first10_kr-drcap.json"
    assert got["DECODE_OUT"] == f"{run}/style_prior_clotho_first10_ds-clotho"
    assert got["CONFIRM_ARGS"] == "--go 0.02 --stop 0.01 --fense_against length"
    got = settings(submit("clotho-aac", scratch, RUN=KR, VARIANT="first10", RETRIEVER="laion", DATASTORE="clotho"))
    assert got["TUNED"] == f"{scratch}/style_prior/clotho_tuned_first10_kr-laion.json"
    got = settings(submit("clotho-aac", scratch, RUN=KR, VARIANT="first10", RETRIEVER="laion", DATASTORE="ac"))
    assert "TUNED" not in got and got["DECODE_OUT"] == f"{run}/style_prior_clotho_first10_ds-ac"
    got = settings(submit("clotho-fense", scratch, RUN=KR, VARIANT="first10", RETRIEVER="laion", DATASTORE="clotho",
                          SPLIT="val"))
    assert got["DECODE_OUT"] == f"{run}/style_prior_clotho_first10_ds-clotho_val"
    # The stage 2 jobs are unchanged.
    k0 = settings(submit("clotho-confirm", scratch, RUN=K0, VARIANT="first10"))
    assert k0["TUNED"] == f"{scratch}/style_prior/clotho_tuned_first10.json" and "CONFIRM_ARGS" not in k0


def test_what_reaches_a_stage3_job(scratch, tmp_path):
    """With a stand-in for sbatch that prints what the job would be given."""
    fake = tmp_path / "bin" / "sbatch"
    fake.parent.mkdir()
    fake.write_text("#!/bin/bash\nenv | grep -E '^(STAGE|DECODE_OUT|DATASET_CACHE_DIR|DATASTORE|CONFIRM_ARGS|TUNED)=' | sort\n")
    fake.chmod(0o755)
    path = f"{fake.parent}:{os.environ['PATH']}"
    kr_files(scratch, "val")
    left_over = dict(DATASET_CACHE_DIR="/left/over", CONFIRM_ARGS="--go 9", DRY_RUN=0, PATH=path)
    tune = submit("clotho-tune", scratch, RUN=KR, VARIANT="first10", RETRIEVER="laion", DATASTORE="clotho", **left_over)
    assert tune.returncode == 0, tune.stderr
    assert tune.stdout.split("\n")[:-1] == [
        "CONFIRM_ARGS=--go 0.02 --stop 0.01 --fense_against length", f"DATASET_CACHE_DIR={scratch}/clotho_retrieval_laion",
        f"DATASTORE=clotho", f"DECODE_OUT={scratch}/runs/{KR}/style_prior_clotho_first10_ds-clotho_val", "STAGE=decode"]
    kr_files(scratch, "test", retriever="laion", datastore="clotho")
    (scratch / "features_beats_clotho_first10" / "clotho_val.hdf5").write_text("")
    plain = submit("clotho-tune", scratch, RUN=K0, VARIANT="first10", **{**left_over, "DATASTORE": ""})
    assert plain.returncode == 0, plain.stderr
    assert plain.stdout.split("\n")[:-1] == [f"DECODE_OUT={scratch}/runs/{K0}/style_prior_clotho_first10_val", "STAGE=decode"]
    lms = submit("lms", scratch, RUN=K0, **left_over, DATASTORE="clotho")
    assert lms.returncode == 0 and lms.stdout.split() == ["STAGE=lms"]


def job_script(script, scratch, **env_vars):
    env = {k: v for k, v in os.environ.items() if k not in CLEARED + ["DATASET_CACHE_DIR", "DATASTORE", "CONFIRM_ARGS"]}
    env.update(DRY_RUN="1", SCRATCH_RECAP=str(scratch))
    env.update({k: str(v) for k, v in env_vars.items()})
    return subprocess.run(["bash", str(REPO_ROOT / "style_prior" / script)], env=env, capture_output=True, text=True,
                          cwd=REPO_ROOT)


def test_the_job_scripts_pass_the_retrieval_on(scratch):
    decode_job = job_script("phoenix_style_prior.sbatch", scratch, STAGE="decode", RUN_DIR=f"{scratch}/runs/{KR}",
                            DATASET="clotho", DATASET_FEAT_DIR="/f", DECODE_OUT="/o", TARGETS="", PRIORS="",
                            DATASET_CACHE_DIR="/caches", DATASTORE="clotho")
    assert decode_job.returncode == 0, decode_job.stderr
    assert "retrieval: /caches, datastore ds-clotho" in decode_job.stdout
    confirm = job_script("phoenix_style_prior.sbatch", scratch, STAGE="confirm", RUN_DIR=f"{scratch}/runs/{KR}",
                         TUNED="/t.json", CONFIRM_ARGS="--go 0.02 --stop 0.01 --fense_against length")
    assert "rule: --go 0.02 --stop 0.01 --fense_against length" in confirm.stdout
    text = (REPO_ROOT / "style_prior" / "phoenix_style_prior.sbatch").read_text()
    assert '--dataset_cache_dir "$DATASET_CACHE_DIR" --datastore "${DATASTORE:?set DATASTORE}"' in text
    assert 'python -m style_prior.confirm "$RESULTS" --tuned "$TUNED" ${CONFIRM_ARGS:-}' in text
    aac = (REPO_ROOT / "style_prior" / "phoenix_aac.sbatch").read_text()
    assert 'python -m style_prior.confirm "$RESULTS" --tuned "$TUNED" ${CONFIRM_ARGS:-}' in aac


def test_the_retrieval_job_script(scratch, tmp_path):
    for stage in ("laion", "drcap"):
        result = job_script("phoenix_retrieval.sbatch", scratch, STAGE=stage, DRCAP_DIR="/m")
        assert result.returncode == 0, result.stderr
        assert f"caches: {scratch}/clotho_retrieval_{stage}" in result.stdout
    assert f"training caches: {scratch}/features_drcap" in result.stdout
    assert "DRCap checkpoint: /m/DRCap/clap/best_model.pt  log: /m/DRCap/clap/logging/output.txt  text: /m/roberta-base" in result.stdout
    assert "STAGE must be laion or drcap" in job_script("phoenix_retrieval.sbatch", scratch, STAGE="bm25").stderr
    missing = job_script("phoenix_retrieval.sbatch", scratch, STAGE="laion", DRY_RUN="0")
    assert missing.returncode != 0 and f"missing {scratch}/clotho/train.csv" in missing.stderr
    for f in ("train.csv", "val.csv", "test.csv"):
        (scratch / "clotho").mkdir(exist_ok=True)
        (scratch / "clotho" / f).write_text("")
    (scratch / "features_unfused").mkdir()
    (scratch / "features_unfused" / "retrieved_top4_test.json").write_text("{}")
    missing = job_script("phoenix_retrieval.sbatch", scratch, STAGE="drcap", DRY_RUN="0", DRCAP_DIR=str(tmp_path / "m"))
    assert missing.returncode != 0 and "python -m style_prior.drcap_clap --download" in missing.stderr
