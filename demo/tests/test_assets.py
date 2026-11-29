"""The assets folder: built from the runs, loaded by the page."""
import json
import os
import shutil
import subprocess

import pytest
import torch

from demo import assets as demo_assets
from demo.audio import load_audio
from demo.caption import describe
from demo.settings import EXAMPLE_CLIPS, LENGTH_PENALTY, MODELS, RUNS

from .conftest import EXAMPLES, REPO_ROOT, build_assets

NAMES = [name for name, _ in MODELS]


def own(world, run, penalty="1"):
    path = world[run] / ("preds_test.json" if penalty == "0" else f"decode/preds_test_lp{penalty}.json")
    return json.loads(path.read_text())


def test_settings_name_two_models_and_three_examples():
    assert [folder for _, folder in MODELS] == list(RUNS) == ["gpt2-medium", "qwen"]
    assert len(EXAMPLE_CLIPS) == len(set(EXAMPLE_CLIPS)) == 3 and LENGTH_PENALTY == 1.0


def test_folder_holds_what_the_page_loads_and_nothing_from_the_cluster(assets, world):
    files = sorted(str(f.relative_to(assets)) for f in assets.rglob("*") if f.is_file())
    assert "assets.json" in files and "beats/tiny_beats.pt" in files and "beats/encoder.txt" in files
    for folder in ("gpt2-medium", "qwen"):
        assert {f"{folder}/config.json", f"{folder}/model.safetensors", f"{folder}/tokenizer.json"} <= set(files)
    assert [f for f in files if f.startswith("examples/")] == sorted(
        ["examples/examples.json", *(f"examples/{c}.wav" for c in EXAMPLES)])
    # no captions of the runs, no settings with cluster paths
    assert not [f for f in files if "preds" in f or "settings.txt" in f or "metrics" in f]
    assert (assets / "beats" / "encoder.txt").read_text() == "beats tiny_beats.pt pool=4\n"


def test_info_says_what_it_was_made_from(assets, world):
    info = demo_assets.read_info(assets)
    assert info["length_penalty"] == LENGTH_PENALTY and info["examples"] == list(EXAMPLES)
    base = json.loads((world["prefix"] / "config.json").read_text())["llm_name"]
    assert info["models"] == {"gpt2-medium": {"name": NAMES[0], "run": world["xattn"].name},
                              "qwen": {"name": NAMES[1], "run": world["prefix"].name,
                                       "base": base, "base_revision": None}}
    assert info["beats"] == {"checkpoint": "tiny_beats.pt", "pool": 4}


def test_models_load_from_the_copy_under_the_page_names_in_page_order(loaded):
    beats, captioners = loaded
    assert list(captioners) == NAMES
    assert [c.name for c in captioners.values()] == NAMES
    assert type(captioners[NAMES[0]].model).__name__ == "RECAP"
    assert type(captioners[NAMES[1]].model).__name__ == "AudioPrefixLM"


def test_stored_examples_are_the_runs_own_captions_at_the_page_penalty(assets, world):
    examples = demo_assets.load_examples(assets)
    assert [e["clip"] for e in examples] == list(EXAMPLES)
    differs_from_penalty_0 = 0
    for e in examples:
        assert e["file"] == str(assets / "examples" / f"{e['clip']}.wav")
        for name, run in zip(NAMES, ("xattn", "prefix")):
            assert e["rows"][0]["captions"][name] == own(world, run)[e["clip"]]["prediction"]
            differs_from_penalty_0 += e["rows"][0]["captions"][name] != own(world, run, "0")[e["clip"]]["prediction"]
    assert differs_from_penalty_0, "the tiny models caption the same at penalties 0 and 1: the test shows nothing"


def test_the_copy_captions_any_clip_as_the_runs_do(assets, loaded, world):
    beats, captioners = loaded
    for clip in ("aaa_0", "eee_0", "fff_20"):
        waveform, _ = load_audio(str(world["audio"] / f"{clip}.wav"))
        rows = describe(waveform, beats, captioners, LENGTH_PENALTY)
        for name, run in zip(NAMES, ("xattn", "prefix")):
            assert rows[0]["captions"][name] == own(world, run)[clip]["prediction"]


def test_examples_are_captioned_with_the_copy_not_with_the_runs(world, tmp_path, monkeypatch):
    """So that a file the copy lacks shows here, not on the Space."""
    import demo.prepare_assets as prepare
    seen = []
    real = prepare.load_models
    def spy(folder, device):
        seen.append(folder)
        return real(folder, device)
    monkeypatch.setattr(prepare, "load_models", spy)
    monkeypatch.setattr(prepare, "RUN_FILES", tuple(f for f in prepare.RUN_FILES if f != "model.safetensors"))
    with pytest.raises(SystemExit, match="broken/gpt2-medium has no model.safetensors"):
        build_assets(world, tmp_path / "broken")
    assert seen == [tmp_path / "broken"] and not (tmp_path / "broken" / "assets.json").exists()


def test_example_audio_is_the_original_file(assets, world):
    for clip in EXAMPLES:
        assert (assets / "examples" / f"{clip}.wav").read_bytes() == (world["audio"] / f"{clip}.wav").read_bytes()


def test_examples_not_captioned_as_in_the_run_leave_the_folder_unfinished(world, tmp_path, capsys):
    """Other audio under an example's name: the caption no longer matches the run's."""
    audio = tmp_path / "audio"
    shutil.copytree(world["audio"], audio)
    shutil.copy(world["audio"] / "aaa_0.wav", audio / "bbb_30.wav")
    world2 = dict(world, audio=audio)
    with pytest.raises(SystemExit, match="FAILED, the examples are not captioned as the runs captioned them"):
        build_assets(world2, tmp_path / "out")
    assert not (tmp_path / "out" / "assets.json").exists()
    with pytest.raises(SystemExit, match="not a finished assets folder"):
        demo_assets.check_assets(tmp_path / "out")


def test_swapped_runs_are_caught_by_the_examples(world, tmp_path):
    import demo.prepare_assets as prepare
    # the prefix run's stored captions are not what the cross-attention weights write
    mixed = tmp_path / "mixed"
    shutil.copytree(world["xattn"], mixed)
    shutil.copy(world["prefix"] / "decode" / "preds_test_lp1.json", mixed / "decode" / "preds_test_lp1.json")
    with pytest.raises(SystemExit, match="FAILED"):
        prepare.main(["--runs", f"gpt2-medium={mixed}", f"qwen={world['prefix']}", "--audio_dir", str(world["audio"]),
                      "--beats_checkpoint", world["beats"], "--out", str(tmp_path / "out"),
                      "--clips", *EXAMPLES, "--device", "cpu"])


@pytest.mark.parametrize("more, message", [
    (["--length_penalty", "2"], "preds_test_lp2.json not found"),
    (["--clips", "zzz_0"], "no zzz_0.wav"),
    (["--runs", "gpt3=somewhere"], "FOLDER=RUN"),
    (["--beats_checkpoint", "/x/other.pt"], "were made with tiny_beats.pt, not other.pt"),
])
def test_prepare_refuses_before_copying(world, tmp_path, more, message):
    with pytest.raises(SystemExit, match=message):
        build_assets(world, tmp_path / "out", *more)
    assert not (tmp_path / "out").exists()


def test_prepare_refuses_a_folder_that_is_not_empty(world, tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "notes.txt").write_text("mine")
    with pytest.raises(SystemExit, match="is not empty"):
        build_assets(world, tmp_path / "out")
    assert (tmp_path / "out" / "notes.txt").read_text() == "mine"


def test_prepare_refuses_a_clip_without_a_stored_caption(world, tmp_path):
    audio = tmp_path / "audio"
    shutil.copytree(world["audio"], audio)
    shutil.copy(audio / "aaa_0.wav", audio / "new_0.wav")
    with pytest.raises(SystemExit, match="new_0 is not among the test captions"):
        build_assets(dict(world, audio=audio), tmp_path / "out", "--clips", "new_0")


def test_default_runs_are_looked_up_under_scratch(world, tmp_path):
    import demo.prepare_assets as prepare
    with pytest.raises(SystemExit) as error:
        prepare.main(["--audio_dir", str(world["audio"]), "--beats_checkpoint", world["beats"],
                      "--out", str(tmp_path / "out"), "--scratch", str(world["scratch"])])
    assert str(world["scratch"] / "runs" / RUNS["gpt2-medium"]) in str(error.value)


def test_find_assets_reads_the_environment(assets, tmp_path, monkeypatch):
    monkeypatch.delenv("DEMO_ASSETS", raising=False)
    monkeypatch.delenv("DEMO_ASSETS_REPO", raising=False)
    with pytest.raises(SystemExit, match="set DEMO_ASSETS"):
        demo_assets.find_assets()
    monkeypatch.setenv("DEMO_ASSETS", str(assets))
    assert demo_assets.find_assets() == assets
    monkeypatch.setenv("DEMO_ASSETS", str(tmp_path))
    with pytest.raises(SystemExit, match="not a finished assets folder"):
        demo_assets.find_assets()


def test_find_assets_downloads_a_repo_with_the_token(assets, monkeypatch):
    import huggingface_hub
    asked = {}
    def fake(**kwargs):
        asked.update(kwargs)
        return str(assets)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    monkeypatch.delenv("DEMO_ASSETS", raising=False)
    monkeypatch.setenv("DEMO_ASSETS_REPO", "someone/weights")
    monkeypatch.setenv("HF_TOKEN", "secret")
    assert demo_assets.find_assets() == assets
    assert asked == {"repo_id": "someone/weights", "repo_type": "model", "token": "secret"}


def test_a_folder_missing_a_models_weights_is_refused(assets, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(assets, copy)
    (copy / "qwen" / "model.safetensors").unlink()
    with pytest.raises(SystemExit, match="has no qwen/model.safetensors"):
        demo_assets.check_assets(copy)


def test_a_listed_example_without_its_audio_is_refused(assets, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(assets, copy)
    (copy / "examples" / f"{EXAMPLES[1]}.wav").unlink()
    with pytest.raises(SystemExit, match="which is missing"):
        demo_assets.load_examples(copy)
    shutil.rmtree(copy / "examples")
    assert demo_assets.load_examples(copy) == []


def test_a_base_model_in_a_local_folder_is_pointed_out(world, tmp_path, capsys):
    build_assets(world, tmp_path / "out")
    out = capsys.readouterr().out
    assert "note: qwen was trained on a base model in a local folder" in out and "gpt2-medium was" not in out
    assert "DONE:" in out and "3 examples captioned as in the runs, length penalty 1." in out


def test_the_gpt2_copy_needs_nothing_outside_its_folder(assets, world, tmp_path):
    """Its config still names the folders it was built from; loading must not go there."""
    from demo.models import Captioner
    copy = tmp_path / "gpt2-medium"
    shutil.copytree(assets / "gpt2-medium", copy)
    config = json.loads((copy / "config.json").read_text())
    named = [config["encoder"]["_name_or_path"], config["decoder"]["_name_or_path"]]
    assert all(n.startswith("/") for n in named)
    config["encoder"]["_name_or_path"] = config["decoder"]["_name_or_path"] = "/nonexistent/elsewhere"
    (copy / "config.json").write_text(json.dumps(config))
    captioner = Captioner(str(copy), torch.device("cpu"))
    beats = demo_assets.load_models(assets, torch.device("cpu"))[0]
    waveform, _ = load_audio(str(world["audio"] / "bbb_30.wav"))
    rows = describe(waveform, beats, {"m": captioner}, LENGTH_PENALTY)
    assert rows[0]["captions"]["m"] == own(world, "xattn")["bbb_30"]["prediction"]


# ---------------------------------------------------------------- the Slurm job

def job(world, **env_vars):
    env = {k: v for k, v in os.environ.items()
           if k not in ("OUT", "GPT2_RUN", "QWEN_RUN", "AUDIO_DIR", "BEATS_CKPT", "CLIPS", "DRY_RUN",
                        "SLURM_SUBMIT_DIR")}
    env.update(DRY_RUN="1", SCRATCH_RECAP=str(world["scratch"]), PROJ=str(world["root"]), FEAT_DIR="/left/over")
    env.update({k: str(v) for k, v in env_vars.items()})
    return subprocess.run(["bash", str(REPO_ROOT / "demo" / "phoenix_assets.sbatch")], env=env,
                          capture_output=True, text=True, cwd=REPO_ROOT)


def test_job_script_says_what_it_will_build(world, tmp_path):
    result = job(world, AUDIO_DIR=world["audio"], BEATS_CKPT=world["beats"])
    assert result.returncode == 0, result.stderr
    assert f"out: {world['scratch']}/demo_assets" in result.stdout
    assert "runs: the two in demo/settings.py" in result.stdout
    named = job(world, AUDIO_DIR=world["audio"], BEATS_CKPT=world["beats"], OUT=tmp_path / "new",
                GPT2_RUN="some_run", QWEN_RUN="/a/path")
    assert f"out: {tmp_path}/new" in named.stdout and "runs: gpt2-medium=some_run qwen=/a/path" in named.stdout
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("env_vars, message", [
    ({"AUDIO_DIR": "/tmp"}, "set BEATS_CKPT"),
    ({"AUDIO_DIR": "/nowhere", "BEATS_CKPT": "/nowhere/beats.pt"}, "no audio folder"),
    ({"AUDIO_DIR": "/tmp", "BEATS_CKPT": "/nowhere/beats.pt"}, "no BEATs checkpoint"),
])
def test_job_script_refuses(world, env_vars, message):
    result = job(world, **env_vars)
    assert result.returncode != 0 and message in result.stderr


def test_job_script_refuses_a_folder_that_is_not_empty(world, tmp_path):
    (tmp_path / "notes.txt").write_text("mine")
    result = job(world, AUDIO_DIR=world["audio"], BEATS_CKPT=world["beats"], OUT=tmp_path)
    assert result.returncode != 0 and "is not empty" in result.stderr
    (tmp_path / "empty").mkdir()
    assert job(world, AUDIO_DIR=world["audio"], BEATS_CKPT=world["beats"], OUT=tmp_path / "empty").returncode == 0


def test_job_script_builds_a_folder_the_page_can_load(world, tmp_path):
    out = tmp_path / "assets"
    result = job(world, DRY_RUN="0", SKIP_CONDA="1", ALLOW_CPU="1", AUDIO_DIR=world["audio"],
                 BEATS_CKPT=world["beats"], OUT=out, GPT2_RUN=world["xattn"].name, QWEN_RUN=f"{world['prefix']}/",
                 CLIPS="fff_20 bbb_30")
    assert result.returncode == 0, result.stderr[-2000:]
    assert "DONE:" in result.stdout and "2 examples captioned as in the runs" in result.stdout
    assert demo_assets.check_assets(out) == out
    assert [e["clip"] for e in demo_assets.load_examples(out)] == ["fff_20", "bbb_30"]
    info = demo_assets.read_info(out)
    assert info["models"]["gpt2-medium"]["run"] == world["xattn"].name
    assert info["models"]["qwen"]["run"] == world["prefix"].name
