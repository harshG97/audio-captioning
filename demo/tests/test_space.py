"""The Space folder: what goes into it, and that it runs on its own."""
import json
import os
import shutil
import subprocess
import sys

import pytest

from demo import build_space
from demo.settings import ASSETS_REPO, SPACE_REPO

from .conftest import REPO_ROOT

WRITTEN = ["README.md", "app.py", "packages.txt", "requirements.txt"]


def hub_named(assets, tmp_path, base="Qwen/Qwen2.5-1.5B"):
    """A copy of the assets whose record names the Qwen base model as the real folder does."""
    copy = tmp_path / "assets_hub"
    shutil.copytree(assets, copy)
    info = json.loads((copy / "assets.json").read_text())
    info["models"]["qwen"]["base"] = base
    (copy / "assets.json").write_text(json.dumps(info))
    return copy


@pytest.fixture(scope="module")
def space(tmp_path_factory):
    out = tmp_path_factory.mktemp("space") / "space"
    build_space.main(["--out", str(out)])
    return out


def files_of(folder):
    return sorted(f.relative_to(folder).as_posix() for f in folder.rglob("*") if f.is_file())


def test_settings_name_the_two_repos():
    assert ASSETS_REPO == "harshg97/audio-captioning-weights" and SPACE_REPO == "harshg97/audio-captioning-demo"


def test_folder_holds_the_page_what_it_imports_and_four_written_files(space):
    files = files_of(space)
    assert [f for f in files if "/" not in f] == sorted(WRITTEN + ["evaluate.py"])
    for needed in ("demo/app.py", "demo/assets.py", "demo/audio.py", "demo/caption.py", "demo/models.py",
                   "demo/settings.py", "demo/summary.py", "data/extract_beats_features.py",
                   "data/build_sound_labels.py", "model/prefix_lm.py", "model/recap.py", "model/beats/BEATs.py",
                   "retrieval/prompt_builder.py"):
        assert needed in files
    for f in files:                                 # copies, byte for byte
        if f not in WRITTEN:
            assert (space / f).read_bytes() == (REPO_ROOT / f).read_bytes()


def test_nothing_else_goes_into_the_folder(space):
    files = files_of(space)
    assert not [f for f in files if "test" in f or f.endswith((".sbatch", ".sh", ".json", ".wav", ".pt",
                                                                ".safetensors", ".ipynb", ".md")) and f != "README.md"]
    assert [f for f in files if f.endswith(".csv")] == ["data/audioset_labels.csv"]      # class names, no captions
    for left_out in ("style_prior", "demo/prepare_assets.py", "demo/check_against_run.py", "demo/build_space.py",
                     "train.py"):
        assert not [f for f in files if f.startswith(left_out)]
    assert all(f.endswith(".py") for f in files if f not in WRITTEN and f not in build_space.DATA_FILES)


def test_licence_texts_of_the_code_taken_from_others_go_along(space):
    """Every licence file the copied files point to is in the folder, next to them."""
    import re
    pointed = set()
    for f in files_of(space):
        if f.endswith(".py") and f not in WRITTEN:
            for name in re.findall(r"see (LICENSE[.\w]*)", (space / f).read_text()):
                pointed.add((f.rsplit("/", 1)[0], name.rstrip(".")))
    assert ("model/beats", "LICENSE.torchaudio") in pointed
    for folder, name in pointed:
        candidates = [name] if name != "LICENSE" else ["LICENSE", "LICENSE.beats"]
        assert any((space / folder / c).is_file() for c in candidates), (folder, name)
    assert "MIT License" in (space / "model/beats/LICENSE.beats").read_text()


def test_closure_follows_imports_inside_functions_and_packages(tmp_path):
    (tmp_path / "pkg" / "sub").mkdir(parents=True)
    (tmp_path / "pkg" / "__init__.py").write_text("")
    (tmp_path / "pkg" / "a.py").write_text("from . import b\nfrom .sub import c\nimport os\n")
    (tmp_path / "pkg" / "b.py").write_text("def f():\n    import lazy\n    from far.away import thing\n")
    (tmp_path / "pkg" / "sub" / "c.py").write_text("from .. import e\nfrom ..other import g\nimport numpy\n")
    (tmp_path / "pkg" / "e.py").write_text("")
    (tmp_path / "pkg" / "other").mkdir()
    (tmp_path / "pkg" / "other" / "g.py").write_text("")
    (tmp_path / "lazy.py").write_text("import pkg.sub.d as d\n")
    (tmp_path / "pkg" / "sub" / "d.py").write_text("")
    (tmp_path / "far").mkdir()
    (tmp_path / "far" / "away.py").write_text("thing = 1\n")
    (tmp_path / "unused.py").write_text("")
    (tmp_path / "start.py").write_text("from pkg import a\n")
    assert build_space.closure("start.py", tmp_path) == [
        "far/away.py", "lazy.py", "pkg/__init__.py", "pkg/a.py", "pkg/b.py", "pkg/e.py", "pkg/other/g.py",
        "pkg/sub/c.py", "pkg/sub/d.py", "start.py"]
    assert build_space.third_party(["pkg/a.py", "pkg/sub/c.py", "pkg/b.py"], tmp_path) == {"numpy"}


def test_requirements_cover_what_the_copied_files_import(space):
    files = [f for f in files_of(space) if f.endswith(".py") and f != "app.py"]
    imported = build_space.third_party(files)
    listed = {line.split("=")[0].split("<")[0].split(">")[0].strip()
              for line in (space / "requirements.txt").read_text().splitlines() if line and not line.startswith("#")}
    assert imported - build_space.PROVIDED <= listed, sorted(imported - build_space.PROVIDED - listed)
    assert {"gradio", "spaces"} <= imported and not ({"gradio", "spaces"} & listed)


def test_pins_are_the_projects_and_versions_are_ones_zerogpu_supports(space):
    requirements = (space / "requirements.txt").read_text().splitlines()
    project = (REPO_ROOT / "requirements.txt").read_text().splitlines()
    for pin in ("transformers==4.45.2", "peft==0.13.2"):
        assert pin in requirements and pin in project
    assert f"torch=={build_space.SPACE_TORCH}" in requirements and "huggingface_hub<1.0" in requirements
    assert build_space.SPACE_TORCH in ("2.8.0", "2.9.1", "2.10.0", "2.11.0", "2.12.1", "2.13.0")
    assert build_space.SPACE_PYTHON in ("3.10", "3.12")
    page_needs = (REPO_ROOT / "demo" / "requirements.txt").read_text()
    assert "gradio>=6,<7" in page_needs and build_space.SPACE_GRADIO.startswith("6.")
    assert (space / "packages.txt").read_text().split() == ["ffmpeg", "libsndfile1"]


def test_readme_holds_the_spaces_settings(space):
    text = (space / "README.md").read_text()
    assert text.startswith("---\n")
    head = dict(line.split(": ", 1) for line in text.split("---\n")[1].splitlines())
    assert head["sdk"] == "gradio" and head["app_file"] == "app.py" and head["license"] == "apache-2.0"
    assert head["sdk_version"] == f'"{build_space.SPACE_GRADIO}"' and head["python_version"] == '"3.12"'
    assert len(head["short_description"]) <= 60 and "preload_from_hub" not in text
    assert "—" not in text


def test_assets_are_checked_and_the_base_model_is_preloaded(assets, tmp_path, capsys):
    out = tmp_path / "space"
    build_space.main(["--out", str(out), "--assets", str(hub_named(assets, tmp_path))])
    head = (out / "README.md").read_text().split("---\n")[1]
    assert "preload_from_hub:\n  - Qwen/Qwen2.5-1.5B\n" in head and head.endswith("\n")
    assert "note: no --assets" not in capsys.readouterr().out
    assert len(files_of(out)) == len(build_space.closure()) + len(build_space.DATA_FILES) + 4


def test_a_base_model_in_a_local_folder_is_refused(assets, tmp_path):
    with pytest.raises(SystemExit, match="base model in a local folder"):
        build_space.main(["--out", str(tmp_path / "space"), "--assets", str(assets)])
    assert not (tmp_path / "space").exists()


def test_unfinished_assets_and_a_folder_in_use_are_refused(assets, tmp_path):
    with pytest.raises(SystemExit, match="not a finished assets folder"):
        build_space.main(["--out", str(tmp_path / "space"), "--assets", str(tmp_path)])
    (tmp_path / "used").mkdir()
    (tmp_path / "used" / "notes.txt").write_text("mine")
    with pytest.raises(SystemExit, match="is not empty"):
        build_space.main(["--out", str(tmp_path / "used")])
    assert files_of(tmp_path / "used") == ["notes.txt"]


def test_app_names_the_assets_repo_without_overriding_the_environment(space, tmp_path):
    text = (space / "app.py").read_text()
    assert f'os.environ.setdefault("DEMO_ASSETS_REPO", "{ASSETS_REPO}")' in text
    assert text.index("setdefault") < text.index("from demo.app import main")
    other = tmp_path / "space"
    build_space.main(["--out", str(other), "--assets_repo", "someone/else"])
    assert 'setdefault("DEMO_ASSETS_REPO", "someone/else")' in (other / "app.py").read_text()


DRIVER = '''
import json, os, runpy, sys
import gradio as gr
launched = {}
def launch(self, **kwargs):
    launched["page"], launched["kwargs"] = self, kwargs
gr.Blocks.launch = launch
sys.argv = ["app.py"]
runpy.run_path("app.py", run_name="__main__")
page = launched["page"]
caption = [f.fn for f in page.fns.values() if f.api_name == "caption"][0]
here = os.getcwd() + os.sep
project = sorted(m.__file__ for m in list(sys.modules.values())
                 if getattr(m, "__file__", None) and os.sep + "site-packages" + os.sep not in m.__file__
                 and (m.__name__.split(".")[0] in ("demo", "data", "model", "retrieval", "evaluate", "style_prior")))
print("RESULT " + json.dumps({"text": caption(sys.argv_clip), "project": project, "here": here,
                              "repo": os.environ.get("DEMO_ASSETS_REPO"), "kwargs": sorted(launched["kwargs"])}))
'''


def test_the_folder_runs_on_its_own_and_captions_as_the_repo_does(space, assets, world, loaded, tmp_path):
    """Started from inside the Space folder, with the repo nowhere on the path."""
    pytest.importorskip("gradio")
    from demo import app
    from demo.settings import LENGTH_PENALTY
    clip = str(world["audio"] / "fff_20.wav")
    driver = tmp_path / "driver.py"
    driver.write_text(DRIVER.replace("sys.argv_clip", repr(clip)))
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "DEMO_ASSETS_REPO", "SPACES_ZERO_GPU")}
    env["DEMO_ASSETS"] = str(assets)
    result = subprocess.run([sys.executable, "-P", str(driver)], cwd=space, env={**env, "PYTHONPATH": str(space)},
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-3000:]
    out = json.loads([l for l in result.stdout.splitlines() if l.startswith("RESULT ")][0][7:])
    assert out["project"] and all(f.startswith(str(space) + os.sep) for f in out["project"]), out["project"]
    assert out["repo"] == ASSETS_REPO
    assert out["text"] == app.make_captioner(*loaded, LENGTH_PENALTY)(clip)
    assert "css" in out["kwargs"] and "max_file_size" in out["kwargs"]
