"""Assemble the folder of the Hugging Face Space that serves the page.

    python -m demo.build_space --out <new folder> [--assets <assets folder>]

The Space gets only what the page runs: demo/app.py and every project file
it imports, directly or through others (found by reading the import
statements), the list of AudioSet class names, the licence texts of the code
taken from BEATs and torchaudio, and four files written here:

    app.py             starts the page; names the model repo that holds the assets
    README.md          the Space's settings (Gradio and Python version) and a short text
    requirements.txt   the packages to install, pinned as the project pins them
    packages.txt       system packages (ffmpeg, for uploads that are not wav)

No weights, audio, tests, cluster scripts or training code go into it. The
Space downloads the assets folder (demo/prepare_assets.py) from a private
model repo when it starts, using the HF_TOKEN secret.

With --assets, the folder is checked first, and the base model of the Qwen
run is listed in the Space's settings so that it is downloaded when the Space
is built instead of each time it wakes.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import shutil
import sys
from pathlib import Path

from demo.settings import ASSETS_REPO

REPO_ROOT = Path(__file__).resolve().parent.parent
ENTRY = "demo/app.py"
# Files that go along with the copied code but that no import statement shows:
# the names of the AudioSet classes (read by data/extract_beats_features.py,
# label_names), and the licence texts that the code taken from BEATs and
# torchaudio in model/beats/ points to.
DATA_FILES = ("data/audioset_labels.csv", "model/beats/LICENSE.beats", "model/beats/LICENSE.torchaudio")

# What the Space runs on. ZeroGPU supports a fixed list of PyTorch and Python
# versions (https://huggingface.co/docs/hub/spaces-zerogpu, read 2026-11-29):
# PyTorch 2.8.0, 2.9.1, 2.10.0, 2.11.0, 2.12.1, 2.13.0; Python 3.10.13, 3.12.12.
SPACE_TORCH = "2.13.0"
SPACE_PYTHON = "3.12"
# The Gradio the page was tested with; the newest one needs a huggingface_hub
# that transformers 4.45.2 does not accept.
SPACE_GRADIO = "6.17.3"

# Installed on the Space. Gradio and spaces come with the Space itself.
REQUIREMENTS = f"""\
# Written by demo/build_space.py. Same pins as the project's requirements.txt;
# torch is the newest version ZeroGPU supports.
torch=={SPACE_TORCH}
transformers==4.45.2
peft==0.13.2
accelerate>=0.26
huggingface_hub<1.0
safetensors
numpy
pandas
h5py
tqdm
librosa
soundfile
"""
PROVIDED = {"gradio", "spaces"}
PACKAGES = "ffmpeg\nlibsndfile1\n"

APP = '''\
"""Entry point of the Space. Written by demo/build_space.py; the page is demo/app.py."""
import os

# The private model repo that holds the weights and the example clips (read with the HF_TOKEN secret).
os.environ.setdefault("DEMO_ASSETS_REPO", "{assets_repo}")

from demo.app import main  # noqa: E402  (imports spaces before torch, as ZeroGPU needs)

main([])
'''

README = '''\
---
title: Audio captioning demo
emoji: 🎧
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: "{gradio}"
python_version: "{python}"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Two audio captioning models, side by side
{preload}---

# Audio captioning demo

Record or upload a short clip and two captioning models describe what they
hear. Both listen through a BEATs audio encoder and were trained on AudioCaps.
One writes with GPT-2 medium, the other with Qwen2.5-1.5B.

This folder is written by `demo/build_space.py` in the project's repository;
change the code there, not here.
'''


def imported_files(path: Path, root: Path) -> set[str]:
    """The project files a Python file imports (anywhere in it), as paths under root."""
    found: set[str] = set()

    def add(module: str) -> bool:
        base = root.joinpath(*module.split("."))
        for candidate in (base.with_suffix(".py"), base / "__init__.py"):
            if candidate.is_file():
                found.add(candidate.relative_to(root).as_posix())
                return True
        return False

    package = path.parent.relative_to(root).parts
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                for i in range(1, len(parts) + 1):          # a.b.c also runs a/__init__.py and a/b/__init__.py
                    add(".".join(parts[:i]))
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = list(package[:len(package) - (node.level - 1)])
            else:
                base = []
            parts = base + (node.module.split(".") if node.module else [])
            for i in range(1, len(parts) + 1):
                add(".".join(parts[:i]))
            for alias in node.names:                        # from a.b import c: c may be a module
                add(".".join(parts + [alias.name]))
    return found


def closure(entry: str = ENTRY, root: Path = REPO_ROOT) -> list[str]:
    """entry and every project file it imports, directly or through others."""
    seen, todo = set(), [entry]
    while todo:
        current = todo.pop()
        if current in seen:
            continue
        seen.add(current)
        todo.extend(imported_files(root / current, root) - seen)
    return sorted(seen)


def third_party(files: list[str], root: Path = REPO_ROOT) -> set[str]:
    """Top-level names of the packages those files import when they are loaded
    (imports inside functions are not counted)."""
    names: set[str] = set()

    def module_level(tree: ast.AST):
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                yield node
            yield from module_level(node)

    for f in files:
        for node in module_level(ast.parse((root / f).read_text())):
            if isinstance(node, ast.Import):
                tops = [alias.name.split(".")[0] for alias in node.names]
            else:
                tops = [node.module.split(".")[0]] if node.module and not node.level else []
            for top in tops:
                if top not in sys.stdlib_module_names and not (root / top).is_dir() \
                        and not (root / f"{top}.py").is_file():
                    names.add(top)
    return names


def base_models(assets: Path) -> list[str]:
    """Hub names of the base models the assets' runs need downloaded."""
    info = json.loads((assets / "assets.json").read_text())
    names = []
    for folder, model in info.get("models", {}).items():
        base = model.get("base")
        if not base:
            continue
        if os.path.isabs(base) or os.path.isdir(base):
            raise SystemExit(f"{folder} in {assets} was trained on a base model in a local folder ({base}); "
                             "a Space can only download a base model named by its Hugging Face name")
        names.append(base)
    return names


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Assemble the Hugging Face Space folder of the demo.")
    p.add_argument("--out", required=True, help="The folder to make (must not exist, or be empty)")
    p.add_argument("--assets", default=None, help="The assets folder the Space will serve, to check it first")
    p.add_argument("--assets_repo", default=ASSETS_REPO,
                   help=f"The model repo the assets are uploaded to (default {ASSETS_REPO})")
    args = p.parse_args(argv)

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; remove it or give another --out")
    preload = ""
    if args.assets:
        from demo.assets import check_assets            # needs torch; the rest of this file does not
        bases = base_models(check_assets(Path(args.assets)))
        if bases:
            preload = "preload_from_hub:\n" + "".join(f"  - {b}\n" for b in bases)
    else:
        print("note: no --assets given, so the assets folder was not checked and no base model is preloaded")

    files = closure()
    for f in [*files, *DATA_FILES]:
        (out / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / f, out / f)
    (out / "app.py").write_text(APP.format(assets_repo=args.assets_repo))
    (out / "README.md").write_text(README.format(gradio=SPACE_GRADIO, python=SPACE_PYTHON, preload=preload))
    (out / "requirements.txt").write_text(REQUIREMENTS)
    (out / "packages.txt").write_text(PACKAGES)
    print(f"DONE: {out}: {len(files) + len(DATA_FILES)} project files and app.py, README.md, requirements.txt, packages.txt. "
          f"Assets are read from {args.assets_repo}.")


if __name__ == "__main__":
    main()
