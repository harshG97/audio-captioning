"""The assets folder: everything the page needs besides the code.

    <assets>/
      assets.json                 what it was made from, and the length penalty
      beats/<checkpoint>.pt       the BEATs checkpoint
      beats/encoder.txt           the checkpoint's name and the pooling
      gpt2-medium/                config, weights and tokenizer of the run
      qwen/                       the same for the prefix run (trained parts only;
                                  the base model comes from the Hugging Face Hub)
      examples/examples.json      the example clips and their captions
      examples/<clip id>.wav

demo/prepare_assets.py builds it on the cluster and writes assets.json last,
so a folder without that file is unfinished and is refused. The page finds the
folder through DEMO_ASSETS (a path) or DEMO_ASSETS_REPO (a Hugging Face model
repo, read with HF_TOKEN when it is private).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch

from demo.models import Beats, Captioner, read_encoder
from demo.settings import MODELS

# What a captioner is loaded from; a run folder holds a subset of these.
RUN_FILES = ("config.json", "generation_config.json", "model.safetensors", "tokenizer.json",
             "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt",
             "added_tokens.json", "chat_template.jinja")
NEEDED = ("config.json", "model.safetensors")


def find_assets() -> Path:
    """The assets folder named by the environment (downloaded first if it is a repo)."""
    folder = os.environ.get("DEMO_ASSETS")
    if folder:
        return check_assets(Path(folder))
    repo = os.environ.get("DEMO_ASSETS_REPO")
    if repo:
        from huggingface_hub import snapshot_download
        return check_assets(Path(snapshot_download(repo_id=repo, repo_type="model",
                                                   token=os.environ.get("HF_TOKEN"))))
    raise SystemExit("set DEMO_ASSETS to an assets folder, or DEMO_ASSETS_REPO to the model repo that holds one")


def check_assets(folder: Path) -> Path:
    if not (folder / "assets.json").is_file():
        raise SystemExit(f"{folder} is not a finished assets folder (no assets.json); "
                         "build one with demo/prepare_assets.py")
    for _, model in MODELS:
        for f in NEEDED:
            if not (folder / model / f).is_file():
                raise SystemExit(f"{folder} has no {model}/{f}")
    return folder


def read_info(assets: Path) -> dict:
    """assets.json: {"length_penalty", "models", "beats", "examples", "code", "made"}."""
    return json.loads((assets / "assets.json").read_text())


def load_models(assets: Path, device: torch.device) -> tuple[Beats, dict[str, Captioner]]:
    """BEATs and the captioners, keyed by the names shown on the page, in page order."""
    checkpoint, pool = read_encoder(assets / "beats")
    beats = Beats(str(assets / "beats" / checkpoint), device, pool=pool)
    captioners = {name: Captioner(str(assets / folder), device, name=name) for name, folder in MODELS}
    return beats, captioners


def load_examples(assets: Path) -> list[dict]:
    """[{"clip", "file" (full path), "rows"}]; [] when the assets hold none."""
    path = assets / "examples" / "examples.json"
    if not path.is_file():
        return []
    examples = json.loads(path.read_text())
    for example in examples:
        example["file"] = str(assets / "examples" / example["file"])
        if not os.path.isfile(example["file"]):
            raise SystemExit(f"{path} lists {example['file']}, which is missing")
    return examples
