"""Shared fixtures: a tiny GPT-2 and CLAP, and a tiny 'finished run' built
from them, with features, caches, CSVs and the captions evaluate.py itself
writes for it. No GPU, network or real data needed.

Run: python -m pytest style_prior/tests -q   (from the repo root)
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import (ClapAudioConfig, ClapConfig, ClapModel, ClapTextConfig, GPT2Config,
                          GPT2LMHeadModel, GPT2TokenizerFast)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.build_recap import build_recap  # noqa: E402
from retrieval.prompt_builder import build_prompt  # noqa: E402

HIDDEN = 64
ENC_LEN = 8

TRAIN = [
    "a dog barks.", "rain falls on a roof.", "a man speaks.", "birds chirp nearby.", "an engine idles.",
    "a door closes.", "water drips slowly.", "a cat meows.", "wind blows.", "a bell rings twice.",
    "a man speaks followed by a dog barking loudly in the distance.",
    "rain falls on a roof while thunder rumbles and a car passes by slowly.",
    "a woman talks then a door closes.",
    "birds chirp as wind blows through the trees and a small engine starts up nearby.",
    "an engine idles followed by a horn.",
    "a bell rings before a crowd of people cheers and claps for a long time.",
]
VAL = {"v0_0": ["a dog barks.", "a small dog barks."], "v1_0": ["rain falls.", "rain falls on a roof."],
       "v2_0": ["a man speaks.", "a man talks."]}
TEST = {"t0_0": ["a man speaks followed by a dog barking.", "a man talks then a dog barks loudly."],
        "t1_0": ["rain falls while thunder rumbles.", "rain and thunder followed by a car passing."],
        "t2_0": ["a bell rings before a crowd cheers.", "a bell rings followed by cheering."]}


@pytest.fixture(scope="session")
def model_dirs(tmp_path_factory):
    """A tiny GPT-2 with its tokenizer and a tiny CLAP, saved in the hub formats."""
    torch.manual_seed(0)
    corpus = TRAIN + [c for refs in (*VAL.values(), *TEST.values()) for c in refs] + [build_prompt([])]
    bpe = Tokenizer(models.BPE())
    bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    bpe.decoder = decoders.ByteLevel()
    bpe.train_from_iterator(corpus * 20, trainers.BpeTrainer(
        vocab_size=400, special_tokens=["<unused>", "<|endoftext|>"],      # <|endoftext|> is not id 0, as in GPT-2
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = GPT2TokenizerFast(tokenizer_object=bpe, bos_token="<|endoftext|>",
                            eos_token="<|endoftext|>", unk_token="<|endoftext|>")
    gpt2_dir = tmp_path_factory.mktemp("tiny_gpt2")
    GPT2LMHeadModel(GPT2Config(vocab_size=len(tok), n_positions=256, n_embd=HIDDEN, n_layer=2, n_head=4,
                               bos_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
                    ).save_pretrained(gpt2_dir)
    tok.save_pretrained(gpt2_dir)

    clap_dir = tmp_path_factory.mktemp("tiny_clap")
    audio = ClapAudioConfig(depths=[1, 1, 1, 1], num_attention_heads=[1, 1, 1, 1], patch_embeds_hidden_size=8,
                            hidden_size=HIDDEN, enable_fusion=True, projection_hidden_size=32)
    text = ClapTextConfig(vocab_size=100, hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                          intermediate_size=64, max_position_embeddings=40, pad_token_id=1)
    ClapModel(ClapConfig(text_config=text.to_dict(), audio_config=audio.to_dict(), projection_dim=16)
              ).save_pretrained(clap_dir)
    return str(clap_dir), str(gpt2_dir)


def write_csv(path: Path, clips: dict) -> None:
    rows = [{"youtube_id": key.rsplit("_", 1)[0], "start_time": int(key.rsplit("_", 1)[1]), "caption": c}
            for key, refs in clips.items() for c in refs]
    pd.DataFrame(rows).to_csv(path, index=False)


def write_features(folder: Path, seed: int) -> None:
    """Random features and empty retrieval caches for the val and test clips."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for split, clips in (("val", VAL), ("test", TEST)):
        with h5py.File(folder / f"audiocaps_{split}.hdf5", "w") as f:
            for key in clips:
                f.create_dataset(key, data=(3 * rng.standard_normal((ENC_LEN, HIDDEN))).astype(np.float32))
        (folder / f"empty_{split}.json").write_text(json.dumps({key: [] for key in clips}))


def evaluate_run(run: Path, data: Path, feats: Path, split: str) -> None:
    """The run's own captions, written by the project's evaluate.py."""
    subprocess.run([sys.executable, str(REPO_ROOT / "evaluate.py"), "--checkpoint", str(run),
                    "--csv_path", str(data / f"{split}.csv"), "--hdf5_path", str(feats / f"audiocaps_{split}.hdf5"),
                    "--retrieval_cache", str(feats / f"empty_{split}.json"),
                    "--output_path", str(run / f"preds_{split}.json"), "--device", "cpu"],
                   check=True, cwd=REPO_ROOT, capture_output=True)


@pytest.fixture(scope="session")
def world(model_dirs, tmp_path_factory):
    """A finished K=0 run with everything around it.

    Returns a dict of paths: run, data (train/val/test.csv), feats, scratch,
    and sets (name:csv:split specs for decode).
    """
    clap_dir, gpt2_dir = model_dirs
    root = tmp_path_factory.mktemp("world")
    data, scratch = root / "data", root / "scratch"
    feats, run = scratch / "features_tiny", scratch / "runs" / "c_tiny_k0_s42"
    data.mkdir()
    run.mkdir(parents=True)
    pd.DataFrame([{"youtube_id": f"tr{i}", "start_time": 0, "caption": c} for i, c in enumerate(TRAIN)]
                 ).to_csv(data / "train.csv", index=False)
    write_csv(data / "val.csv", VAL)
    write_csv(data / "test.csv", TEST)
    write_features(feats, seed=0)

    torch.manual_seed(1)
    model, tokenizer = build_recap(encoder_name=clap_dir, decoder_name=gpt2_dir, cross_attention_reduce_factor=4)
    with torch.no_grad():       # an untrained decoder barely reacts to its inputs: make it react
        for p in model.decoder.parameters():
            p.add_(0.3 * torch.randn_like(p))
    model.save_pretrained(run)
    tokenizer.save_pretrained(run)
    (run / "settings.txt").write_text(
        f"K=0 CACHE_K=4\nCACHE_VARIANT=\nDATA_DIR={data}\nFEAT_DIR={feats}\nCACHE_DIR={feats}\nSEED=42\n")
    for split in ("val", "test"):
        evaluate_run(run, data, feats, split)
    return {"run": run, "data": data, "feats": feats, "scratch": scratch, "root": root,
            "sets": [f"val:{data / 'val.csv'}:val", f"test:{data / 'test.csv'}:test"], "gpt2": gpt2_dir}


@pytest.fixture(scope="session")
def tokenizer(world):
    from style_prior.lm_format import load_tokenizer
    return load_tokenizer(str(world["run"]))


@pytest.fixture(scope="session")
def captioner(world):
    from model.prefix_lm import load_captioner
    model = load_captioner(str(world["run"]))
    model.eval()
    return model


@pytest.fixture(scope="session")
def style_lms(world):
    """Three tiny style LMs (short, long, all) trained through the real scripts."""
    from style_prior import build_style_sets, train_style_lm
    sets, lms = world["scratch"] / "style_prior" / "sets", world["scratch"] / "style_prior" / "lms"
    build_style_sets.main(["--train_csv", str(world["data"] / "train.csv"),
                           "--holdout_csv", str(world["data"] / "val.csv"), str(world["data"] / "test.csv"),
                           "--out_dir", str(sets), "--sizes"])
    for name in ("short", "long", "all"):
        train_style_lm.main(["--captions", str(sets / f"{name}.json"), "--captioner", str(world["run"]),
                             "--base_model", world["gpt2"], "--output_dir", str(lms / name),
                             "--epochs", "8", "--lr", "3e-3", "--batch_size", "4", "--heldout", "0.2",
                             "--device", "cpu"])
    return {name: str(lms / name) for name in ("short", "long", "all")}


@pytest.fixture
def clean_env(monkeypatch):
    """A shell with a training job's folders still exported, as on the cluster."""
    for name in ("FEAT_DIR", "CACHE_DIR", "LABELS_DIR"):
        monkeypatch.setenv(name, "/nonexistent/left-over-from-a-training-job")
    monkeypatch.delenv("SCRATCH_RECAP", raising=False)
