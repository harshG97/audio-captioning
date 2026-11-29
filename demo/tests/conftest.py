"""Shared fixtures: a tiny BEATs checkpoint, wav files, and a small 'world'
built with the project's own batch tools: features, sound labels, and two
finished runs trained with labels (one cross-attention, one prefix) with the
captions evaluate.py writes for them. No GPU, network or real data needed.

Run: python -m pytest demo/tests -q   (from the repo root)
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import (ClapAudioConfig, ClapConfig, ClapModel, ClapTextConfig, GPT2Config, GPT2LMHeadModel,
                          GPT2TokenizerFast, Qwen2Config, Qwen2ForCausalLM)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import data.build_sound_labels as build_sound_labels  # noqa: E402
import data.extract_beats_features as xb  # noqa: E402
from model.beats import BEATs, BEATsConfig  # noqa: E402
from model.build_recap import build_recap  # noqa: E402
from model.prefix_lm import build_prefix_lm  # noqa: E402
from retrieval.prompt_builder import build_prompt  # noqa: E402

WIDTH = 48
BEATS_CFG = dict(input_patch_size=16, embed_dim=32, encoder_layers=2, encoder_embed_dim=WIDTH,
                 encoder_ffn_embed_dim=96, encoder_attention_heads=4, relative_position_embedding=True,
                 num_buckets=32, max_distance=128, gru_rel_pos=True, deep_norm=True,
                 layer_wise_gradient_decay_ratio=0.6, conv_pos=16, conv_pos_groups=4,
                 finetuned_model=True, predictor_class=3)
BEATS_LABELS = {0: "/m/09x0r", 1: "/m/0bt9lr", 2: "/m/06mb1"}     # speech, dog, rain
# clip id -> (seconds, references); lengths around the 10 s the models are trained on
CLIPS = {
    "aaa_0": (12.0, ["a man speaks.", "a man talks."]),
    "bbb_30": (10.0, ["a dog barks.", "a small dog barks."]),
    "ccc_5": (3.0, ["rain falls.", "rain falls on a roof."]),
    "ddd_10": (10.02, ["a man speaks and a dog barks.", "speech and barking."]),
    "eee_0": (9.5, ["rain and speech.", "a man speaks as rain falls."]),
    "fff_20": (10.0, ["a dog barks in the rain.", "barking and rain."]),
}
LABELS_K = 2


def write_wavs(folder: Path, seed: int) -> None:
    """One 44.1 kHz stereo wav per clip, each with its own mix of tones and noise."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for clip, (seconds, _) in CLIPS.items():
        sr = 44100
        t = np.arange(int(sr * seconds)) / sr
        tone = 0.2 * np.sin(2 * np.pi * rng.uniform(200, 2000) * t)
        left = tone + 0.05 * rng.standard_normal(t.size)
        right = tone + 0.05 * rng.standard_normal(t.size)
        sf.write(folder / f"{clip}.wav", np.stack([left, right], axis=1), sr)


def tiny_tokenizer(bos):
    corpus = [c for _, refs in CLIPS.values() for c in refs] + [build_prompt([], ["speech", "dog", "rain"])]
    bpe = Tokenizer(models.BPE())
    bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    bpe.decoder = decoders.ByteLevel()
    bpe.train_from_iterator(corpus * 20, trainers.BpeTrainer(
        vocab_size=400, special_tokens=["<unused>", "<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    return GPT2TokenizerFast(tokenizer_object=bpe, bos_token=bos, eos_token="<|endoftext|>",
                             unk_token="<|endoftext|>")


def shake(model, scale: float) -> None:
    """Untrained weights barely react to their inputs: make them react."""
    with torch.no_grad():
        for p in model.parameters():
            p.add_(scale * torch.randn_like(p))


def evaluate_run(run: Path, world: dict, penalty: str, out: Path) -> None:
    """The run's own captions, written by the project's evaluate.py from the stored features."""
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(REPO_ROOT / "evaluate.py"), "--checkpoint", str(run),
                    "--csv_path", str(world["data"] / "test.csv"),
                    "--hdf5_path", str(world["feats"] / "audiocaps_test.hdf5"),
                    "--retrieval_cache", str(world["feats"] / "empty_test.json"),
                    "--labels_path", str(world["feats"] / "labels_test.json"),
                    "--length_penalty", penalty, "--output_path", str(out), "--device", "cpu"],
                   check=True, cwd=REPO_ROOT, capture_output=True)


@pytest.fixture(scope="session")
def beats_checkpoint(tmp_path_factory):
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("beats") / "tiny_beats.pt"
    torch.save({"cfg": BEATS_CFG, "model": BEATs(BEATsConfig(BEATS_CFG)).state_dict(),
                "label_dict": BEATS_LABELS}, path)
    return str(path)


@pytest.fixture(scope="session")
def world(beats_checkpoint, tmp_path_factory):
    """Paths: audio (wavs), data (test.csv), feats (the batch job's features and
    labels), scratch, and two finished runs: xattn (cross-attention) and prefix."""
    root = tmp_path_factory.mktemp("world")
    audio, data, scratch = root / "audio", root / "data", root / "scratch"
    feats = scratch / "features_tiny"
    write_wavs(audio, seed=0)
    data.mkdir()
    rows = [{"youtube_id": c.rsplit("_", 1)[0], "start_time": int(c.rsplit("_", 1)[1]), "caption": r}
            for c, (_, refs) in CLIPS.items() for r in refs]
    for split in ("train", "test"):
        pd.DataFrame(rows).to_csv(data / f"{split}.csv", index=False)

    # Features and labels exactly as the cluster jobs make them.
    xb.main(["--checkpoint", beats_checkpoint, "--audio_dir", str(audio), "--captions_csv", str(data / "test.csv"),
             "--output_dir", str(feats), "--dataset", "audiocaps", "--split", "test"])
    (feats / "encoder.txt").write_text(f"beats {Path(beats_checkpoint).name} pool=4\n")
    (feats / "empty_test.json").write_text(json.dumps({c: [] for c in CLIPS}))
    build_sound_labels.main(["--checkpoint", beats_checkpoint, "--feat_dir", str(feats), "--splits", "test"])
    world = {"root": root, "audio": audio, "data": data, "feats": feats, "scratch": scratch,
             "beats": beats_checkpoint}

    settings = (f"K=0 CACHE_K=4\nCACHE_VARIANT=\nDATA_DIR={data}\nFEAT_DIR={feats}\nCACHE_DIR={feats}\n"
                f"LABELS={LABELS_K}\nSEED=42\n")
    models_root = tmp_path_factory.mktemp("tiny_models")

    # A cross-attention captioner (GPT-2 with a CLAP-shaped config of the BEATs width).
    tok = tiny_tokenizer(bos="<|endoftext|>")
    gpt2_dir, clap_dir = models_root / "gpt2", models_root / "clap"
    torch.manual_seed(0)
    GPT2LMHeadModel(GPT2Config(vocab_size=len(tok), n_positions=256, n_embd=64, n_layer=2, n_head=4,
                               bos_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
                    ).save_pretrained(gpt2_dir)
    tok.save_pretrained(gpt2_dir)
    audio_cfg = ClapAudioConfig(depths=[1, 1, 1, 1], num_attention_heads=[1, 1, 1, 1], patch_embeds_hidden_size=6,
                                hidden_size=WIDTH, enable_fusion=True, projection_hidden_size=32)
    text_cfg = ClapTextConfig(vocab_size=100, hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                              intermediate_size=64, max_position_embeddings=40, pad_token_id=1)
    ClapModel(ClapConfig(text_config=text_cfg.to_dict(), audio_config=audio_cfg.to_dict(), projection_dim=16)
              ).save_pretrained(clap_dir)
    torch.manual_seed(1)
    model, tokenizer = build_recap(encoder_name=str(clap_dir), decoder_name=str(gpt2_dir),
                                   cross_attention_reduce_factor=4)
    shake(model.decoder, 0.3)
    model.config.sound_labels, model.config.sound_label_min_prob = LABELS_K, 0.1
    world["xattn"] = scratch / "runs" / "c_tiny_k0_lab2_xattn_s42"
    world["xattn"].mkdir(parents=True)
    model.save_pretrained(world["xattn"])
    tokenizer.save_pretrained(world["xattn"])

    # A prefix captioner (a tiny Qwen2 with LoRA and a projector).
    qwen_dir = models_root / "qwen2"
    qtok = tiny_tokenizer(bos=None)
    qtok.pad_token = "<|endoftext|>"
    torch.manual_seed(0)
    Qwen2ForCausalLM(Qwen2Config(vocab_size=len(qtok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                 num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                                 tie_word_embeddings=True, bos_token_id=None, eos_token_id=qtok.eos_token_id)
                     ).save_pretrained(qwen_dir)
    qtok.save_pretrained(qwen_dir)
    torch.manual_seed(2)
    prefix, ptok = build_prefix_lm(str(qwen_dir), feature_width=WIDTH)
    shake(prefix, 0.3)
    prefix.eval()
    prefix.config.sound_labels, prefix.config.sound_label_min_prob = LABELS_K, 0.1
    world["prefix"] = scratch / "runs" / "c_tiny_k0_lab2_prefix_s42"
    world["prefix"].mkdir(parents=True)
    prefix.save_pretrained(world["prefix"])
    ptok.save_pretrained(world["prefix"])

    for run in (world["xattn"], world["prefix"]):
        (run / "settings.txt").write_text(settings)
        evaluate_run(run, world, "0", run / "preds_test.json")
        evaluate_run(run, world, "1", run / "decode" / "preds_test_lp1.json")
    return world


@pytest.fixture(scope="session")
def beats(beats_checkpoint):
    from demo.models import Beats
    return Beats(beats_checkpoint, torch.device("cpu"), pool=4)


@pytest.fixture(scope="session")
def captioners(world):
    from demo.models import Captioner
    return {"xattn": Captioner(str(world["xattn"]), torch.device("cpu")),
            "prefix": Captioner(str(world["prefix"]), torch.device("cpu"))}


EXAMPLES = ("bbb_30", "ccc_5", "ddd_10")       # 10 s, 3 s (repeated), a little over 10 s


def build_assets(world, out, *more):
    """Run demo/prepare_assets.py on the tiny world: the cross-attention run
    stands in for GPT-2 medium, the prefix run for Qwen."""
    import demo.prepare_assets as prepare
    prepare.main(["--runs", f"gpt2-medium={world['xattn']}", f"qwen={world['prefix']}",
                  "--audio_dir", str(world["audio"]), "--beats_checkpoint", world["beats"], "--out", str(out),
                  "--clips", *EXAMPLES, "--device", "cpu", *more])
    return out


@pytest.fixture(scope="session")
def assets(world, tmp_path_factory):
    return build_assets(world, tmp_path_factory.mktemp("assets") / "demo_assets")


@pytest.fixture(scope="session")
def loaded(assets):
    """(beats, captioners) loaded from the assets folder, as the page loads them."""
    from demo.assets import load_models
    return load_models(assets, torch.device("cpu"))


@pytest.fixture
def clean_env(monkeypatch):
    """A shell with a training job's folders still exported, as on the cluster."""
    for name in ("FEAT_DIR", "CACHE_DIR", "LABELS_DIR"):
        monkeypatch.setenv(name, "/nonexistent/left-over-from-a-training-job")
    monkeypatch.delenv("SCRATCH_RECAP", raising=False)
