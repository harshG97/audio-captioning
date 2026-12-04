"""DRCap's CLAP: the retriever whose training data had no AudioCaps or Clotho clips.

    python -m style_prior.drcap_clap --download --text_dir ~/models/drcap_clap/roberta-base

DRCap (Li et al. 2024, arXiv 2410.09472) released a CLAP model in the form of
WavCaps' "ASE": an HTS-AT audio encoder and a RoBERTa text encoder, each with
a two-layer projection to a shared 1024-wide space. Its checkpoint
(`best_model.pt`, from the Google Drive folder linked in SLAM-LLM's
examples/drcap_zeroshot_aac/README.md) holds the weights, the optimizer and
the training config. The config names the encoder type `transformer`, which
SLAM-LLM's audio_encoder.py always builds as HTS-AT (its `model: Cnn14` field
is read only by the `cnn` type), and its training data: WavCaps' BBC Sound
Effects, FreeSound, SoundBible and AudioSet-SL parts and Sound-VECaps
`train_no_leak`, with the blacklist `blacklist_exclude_all_ac`.

The model code is SLAM-LLM's (MIT, see LICENSE): htsat.py and
feature_extractor.py are copied with only unused imports removed, and this
file rebuilds `ASE` with the same attribute names, so the checkpoint loads
strictly, and the same encode_audio / encode_text arithmetic. Two things are
left out because a retriever does not use them: the loss and SLAM-LLM's
projection-based decoding (`pd_text_support`). The text encoder is built from
RoBERTa's config, not from its pretrained weights: the checkpoint replaces
every one of them. Its tokenizer and config come from --text_dir (written by
--download, once, on a machine with internet).

Audio goes in as DRCap's own retrieval script (examples/drcap_zeroshot_aac/
data_preprocess.py) reads it: the first 10 s of the file, its first channel,
resampled to 32 kHz, one clip per call, no padding. A clip shorter than 0.1 s
becomes 10 s of silence, as there. Text goes in after WavCaps' text_preprocess
(lower case, punctuation removed), the form the model was trained on.
"""
from __future__ import annotations

import argparse
import hashlib
import pickle
from math import gcd
from pathlib import Path
from re import sub
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SAMPLE_RATE = 32000
CLIP_SECONDS = 10
CLIP_SAMPLES = SAMPLE_RATE * CLIP_SECONDS
TEXT_MODEL = "roberta-base"
TEXT_MAX_TOKENS = 30            # as SLAM-LLM's text_encoder.py
# What the checkpoint's config must say for this code to be the right one.
EXPECTED = {
    ("audio_encoder_args", "type"): "transformer",
    ("text_encoder_args", "type"): TEXT_MODEL,
    ("embed_size",): 1024,
    ("audio_args", "sr"): SAMPLE_RATE,
    ("audio_args", "max_length"): CLIP_SECONDS,
    ("audio_args", "n_mels"): 64,
    ("audio_args", "n_fft"): 1024,
    ("audio_args", "hop_length"): 320,
}


def text_preprocess(sentences: Sequence[str]) -> list[str]:
    """WavCaps' text_preprocess (SLAM-LLM src/slam_llm/models/CLAP/utils.py), unchanged."""
    res = []
    for sentence in sentences:
        sentence = sentence.lower()
        sentence = sub(r'\s([,.!?;:"](?:\s|$))', r'\1', sentence).replace('  ', ' ')
        sentence = sub('[(,.!?;:|*\")]', ' ', sentence).replace('  ', ' ')
        res.append(sentence)
    return res


def check_config(config: dict) -> None:
    for path, want in EXPECTED.items():
        value = config
        for key in path:
            value = value.get(key) if isinstance(value, dict) else None
        if value != want:
            raise SystemExit(f"the CLAP checkpoint's config has {'.'.join(path)} = {value!r}, not {want!r}: "
                             "this is not the DRCap model this code rebuilds")


class AudioEncoder(nn.Module):
    """SLAM-LLM's AudioEncoder, type 'transformer' only, without loading the AudioSet start weights."""

    def __init__(self, config: dict):
        super().__init__()
        from style_prior.drcap_clap.htsat import HTSAT_Swin_Transformer
        self.audio_enc = HTSAT_Swin_Transformer(spec_size=256, patch_size=4, patch_stride=(4, 4), num_classes=527,
                                                embed_dim=96, depths=[2, 2, 6, 2], num_heads=[4, 8, 16, 32],
                                                window_size=8, config=config)
        self.audio_width = 768

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.audio_enc(inputs)["fine_grained_embedding"]


class TextEncoder(nn.Module):
    """SLAM-LLM's TextEncoder for roberta-base, built from the config in text_dir."""

    def __init__(self, text_dir: str):
        super().__init__()
        from transformers import RobertaConfig, RobertaModel, RobertaTokenizer
        self.tokenizer = RobertaTokenizer.from_pretrained(text_dir)
        self.text_encoder = RobertaModel(RobertaConfig.from_pretrained(text_dir), add_pooling_layer=False)
        self.text_width = 768

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, text: list[str]):
        text_input = self.tokenizer(text, padding="longest", truncation=True, max_length=TEXT_MAX_TOKENS,
                                    return_tensors="pt").to(self.device)
        out = self.text_encoder(input_ids=text_input.input_ids, attention_mask=text_input.attention_mask)[0]
        return out, text_input.attention_mask


class DRCapCLAP(nn.Module):
    """SLAM-LLM's ASE: the attribute names are the checkpoint's."""

    def __init__(self, config: dict, text_dir: str):
        super().__init__()
        check_config(config)
        config = {**config, "training": {**config.get("training", {}), "spec_augmentation": False}}
        self.audio_encoder = AudioEncoder(config)
        self.text_encoder = TextEncoder(text_dir)
        embed_size = config["embed_size"]
        self.audio_proj = nn.Sequential(nn.Linear(self.audio_encoder.audio_width, embed_size), nn.ReLU(),
                                        nn.Linear(embed_size, embed_size))
        self.text_proj = nn.Sequential(nn.Linear(self.text_encoder.text_width, embed_size), nn.ReLU(),
                                       nn.Linear(embed_size, embed_size))
        self.temp = nn.Parameter(torch.ones([]) * config["temp"])

    @torch.no_grad()
    def encode_audio(self, audio: torch.Tensor) -> torch.Tensor:
        audio_feats = torch.mean(self.audio_encoder(audio), dim=1)
        return F.normalize(self.audio_proj(audio_feats), dim=-1)

    @torch.no_grad()
    def encode_text(self, text: list[str]) -> torch.Tensor:
        text_feats, _ = self.text_encoder(text)
        return F.normalize(self.text_proj(text_feats[:, 0, :]), dim=-1)


def read_checkpoint(path: str) -> dict:
    """The checkpoint's model weights and config. Plain tensors and Python values
    are read safely; an older pickle needs the full loader."""
    try:
        ck = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    except pickle.UnpicklingError:
        print(f"note: {path} needs the full pickle loader (it was saved with Python objects in it)")
        ck = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    for key in ("model", "config"):
        if key not in ck:
            raise SystemExit(f"{path} has no '{key}': not a WavCaps/DRCap CLAP checkpoint")
    return ck


def load_model(checkpoint: str, text_dir: str, device) -> DRCapCLAP:
    """The model with every weight from the checkpoint: a missing or extra name stops it."""
    if not Path(text_dir, "config.json").is_file():
        raise SystemExit(f"{text_dir} has no RoBERTa config: run python -m style_prior.drcap_clap --download "
                         f"--text_dir {text_dir} on a machine with internet")
    ck = read_checkpoint(checkpoint)
    model = DRCapCLAP(ck["config"], text_dir)
    model.load_state_dict(ck["model"], strict=True)
    return model.to(device).eval()


def sha256_of(path: str, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def identity(checkpoint: str) -> str:
    """What a cache built with this model records as its retriever."""
    return f"drcap-clap sha256={sha256_of(checkpoint)}"


def read_first_seconds(path: str) -> tuple[np.ndarray, int]:
    """(first channel of the first 10 s, sample rate). soundfile reads WAV and FLAC; a file it
    cannot read goes through librosa, which the other feature jobs read every clip with."""
    import soundfile as sf
    try:
        sr = sf.info(path).samplerate
        data, _ = sf.read(path, frames=CLIP_SECONDS * sr, dtype="float32", always_2d=True)
        return data[:, 0], sr
    except (RuntimeError, OSError):
        import librosa
        data, sr = librosa.load(path, sr=None, mono=False, duration=CLIP_SECONDS)
        return np.asarray(data[0] if data.ndim == 2 else data, dtype=np.float32), int(sr)


def load_audio(path: str) -> np.ndarray:
    """The first 10 s of a file, first channel, at 32 kHz, as DRCap's data_preprocess.py reads it.
    Resampled with a polyphase filter (scipy), where DRCap uses torchaudio's."""
    from scipy.signal import resample_poly
    wave, sr = read_first_seconds(path)
    if wave.size < 0.1 * SAMPLE_RATE:
        return np.zeros(CLIP_SAMPLES, dtype=np.float32)
    if sr != SAMPLE_RATE:
        g = gcd(SAMPLE_RATE, sr)
        wave = resample_poly(wave, SAMPLE_RATE // g, sr // g)
    return np.asarray(wave[:CLIP_SAMPLES], dtype=np.float32)


def download(text_dir: str) -> None:
    from transformers import RobertaConfig, RobertaTokenizer
    out = Path(text_dir)
    out.mkdir(parents=True, exist_ok=True)
    RobertaTokenizer.from_pretrained(TEXT_MODEL).save_pretrained(out)
    RobertaConfig.from_pretrained(TEXT_MODEL).save_pretrained(out)
    print(f"saved {TEXT_MODEL}'s tokenizer and config to {out}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="DRCap's CLAP: fetch what it needs besides its checkpoint.")
    p.add_argument("--download", action="store_true", help="Save roberta-base's tokenizer and config to --text_dir")
    p.add_argument("--text_dir", required=True)
    args = p.parse_args(argv)
    if not args.download:
        raise SystemExit("nothing to do: pass --download")
    download(args.text_dir)


if __name__ == "__main__":
    main()
