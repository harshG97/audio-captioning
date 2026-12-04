"""style_prior/drcap_clap: DRCap's CLAP rebuilt so that its checkpoint loads strictly."""
import collections
import json

import numpy as np
import pytest
import soundfile as sf
import torch

pytest.importorskip("torchlibrosa")
from style_prior import drcap_clap  # noqa: E402

# The checkpoint's own config, as torch.load printed it on PACE (2026-12-04), minus the file lists.
CONFIG = {"device": "cuda", "seed": 20, "embed_size": 1024, "temp": 0.07, "queue_size": 5120, "json_files": [],
          "resume": False, "blacklist": "../data/json_files/blacklist/blacklist_exclude_all_ac.json",
          "embed_regularization": True, "arch_version": 1, "dist_args": {"world_size": 1, "distributed": False},
          "audio_args": {"sr": 32000, "n_fft": 1024, "hop_length": 320, "f_min": 50, "f_max": 14000, "n_mels": 64,
                         "max_length": 10, "mono": True, "use_torchaudio": True, "input_type": "raw"},
          "audio_encoder_args": {"type": "transformer", "model": "Cnn14", "pretrained": True, "freeze": False},
          "data_args": {"batch_size": 256, "num_workers": 8},
          "text_encoder_args": {"type": "roberta-base", "freeze": False},
          "optim_args": {"lr": 5e-05}, "training": {"spec_augmentation": True, "epochs": 15, "clip_grad": 2,
                                                    "dropout": 0.2}, "lambda1": 0.2, "latent_len": 32}
# roberta-base's config.json, so the text encoder has its real size without a download.
ROBERTA = {"architectures": ["RobertaForMaskedLM"], "attention_probs_dropout_prob": 0.1, "bos_token_id": 0,
           "eos_token_id": 2, "hidden_act": "gelu", "hidden_dropout_prob": 0.1, "hidden_size": 768,
           "initializer_range": 0.02, "intermediate_size": 3072, "layer_norm_eps": 1e-05,
           "max_position_embeddings": 514, "model_type": "roberta", "num_attention_heads": 12,
           "num_hidden_layers": 12, "pad_token_id": 1, "type_vocab_size": 1, "vocab_size": 50265}


@pytest.fixture(scope="module")
def text_dir(tmp_path_factory):
    """roberta-base's config and a tokenizer of a few letters (the real one is a download)."""
    folder = tmp_path_factory.mktemp("roberta")
    (folder / "config.json").write_text(json.dumps(ROBERTA))
    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3}
    for i, ch in enumerate("abcdefghijklmnopqrstuvwxyzĠ"):
        vocab[ch] = 4 + i
    vocab["<mask>"] = len(vocab)
    (folder / "vocab.json").write_text(json.dumps(vocab))
    (folder / "merges.txt").write_text("#version: 0.2\n")
    return str(folder)


@pytest.fixture(scope="module")
def model(text_dir):
    torch.manual_seed(0)
    return drcap_clap.DRCapCLAP(CONFIG, text_dir).eval()


def test_the_weights_are_named_and_counted_as_in_the_checkpoint(model):
    """What the downloaded checkpoint holds (printed on PACE): 159.5M values in these groups,
    and these first audio tensors. A strict load needs exactly this."""
    sd = model.state_dict()
    assert round(sum(v.numel() for v in sd.values()) / 1e6, 1) == 159.5
    assert collections.Counter(".".join(k.split(".")[:2]) for k in sd) == {
        "audio_encoder.audio_enc": 200, "text_encoder.text_encoder": 197, "audio_proj.0": 2, "audio_proj.2": 2,
        "text_proj.0": 2, "text_proj.2": 2, "temp": 1}
    audio = [k for k in sd if k.startswith("audio")]
    assert len(audio) == 204
    assert audio[:10] == [
        "audio_encoder.audio_enc.audio_feats_extractor.mel_trans.stft.conv_real.weight",
        "audio_encoder.audio_enc.audio_feats_extractor.mel_trans.stft.conv_imag.weight",
        "audio_encoder.audio_enc.audio_feats_extractor.log_trans.melW",
        "audio_encoder.audio_enc.bn0.weight", "audio_encoder.audio_enc.bn0.bias",
        "audio_encoder.audio_enc.bn0.running_mean", "audio_encoder.audio_enc.bn0.running_var",
        "audio_encoder.audio_enc.bn0.num_batches_tracked", "audio_encoder.audio_enc.patch_embed.proj.weight",
        "audio_encoder.audio_enc.patch_embed.proj.bias"]
    assert "audio_encoder.audio_enc.layers.0.blocks.0.attn.relative_position_bias_table" in sd


def test_a_checkpoint_loads_strictly_and_gives_the_same_embeddings(model, text_dir, tmp_path):
    path = tmp_path / "best_model.pt"
    torch.save({"model": model.state_dict(), "optimizer": {}, "config": CONFIG, "epoch": 15}, path)
    loaded = drcap_clap.load_model(str(path), text_dir, "cpu")
    x = torch.randn(2, drcap_clap.CLIP_SAMPLES)
    assert torch.allclose(loaded.encode_audio(x), model.encode_audio(x), atol=1e-6)
    assert torch.allclose(loaded.encode_text(["abc", "a b"]), model.encode_text(["abc", "a b"]), atol=1e-6)

    sd = dict(model.state_dict())
    sd.pop("temp")
    torch.save({"model": sd, "config": CONFIG}, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        drcap_clap.load_model(str(path), text_dir, "cpu")
    torch.save({"model": {**model.state_dict(), "extra.weight": torch.zeros(1)}, "config": CONFIG}, path)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        drcap_clap.load_model(str(path), text_dir, "cpu")
    torch.save({"model": model.state_dict()}, path)
    with pytest.raises(SystemExit, match="has no 'config'"):
        drcap_clap.load_model(str(path), text_dir, "cpu")
    with pytest.raises(SystemExit, match="has no RoBERTa config"):
        drcap_clap.load_model(str(path), str(tmp_path / "nowhere"), "cpu")


@pytest.mark.parametrize("path, value", [
    (("audio_encoder_args", "type"), "cnn"), (("text_encoder_args", "type"), "bert-base-uncased"),
    (("embed_size",), 512), (("audio_args", "sr"), 16000), (("audio_args", "max_length"), 30)])
def test_a_config_of_another_model_is_refused(text_dir, path, value):
    config = json.loads(json.dumps(CONFIG))
    target = config
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(SystemExit, match=f"has {'.'.join(path)} = "):
        drcap_clap.DRCapCLAP(config, text_dir)


def test_embeddings_are_unit_length_and_a_batch_gives_what_single_clips_give(model):
    x = torch.randn(3, drcap_clap.CLIP_SAMPLES)
    together = model.encode_audio(x)
    assert together.shape == (3, 1024) and torch.allclose(together.norm(dim=-1), torch.ones(3), atol=1e-5)
    for i in range(3):
        assert torch.allclose(model.encode_audio(x[i:i + 1])[0], together[i], atol=1e-5)
    text = model.encode_text(["abc", "cab", "a"])
    assert torch.allclose(text.norm(dim=-1), torch.ones(3), atol=1e-5)


def test_text_preprocess_is_wavcaps():
    assert drcap_clap.text_preprocess(["A dog barks, then (loudly) a man shouts!", "Rain falls ."]) == \
        ["a dog barks then loudly a man shouts ", "rain falls "]


def test_audio_is_the_first_ten_seconds_of_the_first_channel_at_32khz(tmp_path):
    from scipy.signal import resample_poly
    sr = 44100
    t = np.arange(15 * sr) / sr
    left, right = 0.5 * np.sin(2 * np.pi * 440 * t), 0.5 * np.sin(2 * np.pi * 1000 * t)
    path = tmp_path / "stereo.wav"
    sf.write(path, np.stack([left, right], axis=1), sr, subtype="FLOAT")
    wave = drcap_clap.load_audio(str(path))
    assert wave.shape == (drcap_clap.CLIP_SAMPLES,) and wave.dtype == np.float32
    want = resample_poly(left[:10 * sr].astype(np.float32), 320, 441)[:drcap_clap.CLIP_SAMPLES]
    assert np.allclose(wave, want, atol=1e-5)

    short = tmp_path / "short.wav"
    sf.write(short, np.ones(1000, dtype=np.float32) * 0.1, sr)       # under 0.1 s
    assert not drcap_clap.load_audio(str(short)).any() and drcap_clap.load_audio(str(short)).size == drcap_clap.CLIP_SAMPLES
    four = tmp_path / "four.wav"
    sf.write(four, np.full(4 * 32000, 0.25, dtype=np.float32), 32000)  # shorter clips are not padded, as in DRCap
    assert drcap_clap.load_audio(str(four)).size == 4 * 32000


def test_identity_names_the_file_by_its_contents(tmp_path):
    a, b = tmp_path / "a.pt", tmp_path / "b.pt"
    a.write_bytes(b"one")
    b.write_bytes(b"two")
    assert drcap_clap.identity(str(a)).startswith("drcap-clap sha256=")
    assert drcap_clap.identity(str(a)) != drcap_clap.identity(str(b))
    b.write_bytes(b"one")
    assert drcap_clap.identity(str(a)) == drcap_clap.identity(str(b))


def test_the_embeddings_are_slam_llms_arithmetic(model):
    """encode_audio and encode_text as SLAM-LLM's ase_model.py writes them (copied here as the reference)."""
    import torch.nn.functional as F
    x = torch.randn(2, drcap_clap.CLIP_SAMPLES)
    with torch.no_grad():
        audio_feats = torch.mean(model.audio_encoder.audio_enc(x)["fine_grained_embedding"], dim=1)
        want_audio = F.normalize(model.audio_proj(audio_feats), dim=-1)
        text_feats, _ = model.text_encoder(["abc", "cab a"])
        want_text = F.normalize(model.text_proj(text_feats[:, 0, :]), dim=-1)
    assert torch.allclose(model.encode_audio(x), want_audio, atol=1e-6)
    assert torch.allclose(model.encode_text(["abc", "cab a"]), want_text, atol=1e-6)
    with torch.no_grad():
        _, mask = model.text_encoder(["a" * 100, "ab"])
    assert mask.shape == (2, 30)                                      # SLAM-LLM's text_encoder.py: at most 30 tokens


def test_a_file_soundfile_cannot_read_goes_through_librosa(tmp_path, monkeypatch):
    path = tmp_path / "clip.wav"
    sr = 16000
    sf.write(path, np.stack([np.full(12 * sr, 0.25), np.full(12 * sr, -0.5)], axis=1).astype(np.float32), sr)
    direct = drcap_clap.load_audio(str(path))

    def refuse(*args, **kwargs):
        raise RuntimeError("Error opening: format not recognised")
    monkeypatch.setattr(sf, "info", refuse)
    through_librosa = drcap_clap.load_audio(str(path))
    assert through_librosa.shape == direct.shape == (drcap_clap.CLIP_SAMPLES,)
    assert np.allclose(through_librosa, direct, atol=1e-4)            # first channel, first 10 s, either way
