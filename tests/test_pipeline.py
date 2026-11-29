"""End-to-end checks for the RECAP training and generation path on tiny models.

Builds a tiny GPT-2 (with a small byte-level BPE tokenizer) and a tiny CLAP
checkpoint locally, so nothing is downloaded. Covers:
  - RecapDataset: prompt masking, the decoder_input_ids/labels shift, EOS,
    prompt dropout, and RecapCollator padding;
  - RECAP.forward on a collated batch;
  - one training step: only cross-attention gets gradients and the loss drops;
  - save/load through load_recap_checkpoint;
  - evaluate.generate_caption, checked against a cache-free argmax loop.

Run: python -m pytest tests/test_pipeline.py -q  (CPU, a few seconds)
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import (
    ClapAudioConfig,
    ClapConfig,
    ClapModel,
    ClapTextConfig,
    GPT2Config,
    GPT2LMHeadModel,
    GPT2TokenizerFast,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.recap_dataset import RecapCollator, RecapDataset
from evaluate import (
    SuffixMinLengthLogitsProcessor,
    caption_end_token_ids,
    clean_prediction,
    generate_caption,
)
from retrieval.prompt_builder import GENERATION_STOP_STRINGS
from model.build_recap import XATTN_PARAM_KEYS, build_recap, load_recap_checkpoint
from retrieval.prompt_builder import BASELINE_PROMPT, build_prompt

HIDDEN = 64          # tiny GPT-2 width == tiny CLAP audio width
ENC_LEN = 8          # length of the fake cached encoder outputs

ROWS = [
    ("abc", 0, "a dog barks loudly"),
    ("def", 0, "rain falling on a roof while thunder rumbles in the distance"),
]
RETRIEVED = {
    "abc_0": ["a dog is barking", "a small dog yelps"],
    "def_0": ["water dripping", "a storm with heavy rain"],
}


@pytest.fixture(scope="module")
def model_dirs(tmp_path_factory):
    """Save a tiny GPT-2 + tokenizer and a tiny CLAP in the hub formats."""
    torch.manual_seed(0)
    corpus = [c for *_, c in ROWS] + [c for v in RETRIEVED.values() for c in v]
    corpus += [build_prompt(v) for v in RETRIEVED.values()]
    bpe = Tokenizer(models.BPE())
    bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    bpe.decoder = decoders.ByteLevel()
    bpe.train_from_iterator(corpus * 20, trainers.BpeTrainer(
        vocab_size=400, special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = GPT2TokenizerFast(tokenizer_object=bpe, bos_token="<|endoftext|>",
                            eos_token="<|endoftext|>", unk_token="<|endoftext|>")

    gpt2_dir = tmp_path_factory.mktemp("tiny_gpt2")
    # bos/eos default to 50256 in GPT2Config; point them at the tiny vocab's
    # <|endoftext|>, which is what the real GPT-2 uses.
    GPT2LMHeadModel(GPT2Config(vocab_size=len(tok), n_positions=256, n_embd=HIDDEN,
                               n_layer=2, n_head=4, bos_token_id=tok.eos_token_id,
                               eos_token_id=tok.eos_token_id)).save_pretrained(gpt2_dir)
    tok.save_pretrained(gpt2_dir)

    clap_dir = tmp_path_factory.mktemp("tiny_clap")
    audio = ClapAudioConfig(depths=[1, 1, 1, 1], num_attention_heads=[1, 1, 1, 1],
                            patch_embeds_hidden_size=8, hidden_size=HIDDEN,
                            enable_fusion=True, projection_hidden_size=32)
    text = ClapTextConfig(vocab_size=100, hidden_size=32, num_hidden_layers=1,
                          num_attention_heads=2, intermediate_size=64,
                          max_position_embeddings=40, pad_token_id=1)
    ClapModel(ClapConfig(text_config=text.to_dict(), audio_config=audio.to_dict(),
                         projection_dim=16)).save_pretrained(clap_dir)
    return str(clap_dir), str(gpt2_dir)


@pytest.fixture
def recap(model_dirs):
    """Fresh RECAP per test (training mutates it), cross-attention-only training."""
    clap_dir, gpt2_dir = model_dirs
    torch.manual_seed(0)
    return build_recap(encoder_name=clap_dir, decoder_name=gpt2_dir,
                       cross_attention_reduce_factor=4)


@pytest.fixture
def data_files(tmp_path):
    csv = tmp_path / "data.csv"
    pd.DataFrame([{"youtube_id": y, "start_time": s, "caption": c} for y, s, c in ROWS]
                 ).to_csv(csv, index=False)
    h5 = tmp_path / "feats.hdf5"
    rng = np.random.default_rng(0)
    with h5py.File(h5, "w") as f:
        for key in RETRIEVED:
            f.create_dataset(key, data=rng.standard_normal((ENC_LEN, HIDDEN)).astype(np.float32))
    cache = tmp_path / "retrieved.json"
    cache.write_text(json.dumps(RETRIEVED))
    return str(csv), str(h5), str(cache)


def _dataset(data_files, tokenizer, **kw):
    csv, h5, cache = data_files
    return RecapDataset(csv_path=csv, hdf5_path=h5, retrieval_cache_path=cache,
                        tokenizer=tokenizer, dataset="audiocaps", max_length=128, **kw)


def _batch(data_files, tokenizer):
    ds = _dataset(data_files, tokenizer)
    return RecapCollator(pad_token_id=tokenizer.pad_token_id)([ds[0], ds[1]])


def _forward(model, batch):
    return model(encoder_outputs=batch["encoder_outputs"],
                 decoder_input_ids=batch["decoder_input_ids"],
                 decoder_attention_mask=batch["decoder_attention_mask"],
                 labels=batch["labels"], return_dict=True)


def test_special_tokens_are_wired(recap):
    model, tok = recap
    assert tok.pad_token == "!" and tok.eos_token == "."
    assert model.config.pad_token_id == model.decoder.config.pad_token_id == tok.pad_token_id
    assert model.config.eos_token_id == model.decoder.config.eos_token_id == tok.eos_token_id


def test_dataset_item_layout(recap, data_files):
    _, tok = recap
    ds = _dataset(data_files, tok)
    item = ds[0]
    dec_in, labels = item["decoder_input_ids"].tolist(), item["labels"].tolist()
    prompt_ids = tok(build_prompt(RETRIEVED["abc_0"]), add_special_tokens=False)["input_ids"]

    assert len(dec_in) == len(labels)
    assert dec_in[0] == ds.dec_start
    # The retrieval prompt is input only; the caption plus EOS is the target.
    assert labels[:len(prompt_ids)] == [-100] * len(prompt_ids)
    target = labels[len(prompt_ids):]
    assert -100 not in target and target[-1] == tok.eos_token_id
    assert tok.decode(target[:-1]).strip() == ROWS[0][2]
    # Teacher forcing: the decoder input is [start] + (prompt + target) minus
    # its last token, so position t predicts the token fed at t + 1.
    assert dec_in[1:] == (prompt_ids + target)[:-1]
    assert tuple(item["encoder_hidden_states"].shape) == (ENC_LEN, HIDDEN)


def test_dataset_uses_first_k_captions(recap, data_files):
    _, tok = recap
    for k, expected in [(None, RETRIEVED["abc_0"]), (1, RETRIEVED["abc_0"][:1])]:
        item = _dataset(data_files, tok, retrieval_k=k)[0]
        prompt_ids = tok(build_prompt(expected), add_special_tokens=False)["input_ids"]
        assert item["decoder_input_ids"].tolist()[1:len(prompt_ids) + 1] == prompt_ids
        assert item["labels"].tolist()[:len(prompt_ids)] == [-100] * len(prompt_ids)


def test_prompt_dropout_uses_baseline_prompt(recap, data_files):
    _, tok = recap
    item = _dataset(data_files, tok, prompt_dropout=1.0)[0]
    baseline = tok(BASELINE_PROMPT, add_special_tokens=False)["input_ids"]
    assert item["decoder_input_ids"].tolist()[1:len(baseline) + 1] == baseline
    assert item["labels"].tolist()[:len(baseline)] == [-100] * len(baseline)


def test_collator_pads_right(recap, data_files):
    _, tok = recap
    ds = _dataset(data_files, tok)
    items = [ds[0], ds[1]]
    batch = RecapCollator(pad_token_id=tok.pad_token_id)(items)
    lengths = [len(i["decoder_input_ids"]) for i in items]
    assert lengths[0] != lengths[1], "rows should differ in length to exercise padding"
    assert tuple(batch["encoder_outputs"].shape) == (2, ENC_LEN, HIDDEN)
    for row, n in enumerate(lengths):
        assert batch["decoder_attention_mask"][row].tolist() == [1] * n + [0] * (max(lengths) - n)
        assert (batch["labels"][row, n:] == -100).all()
        assert (batch["decoder_input_ids"][row, n:] == tok.pad_token_id).all()


def test_forward_on_collated_batch(recap, data_files):
    model, tok = recap
    batch = _batch(data_files, tok)
    model.eval()
    with torch.no_grad():
        out = _forward(model, batch)
    assert torch.isfinite(out.loss)
    assert out.logits.shape == (*batch["decoder_input_ids"].shape, model.decoder.config.vocab_size)


def test_training_step_updates_only_cross_attention(recap, data_files):
    model, tok = recap
    batch = _batch(data_files, tok)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}

    model.eval()
    with torch.no_grad():
        loss_before = _forward(model, batch).loss.item()

    model.train()
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    for _ in range(3):
        opt.zero_grad()
        loss = _forward(model, batch).loss
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()

    changed = {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}
    assert changed, "no parameter was updated"
    assert all(any(k in n for k in XATTN_PARAM_KEYS) for n in changed), sorted(changed)[:5]

    model.eval()
    with torch.no_grad():
        assert _forward(model, batch).loss.item() < loss_before


def test_save_load_roundtrip(recap, data_files, tmp_path):
    model, tok = recap
    batch = _batch(data_files, tok)
    model.eval()
    with torch.no_grad():
        ref = _forward(model, batch).logits

    model.save_pretrained(tmp_path)
    tok.save_pretrained(tmp_path)
    loaded, loaded_tok = load_recap_checkpoint(str(tmp_path))
    loaded.eval()
    assert (loaded_tok.pad_token_id, loaded_tok.eos_token_id) == (tok.pad_token_id, tok.eos_token_id)
    assert loaded.decoder.config.cross_attention_reduce_factor == 4
    with torch.no_grad():
        assert torch.allclose(_forward(loaded, batch).logits, ref, atol=1e-5)


def _generate(model, tok, data_files, num_beams, max_new_tokens=8):
    ds = _dataset(data_files, tok)
    enc = ds[0]["encoder_hidden_states"].unsqueeze(0)
    prompt_ids = tok(build_prompt(RETRIEVED["abc_0"]), add_special_tokens=False)["input_ids"]
    out = generate_caption(
        model=model, tokenizer=tok, encoder_hidden=enc, decoder_start_id=ds.dec_start,
        prompt_ids=prompt_ids, eos_id=tok.eos_token_id, max_new_tokens=max_new_tokens,
        num_beams=num_beams, device=torch.device("cpu"), length_penalty=0.0,
        return_stop_reason=True,
    )
    return out, enc, [ds.dec_start, *prompt_ids]


def test_greedy_generation_matches_manual_decoding(recap, data_files):
    """generate_caption (HF generate, KV cache) must equal a plain argmax loop
    that re-runs the full sequence without a cache at every step."""
    model, tok = recap
    model.eval()
    (text, reason), enc, ids = _generate(model, tok, data_files, num_beams=1)

    gen, manual_reason = [], "max_new_tokens"
    with torch.no_grad():
        for _ in range(8):
            logits = model(encoder_outputs=enc, decoder_input_ids=torch.tensor([ids + gen]),
                           use_cache=False, return_dict=True).logits
            nxt = int(logits[0, -1].argmax())
            if nxt == tok.eos_token_id:
                manual_reason = "eos"
                break
            gen.append(nxt)
    assert reason == manual_reason
    assert text == tok.decode(gen, skip_special_tokens=True).strip()


def test_beam_generation_runs(recap, data_files):
    model, tok = recap
    model.eval()
    (text, reason), _, _ = _generate(model, tok, data_files, num_beams=3)
    assert isinstance(text, str)
    assert reason in {"eos", "max_new_tokens"}


# ---- decoder wider than the encoder: the encoder-to-decoder projection ----

WIDE = 96            # tiny "GPT-2 medium": wider than the tiny CLAP's 64


@pytest.fixture(scope="module")
def wide_gpt2_dir(model_dirs, tmp_path_factory):
    """A tiny GPT-2 that is wider than the tiny CLAP's audio output."""
    _, gpt2_dir = model_dirs
    tok = GPT2TokenizerFast.from_pretrained(gpt2_dir)
    wide_dir = tmp_path_factory.mktemp("tiny_gpt2_wide")
    torch.manual_seed(0)
    GPT2LMHeadModel(GPT2Config(vocab_size=len(tok), n_positions=256, n_embd=WIDE,
                               n_layer=2, n_head=4, bos_token_id=tok.eos_token_id,
                               eos_token_id=tok.eos_token_id)).save_pretrained(wide_dir)
    tok.save_pretrained(wide_dir)
    return str(wide_dir)


@pytest.fixture
def wide_recap(model_dirs, wide_gpt2_dir):
    clap_dir, _ = model_dirs
    torch.manual_seed(0)
    return build_recap(encoder_name=clap_dir, decoder_name=wide_gpt2_dir,
                       cross_attention_reduce_factor=4)


def test_equal_widths_have_no_projection(recap):
    model, _ = recap
    assert model.enc_to_dec_proj is None
    assert not any("enc_to_dec_proj" in k for k in model.state_dict())


def test_encoder_width_is_the_audio_width(model_dirs):
    """CLAP's own hidden_size is the text tower's (32 here); the features
    are the audio tower's width (64)."""
    from transformers import AutoConfig
    from model.recap import encoder_output_width
    cfg = AutoConfig.from_pretrained(model_dirs[0])
    assert cfg.hidden_size != HIDDEN and encoder_output_width(cfg) == HIDDEN


def test_wider_decoder_gets_a_trainable_projection(wide_recap):
    model, _ = wide_recap
    proj = model.enc_to_dec_proj
    assert (proj.in_features, proj.out_features) == (HIDDEN, WIDE)
    assert all(p.requires_grad for p in proj.parameters())
    import train
    assert train.model_input_width(model) == HIDDEN


def test_wide_training_step_updates_projection_and_cross_attention_only(wide_recap, data_files):
    model, tok = wide_recap
    batch = _batch(data_files, tok)                # features are HIDDEN (64) wide
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    model.train()
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    for _ in range(3):
        opt.zero_grad()
        loss = _forward(model, batch).loss
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
    changed = {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}
    assert {"enc_to_dec_proj.weight", "enc_to_dec_proj.bias"} <= changed
    assert all(any(k in n for k in XATTN_PARAM_KEYS) for n in changed), sorted(changed)[:5]


def test_wide_save_load_roundtrip(wide_recap, data_files, tmp_path):
    model, tok = wide_recap
    batch = _batch(data_files, tok)
    model.eval()
    with torch.no_grad():
        ref = _forward(model, batch).logits
    model.save_pretrained(tmp_path)
    tok.save_pretrained(tmp_path)
    loaded, _ = load_recap_checkpoint(str(tmp_path))
    loaded.eval()
    assert torch.equal(loaded.enc_to_dec_proj.weight, model.enc_to_dec_proj.weight)
    with torch.no_grad():
        assert torch.allclose(_forward(loaded, batch).logits, ref, atol=1e-5)


@pytest.mark.parametrize("num_beams", [1, 3])
def test_wide_generation_runs(wide_recap, data_files, num_beams):
    model, tok = wide_recap
    model.eval()
    (caption, stop_reason), _, _ = _generate(model, tok, data_files, num_beams=num_beams)
    assert isinstance(caption, str) and stop_reason in ("eos", "max_new_tokens")


def test_feature_width_check_uses_the_model_input(wide_recap, data_files, tmp_path):
    import train
    model, _ = wide_recap
    _, h5, _ = data_files
    train.check_feature_width(h5, train.model_input_width(model))      # 64-wide features: fine
    wrong = tmp_path / "wrong.hdf5"
    with h5py.File(wrong, "w") as f:
        f["x"] = np.zeros((ENC_LEN, WIDE), dtype=np.float32)
    with pytest.raises(SystemExit, match="96-wide features but the model reads 64-wide"):
        train.check_feature_width(str(wrong), train.model_input_width(model))


# ---- minimum caption length ----

def _eos_eager(model, eos_id, boost=100.0):
    """Make the model want to end every caption immediately, so the effect of
    min_new_tokens is visible: it adds `boost` to the end-of-caption logit."""
    def hook(module, inputs, output):
        output = output.clone()
        output[..., eos_id] += boost
        return output
    return model.decoder.lm_head.register_forward_hook(hook)


def _generate_ids(model, tok, data_files, num_beams, min_new_tokens, max_new_tokens=20):
    """Run generate_caption and return the raw generated suffix token ids."""
    seen = []
    original = model.generate

    def spy(*args, **kwargs):
        out = original(*args, **kwargs)
        seen.append(out[0].tolist())
        return out

    model.generate = spy
    try:
        ds = _dataset(data_files, tok)
        enc = ds[0]["encoder_hidden_states"].unsqueeze(0)
        prompt_ids = tok(build_prompt(RETRIEVED["abc_0"]), add_special_tokens=False)["input_ids"]
        _, reason = generate_caption(
            model=model, tokenizer=tok, encoder_hidden=enc, decoder_start_id=ds.dec_start,
            prompt_ids=prompt_ids, eos_id=tok.eos_token_id, max_new_tokens=max_new_tokens,
            num_beams=num_beams, device=torch.device("cpu"), length_penalty=0.0,
            return_stop_reason=True, min_new_tokens=min_new_tokens)
    finally:
        model.generate = original
    return seen[-1][1 + len(prompt_ids):], reason


@pytest.mark.parametrize("num_beams", [1, 3])
def test_min_new_tokens_delays_the_end_of_the_caption(recap, data_files, num_beams):
    model, tok = recap
    model.eval()
    eos = tok.eos_token_id
    handle = _eos_eager(model, eos)
    try:
        free, reason0 = _generate_ids(model, tok, data_files, num_beams, min_new_tokens=0)
        assert free[0] == eos and reason0 == "eos"            # ends at once when allowed
        for n in (3, 7):
            ids, reason = _generate_ids(model, tok, data_files, num_beams, min_new_tokens=n)
            assert eos not in ids[:n]                          # blocked for n tokens...
            assert ids[n] == eos and reason == "eos"           # ...then ends right away
    finally:
        handle.remove()


@pytest.mark.parametrize("num_beams", [1, 3])
def test_min_new_tokens_zero_changes_nothing(recap, data_files, num_beams):
    """0 must leave generation exactly as before: no minimum reaches
    generate(), and the caption equals one made without the option."""
    model, tok = recap
    model.eval()
    calls = []
    original = model.generate

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    model.generate = spy
    try:
        ds = _dataset(data_files, tok)
        enc = ds[0]["encoder_hidden_states"].unsqueeze(0)
        prompt_ids = tok(build_prompt(RETRIEVED["abc_0"]), add_special_tokens=False)["input_ids"]
        common = dict(model=model, tokenizer=tok, encoder_hidden=enc, decoder_start_id=ds.dec_start,
                      prompt_ids=prompt_ids, eos_id=tok.eos_token_id, max_new_tokens=12,
                      num_beams=num_beams, device=torch.device("cpu"), length_penalty=0.0)
        without = generate_caption(**common)
        with_zero = generate_caption(**common, min_new_tokens=0)
    finally:
        model.generate = original
    assert with_zero == without
    assert all(c.get("min_new_tokens") is None for c in calls)
    assert not any(isinstance(p, SuffixMinLengthLogitsProcessor)
                   for c in calls for p in c["logits_processor"])


def test_min_new_tokens_is_validated(monkeypatch):
    import evaluate
    base = ["evaluate.py", "--checkpoint", "c", "--csv_path", "x.csv", "--hdf5_path", "x.h5",
            "--retrieval_cache", "r.json", "--output_path", "o.json"]
    for bad in (["--min_new_tokens", "-1"], ["--min_new_tokens", "60"],
                ["--min_new_tokens", "10", "--max_new_tokens", "10"]):
        monkeypatch.setattr(sys, "argv", base + bad)
        with pytest.raises(SystemExit):
            evaluate.parse_args()
    monkeypatch.setattr(sys, "argv", base + ["--min_new_tokens", "10"])
    assert evaluate.parse_args().min_new_tokens == 10


def test_caption_end_tokens(recap):
    _, tok = recap
    ends = caption_end_token_ids(tok, tok.eos_token_id)
    assert tok.eos_token == "."                  # RECAP ends captions with "."
    assert tok.eos_token_id in ends and tok("\n", add_special_tokens=False)["input_ids"][0] in ends
    for tid in ends:
        text = tok.decode([tid])
        assert tid == tok.eos_token_id or "." in text or "\n" in text
    assert tok("a", add_special_tokens=False)["input_ids"][0] not in ends


@pytest.mark.parametrize("num_beams", [1, 3])
def test_min_new_tokens_holds_back_other_caption_ends(recap, data_files, num_beams):
    """EOS is "." for RECAP, but captions are also cut at other tokens (a
    newline here; "..." or ".," in GPT-2's vocabulary), so the minimum must
    block those too, or the kept caption would not get longer."""
    model, tok = recap
    model.eval()
    newline = tok("\n", add_special_tokens=False)["input_ids"]
    assert len(newline) == 1 and newline[0] != tok.eos_token_id
    newline = newline[0]
    handle = _eos_eager(model, newline)
    try:
        free, _ = _generate_ids(model, tok, data_files, num_beams, min_new_tokens=0)
        assert free[0] == newline
        assert clean_prediction(tok.decode(free).strip().lower(), GENERATION_STOP_STRINGS) == ""
        ends = set(caption_end_token_ids(tok, tok.eos_token_id))
        for n in (3, 7):
            ids, _ = _generate_ids(model, tok, data_files, num_beams, min_new_tokens=n)
            assert not ends & set(ids[:n]) and ids[n] == newline
            kept = clean_prediction(tok.decode(ids).strip().lower(), GENERATION_STOP_STRINGS)
            assert kept == tok.decode(ids[:n]).strip().lower() and kept
    finally:
        handle.remove()


# ---- several encoder layers, read by cross-attention as one sequence ----

LAYERS = [4, 8, 12]


def _layer_recap(model_dirs, decoder_dir=None, layers=LAYERS):
    clap_dir, gpt2_dir = model_dirs
    torch.manual_seed(0)
    return build_recap(encoder_name=clap_dir, decoder_name=decoder_dir or gpt2_dir,
                       cross_attention_reduce_factor=4, feature_layers=layers)


def _layer_files(data_files, tmp_path, n_layers=len(LAYERS)):
    """The same clips with n_layers layers side by side in the features."""
    csv, h5, cache = data_files
    wide = tmp_path / f"layers{n_layers}.hdf5"
    rng = np.random.default_rng(1)
    with h5py.File(h5, "r") as src, h5py.File(wide, "w") as dst:
        for key in src:
            extra = [rng.standard_normal((ENC_LEN, HIDDEN)).astype(np.float32) * (3 + i) for i in range(n_layers - 1)]
            dst.create_dataset(key, data=np.concatenate([*extra, src[key][()]], axis=1))
    return csv, str(wide), cache


def test_a_plain_model_has_no_layer_parts(recap):
    import train
    model, _ = recap
    assert model.layer_embedding is None and model.n_feature_layers == 1
    assert not any("layer_embedding" in k for k in model.state_dict())
    assert "feature_layers" not in model.config.to_dict()                  # its config is unchanged
    assert train.model_input_width(model) == HIDDEN


def test_layers_are_laid_end_to_end_with_their_tags(model_dirs):
    import torch.nn.functional as F
    model, _ = _layer_recap(model_dirs)
    assert model.config.feature_layers == LAYERS
    emb = model.layer_embedding
    assert emb.shape == (3, HIDDEN) and emb.requires_grad and not emb.any()     # starts at zero
    with torch.no_grad():
        emb.copy_(torch.arange(3.0)[:, None].expand(3, HIDDEN) * 10)            # 0, 10, 20: tells layers apart
    feats = torch.randn(2, ENC_LEN, 3 * HIDDEN) * torch.tensor([1.0, 5.0, 0.2]).repeat_interleave(HIDDEN)
    seq = model.layer_sequence(feats)
    assert seq.shape == (2, 3 * ENC_LEN, HIDDEN)
    for i in range(3):                             # layer after layer, time order kept inside each
        part = seq[:, i * ENC_LEN:(i + 1) * ENC_LEN]
        expected = F.layer_norm(feats[..., i * HIDDEN:(i + 1) * HIDDEN], (HIDDEN,)) + 10 * i
        assert torch.allclose(part, expected, atol=1e-5)
    with pytest.raises(ValueError, match="expected 3 layers of 64"):
        model.layer_sequence(torch.randn(2, ENC_LEN, 2 * HIDDEN))
    # One listed layer is a plain model: nothing to tag or lay out.
    one, _ = _layer_recap(model_dirs, layers=[8])
    assert one.layer_embedding is None and one.config.feature_layers == [8]


@pytest.mark.parametrize("wide", [False, True])
def test_cross_attention_reads_the_layer_sequence(model_dirs, wide_gpt2_dir, data_files, wide):
    import train
    decoder_dir = wide_gpt2_dir if wide else None
    model, tok = _layer_recap(model_dirs, decoder_dir)
    clap_dir, gpt2_dir = model_dirs
    torch.manual_seed(0)
    plain, _ = build_recap(encoder_name=clap_dir, decoder_name=decoder_dir or gpt2_dir,
                           cross_attention_reduce_factor=4)
    plain.load_state_dict({k: v for k, v in model.state_dict().items() if k != "layer_embedding"})
    with torch.no_grad():
        model.layer_embedding.normal_()
    assert train.model_input_width(model) == 3 * HIDDEN and train.model_input_width(plain) == HIDDEN
    assert (model.enc_to_dec_proj is not None) == wide
    batch = _batch(data_files, tok)
    feats = torch.randn(2, ENC_LEN, 3 * HIDDEN)
    model.eval(); plain.eval()
    with torch.no_grad():
        batch["encoder_outputs"] = feats
        got = _forward(model, batch).logits
        # The same as a plain model given the laid-out sequence directly.
        batch["encoder_outputs"] = model.layer_sequence(feats)
        assert torch.allclose(got, _forward(plain, batch).logits, atol=1e-5)
        # Every layer is read: changing any one of them changes the output.
        for i in range(3):
            other = feats.clone()
            other[..., i * HIDDEN:(i + 1) * HIDDEN] = torch.randn(2, ENC_LEN, HIDDEN)
            batch["encoder_outputs"] = other
            assert not torch.allclose(_forward(model, batch).logits, got, atol=1e-4)
        # A plain model refuses layered features only through its width check (train.py).
        batch["encoder_outputs"] = feats[..., :2 * HIDDEN]
        with pytest.raises(ValueError, match="expected 3 layers"):
            _forward(model, batch)


def test_layer_tags_train_with_cross_attention_and_survive_a_reload(model_dirs, wide_gpt2_dir, data_files, tmp_path):
    model, tok = _layer_recap(model_dirs, wide_gpt2_dir)
    batch = _batch(data_files, tok)
    batch["encoder_outputs"] = torch.randn(2, ENC_LEN, 3 * HIDDEN)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    model.train()
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    for _ in range(3):
        opt.zero_grad()
        loss = _forward(model, batch).loss
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
    changed = {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}
    assert {"layer_embedding", "enc_to_dec_proj.weight"} <= changed
    assert all(any(k in n for k in XATTN_PARAM_KEYS) for n in changed), sorted(changed)[:5]   # GPT-2 stays frozen
    model.eval()
    with torch.no_grad():
        ref = _forward(model, batch).logits
    model.save_pretrained(tmp_path)
    tok.save_pretrained(tmp_path)
    assert json.loads((tmp_path / "config.json").read_text())["feature_layers"] == LAYERS
    loaded, _ = load_recap_checkpoint(str(tmp_path))
    loaded.eval()
    assert torch.equal(loaded.layer_embedding, model.layer_embedding) and loaded.layer_embedding.any()
    with torch.no_grad():
        assert torch.allclose(_forward(loaded, batch).logits, ref, atol=1e-5)
    for num_beams in (1, 3):                       # generation, with beams copying the features
        caption, stop_reason = generate_caption(
            model=loaded, tokenizer=tok, encoder_hidden=batch["encoder_outputs"][:1], decoder_start_id=tok.eos_token_id,
            prompt_ids=tok(build_prompt(RETRIEVED["abc_0"]), add_special_tokens=False)["input_ids"],
            eos_id=tok.eos_token_id, max_new_tokens=6, num_beams=num_beams, device=torch.device("cpu"),
            length_penalty=0.0, return_stop_reason=True)
        assert isinstance(caption, str) and stop_reason in ("eos", "max_new_tokens")


def _xattn_argv(model_dirs, decoder_dir, files, out, *extra):
    csv, h5, cache = files
    return ["train.py", "--arch", "xattn", "--encoder_name", model_dirs[0], "--decoder_name", decoder_dir,
            "--cross_attention_reduce_factor", "4",
            "--train_csv", csv, "--train_hdf5", h5, "--train_retrieval_cache", cache,
            "--val_csv", csv, "--val_hdf5", h5, "--val_retrieval_cache", cache,
            "--output_dir", str(out), "--rag", "--retrieval_k", "2", "--retrieval_strategy", "topk",
            "--num_train_epochs", "2", "--per_device_train_batch_size", "1", "--per_device_eval_batch_size", "2",
            "--learning_rate", "1e-2", "--eval_save_strategy", "epoch", "--save_total_limit", "2",
            "--num_workers", "0", "--logging_steps", "1", *extra]


def test_train_py_with_layers_for_cross_attention(monkeypatch, model_dirs, wide_gpt2_dir, data_files, tmp_path, capsys):
    import evaluate
    import train
    from safetensors.torch import load_file
    from model.prefix_lm import load_captioner
    files = _layer_files(data_files, tmp_path, n_layers=2)
    out = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", _xattn_argv(model_dirs, wide_gpt2_dir, files, out, "--feature_layers", "4,12"))
    train.main()
    assert "[layers] cross-attention reads encoder layers [4, 12] as one sequence" in capsys.readouterr().out
    assert json.loads((out / "config.json").read_text())["feature_layers"] == [4, 12]
    saved = load_file(str(out / "model.safetensors"))
    assert saved["layer_embedding"].shape == (2, HIDDEN) and saved["layer_embedding"].any()      # trained
    model = load_captioner(str(out))
    assert model.n_feature_layers == 2 and torch.equal(model.layer_embedding, saved["layer_embedding"])
    # evaluate.py reads the same layered features.
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--checkpoint", str(out), "--csv_path", files[0],
                                      "--hdf5_path", files[1], "--retrieval_cache", files[2],
                                      "--output_path", str(tmp_path / "p.json"), "--max_new_tokens", "4", "--device", "cpu"])
    evaluate.main()
    assert len(json.loads((tmp_path / "p.json").read_text())) == 2
    # The features must hold the stated layers, and plain features do not fit a layered model.
    for bad, data, message in ((["--feature_layers", "1,2,3"], files, "does not split"),
                               (["--feature_layers", "4,12"], data_files, "64-wide features but the model reads 128-wide"),
                               ([], files, "128-wide features but the model reads 64-wide")):
        monkeypatch.setattr(sys, "argv", _xattn_argv(model_dirs, wide_gpt2_dir, data, tmp_path / "x", *bad))
        with pytest.raises(SystemExit, match=message):
            train.main()
    # The prefix model's layer options do not apply here.
    for bad in (["--layer_merge", "concat"], ["--layer_mix_lr", "1e-2"]):
        monkeypatch.setattr(sys, "argv", _xattn_argv(model_dirs, wide_gpt2_dir, files, tmp_path / "x",
                                                     "--feature_layers", "4,12", *bad))
        with pytest.raises(SystemExit):
            train.parse_args()
