"""style_prior/enclap_lm.py: style LMs in EnCLAP's layout, and the caption sets they learn.

A tiny BART-style tokenizer (<s> 0, <pad> 1, </s> 2, <unk> 3, byte-level BPE) and a tiny
BartForCausalLM stand in for facebook/bart-large's tokenizer and facebook/bart-base. The last test
uses the real tokenizers when they are in the Hugging Face cache (on PACE) and is skipped otherwise.
"""
import json
from pathlib import Path

import pandas as pd
import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from transformers import BartConfig, BartForCausalLM, BartTokenizerFast

from style_prior import enclap_lm, lm_format
from style_prior.fusion import LMScorer
from style_prior.lm_utils import load_style_lm

CAPTIONS = ["A dog barks while a man talks.", "Rain falls on a tin roof.", "Birds chirp in the distance.",
            "A car engine idles and then revs up.", "Water drips slowly into a metal sink.",
            "A crowd cheers and claps loudly.", "Wind blows through the trees.", "A bell rings twice.",
            "Someone types on a keyboard.", "A door creaks open and slams shut.", "A cat meows softly.",
            "Footsteps on a wooden floor.", "a man speaks", "Thunder rumbles far away.",
            "A train passes by with a horn.", "Children play and laugh outside.", "A clock ticks.",
            "Paper is being crumpled.", "A motorcycle accelerates.", "An alarm beeps repeatedly."]


@pytest.fixture(scope="module")
def bart_tokenizer(tmp_path_factory):
    bpe = Tokenizer(models.BPE(unk_token="<unk>"))
    bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    bpe.decoder = decoders.ByteLevel()
    bpe.train_from_iterator(CAPTIONS * 20, trainers.BpeTrainer(
        vocab_size=300, special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    folder = tmp_path_factory.mktemp("tiny_bart_tokenizer")
    bpe.model.save(str(folder))
    tok = BartTokenizerFast(vocab_file=str(folder / "vocab.json"), merges_file=str(folder / "merges.txt"))
    assert (tok.bos_token_id, tok.pad_token_id, tok.eos_token_id) == (0, 1, 2)
    return tok


@pytest.fixture(scope="module")
def base_model(bart_tokenizer, tmp_path_factory):
    torch.manual_seed(0)
    folder = tmp_path_factory.mktemp("tiny_bart_base")
    BartForCausalLM(BartConfig(vocab_size=len(bart_tokenizer), d_model=32, decoder_layers=1, decoder_attention_heads=2,
                               decoder_ffn_dim=64, encoder_layers=1, encoder_attention_heads=2, encoder_ffn_dim=64,
                               max_position_embeddings=64, is_decoder=True, is_encoder_decoder=False)
                    ).save_pretrained(folder)
    return folder


# ---------- the layout ----------

def test_example_is_their_decoder_input(bart_tokenizer):
    from transformers.models.bart.modeling_bart import shift_tokens_right
    for caption in CAPTIONS:
        # their data/preprocess.py: labels = tokenizer(text_target=caption); BART shifts them right after 2
        labels = bart_tokenizer(text_target=caption)["input_ids"]
        decoder_input = shift_tokens_right(torch.tensor([labels]), pad_token_id=1, decoder_start_token_id=2)[0].tolist()
        input_ids, lm_labels = enclap_lm.lm_example(bart_tokenizer, caption)
        assert input_ids == decoder_input[: len(input_ids)] and len(input_ids) == len(labels)
        assert input_ids[:2] == [2, 0] and lm_labels[0] == -100 and lm_labels[1:] == labels[1:]
        assert lm_labels[-1] == 2


def test_captions_keep_their_casing(bart_tokenizer):
    assert enclap_lm.caption_ids(bart_tokenizer, "A dog barks.") != enclap_lm.caption_ids(bart_tokenizer, "a dog barks.")
    ids = enclap_lm.caption_ids(bart_tokenizer, "A dog barks.")
    assert bart_tokenizer.decode(ids, skip_special_tokens=True) == "A dog barks."


def test_long_captions_are_cut_keeping_the_end(bart_tokenizer):
    caption = " ".join(CAPTIONS)
    input_ids, labels = enclap_lm.lm_example(bart_tokenizer, caption, max_length=16)
    assert len(input_ids) == len(labels) == 16 and labels[-1] == 2 and input_ids[:2] == [2, 0]


def test_layout_checks_both_ways(bart_tokenizer, tokenizer):
    info = enclap_lm.layout(bart_tokenizer)
    assert info["prefix_ids"] == [2, 0] and info["layout"] == "enclap"
    assert info["vocab_fingerprint"] == lm_format.vocab_fingerprint(bart_tokenizer)
    assert enclap_lm.layout(tokenizer)["vocab_fingerprint"] != info["vocab_fingerprint"]
    enclap_lm.check_compatible("lm", info, bart_tokenizer)
    for change in ({"prefix_ids": [2]}, {"eos_token_id": 50256}, {"vocab_fingerprint": "0"}, {"layout": None}):
        with pytest.raises(SystemExit, match="cannot be fused with EnCLAP"):
            enclap_lm.check_compatible("lm", {**info, **change}, bart_tokenizer)
    gpt2_info = lm_format.layout(tokenizer, 7)          # a style LM of our GPT-2 captioners
    with pytest.raises(SystemExit, match="cannot be fused with EnCLAP"):
        enclap_lm.check_compatible("lm", gpt2_info, bart_tokenizer)
    with pytest.raises(SystemExit, match="cannot be fused with this captioner"):
        lm_format.check_compatible("lm", info, tokenizer, 7)


# ---------- the caption sets ----------

def their_csvs(root: Path):
    csv = root / "csv"
    (csv / "audiocaps").mkdir(parents=True)
    (csv / "clotho").mkdir(parents=True)
    pd.DataFrame({"file_path": [f"train/Y{i}.npy" for i in range(6)],
                  "caption": ["A dog barks", "Rain falls.", "", "A Man speaks", "b", "c"]}
                 ).to_csv(csv / "audiocaps" / "train.csv", index=False)
    pd.DataFrame({"file_path": ["train/Santa Motor.npy"] * 2 + ["train/rain, light.npy"] * 2 + ["train/door.npy"],
                  "caption": ["A motor hums.", "An engine runs", "Rain falls lightly.", "rain", "A door shuts."]}
                 ).to_csv(csv / "clotho" / "train.csv", index=False)
    pd.DataFrame({"file_path": ["valid/door.npy"], **{f"caption_{i}": "x" for i in range(1, 6)}}
                 ).to_csv(csv / "clotho" / "valid.csv", index=False)
    return csv


def test_their_training_captions(tmp_path):
    csv = their_csvs(tmp_path)
    ours = tmp_path / "our_test.csv"
    pd.DataFrame({"file_name": ["rain, light.wav"] * 5, "caption": ["r."] * 5}).to_csv(ours, index=False)
    report = enclap_lm.make_captions(tmp_path, tmp_path / "out", [csv / "clotho" / "valid.csv", ours])
    assert json.loads((tmp_path / "out" / "audiocaps.json").read_text()) == ["A dog barks", "Rain falls.",
                                                                            "A Man speaks", "b", "c"]
    assert json.loads((tmp_path / "out" / "clotho.json").read_text()) == ["A motor hums.", "An engine runs"]
    assert report["clotho"]["left_out_clips"] == ["door", "rain, light"] and report["audiocaps"]["empty"] == 1
    assert json.loads((tmp_path / "out" / "captions.json").read_text())["clotho"]["captions"] == 2


def test_too_many_shared_clips_stop(tmp_path, monkeypatch):
    csv = their_csvs(tmp_path)
    monkeypatch.setattr(enclap_lm, "MAX_SHARED", 1)
    with pytest.raises(SystemExit, match="not separate splits"):
        enclap_lm.training_captions(csv / "clotho" / "train.csv", {"Santa Motor", "door"})
    with pytest.raises(SystemExit, match="file_path and caption"):
        enclap_lm.training_captions(csv / "clotho" / "valid.csv")


# ---------- training ----------

def test_train_and_load(tmp_path, bart_tokenizer, base_model):
    captions = tmp_path / "clotho.json"
    captions.write_text(json.dumps(CAPTIONS))
    info = enclap_lm.train(str(captions), str(tmp_path / "lm"), tokenizer_name="tiny", base_model=str(base_model),
                           epochs=2, batch_size=4, device="cpu", tokenizer=bart_tokenizer)
    assert info["layout"] == "enclap" and info["n_heldout"] == 1 and info["best_epoch"] in (1, 2)
    assert info["heldout_loss"] <= info["heldout_loss_before"]
    model, tok, read = load_style_lm(str(tmp_path / "lm"), "cpu")
    assert type(model).__name__ == "BartForCausalLM" and read == json.loads((tmp_path / "lm" / "style_lm.json").read_text())
    enclap_lm.check_compatible(str(tmp_path / "lm"), read, bart_tokenizer)
    # at decoding time the LM sees [2, 0] and what EnCLAP wrote after it
    generated = torch.tensor([[2, 0] + enclap_lm.caption_ids(bart_tokenizer, "A dog barks.")[:3]])
    got = LMScorer(model, enclap_lm.PREFIX, len(enclap_lm.PREFIX))(generated)
    want = torch.log_softmax(model(input_ids=generated).logits[:, -1, :].float(), dim=-1)
    assert torch.allclose(got, want)


def test_train_refuses_another_vocabulary(tmp_path, bart_tokenizer):
    folder = tmp_path / "base"
    BartForCausalLM(BartConfig(vocab_size=len(bart_tokenizer) + 5, d_model=16, decoder_layers=1, decoder_attention_heads=2,
                               decoder_ffn_dim=32, max_position_embeddings=64, is_decoder=True,
                               is_encoder_decoder=False)).save_pretrained(folder)
    captions = tmp_path / "c.json"
    captions.write_text(json.dumps(CAPTIONS))
    with pytest.raises(SystemExit, match="do not share a vocabulary"):
        enclap_lm.train(str(captions), str(tmp_path / "lm"), base_model=str(folder), device="cpu",
                        tokenizer=bart_tokenizer)
    assert not (tmp_path / "lm").exists()


def test_the_real_tokenizers_share_a_vocabulary():
    from transformers import AutoTokenizer
    try:
        large = AutoTokenizer.from_pretrained("facebook/bart-large", local_files_only=True)
        base = AutoTokenizer.from_pretrained("facebook/bart-base", local_files_only=True)
    except OSError:
        pytest.skip("facebook/bart-large and bart-base tokenizers are not in the Hugging Face cache")
    assert lm_format.vocab_fingerprint(large) == lm_format.vocab_fingerprint(base)
    assert enclap_lm.caption_ids(large, "A woman talks nearby as water pours.")[-1] == 2


def test_train_refuses_a_base_model_missing_decoder_weights(tmp_path, bart_tokenizer, base_model):
    import safetensors.torch
    folder = tmp_path / "broken"
    weights = safetensors.torch.load_file(str(base_model / "model.safetensors"))
    broken = {k: v for k, v in weights.items() if "layers.0.fc1" not in k}
    folder.mkdir()
    safetensors.torch.save_file(broken, str(folder / "model.safetensors"), metadata={"format": "pt"})
    (folder / "config.json").write_text((base_model / "config.json").read_text())
    captions = tmp_path / "c.json"
    captions.write_text(json.dumps(CAPTIONS))
    with pytest.raises(SystemExit, match="decoder weights were not found"):
        enclap_lm.train(str(captions), str(tmp_path / "lm"), base_model=str(folder), device="cpu",
                        tokenizer=bart_tokenizer)


def test_a_whole_bart_checkpoint_gives_its_embeddings(tmp_path):
    """facebook/bart-base is saved as a BartModel: its embeddings are shared.weight, which BartForCausalLM
    does not load by itself."""
    from transformers import BartModel
    torch.manual_seed(1)
    whole = BartModel(BartConfig(vocab_size=50, d_model=16, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2,
                                 decoder_attention_heads=2, encoder_ffn_dim=32, decoder_ffn_dim=32,
                                 max_position_embeddings=64))
    whole.save_pretrained(tmp_path / "bart")
    model = enclap_lm.load_base(str(tmp_path / "bart"))
    assert torch.equal(model.get_input_embeddings().weight, whole.shared.weight)
    assert torch.equal(model.lm_head.weight, whole.shared.weight)
    for name, value in whole.decoder.state_dict().items():
        assert torch.equal(model.model.decoder.state_dict()[name], value), name
