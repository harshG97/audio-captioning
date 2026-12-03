"""FENSE: the two models as the reference code runs them (on tiny models with
random weights), the arithmetic, what is stored, and the table."""
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from style_prior import by_style, fense
from style_prior.tests.test_by_style import plain_tokenize

WORDS = ("a dog barks rain falls on roof man speaks an engine in idling and is speaking then cat meows wind "
         "blows loudly while birds chirp").split()
TINY = "tiny-bert"


def tiny_bert(folder: Path, seed: int) -> BertConfig:
    folder.mkdir(parents=True)
    (folder / "vocab.txt").write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]) + "\n")
    BertTokenizerFast(vocab_file=str(folder / "vocab.txt"), do_lower_case=True).save_pretrained(folder)
    torch.manual_seed(seed)
    return BertConfig(vocab_size=5 + len(WORDS), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                      intermediate_size=64, max_position_embeddings=80)


def sentence_model(folder: Path, seed: int = 0, pooling=None, modules=None) -> Path:
    BertModel(tiny_bert(folder, seed)).save_pretrained(folder)
    (folder / "modules.json").write_text(json.dumps(modules or [
        {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
        {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"}]))
    (folder / "sentence_bert_config.json").write_text(json.dumps({"max_seq_length": 128, "do_lower_case": False}))
    (folder / "1_Pooling").mkdir()
    (folder / "1_Pooling" / "config.json").write_text(json.dumps(pooling or {
        "word_embedding_dimension": 32, "pooling_mode_cls_token": False, "pooling_mode_mean_tokens": True,
        "pooling_mode_max_tokens": False, "pooling_mode_mean_sqrt_len_tokens": False}))
    return folder


def checkpoint(root: Path, drop=None) -> Path:
    """A detector checkpoint in the layout of the reference file, old buffer included."""
    config = BertConfig.from_pretrained(str(root / TINY))
    torch.manual_seed(2)
    state = fense._Classifier(config, 6).state_dict()
    state["encoder.embeddings.position_ids"] = torch.arange(80).unsqueeze(0)
    if drop:
        state.pop(drop)
    path = root / f"{fense.ECHECKER}.ckpt"
    torch.save({"model_type": TINY, "num_classes": 6, "state_dict": state}, path)
    return path


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    root = tmp_path_factory.mktemp("fense_models")
    sentence_model(root / "paraphrase-TinyBERT-L6-v2")
    tiny_bert(root / TINY, 1).save_pretrained(root / TINY)
    checkpoint(root)
    return root


@pytest.fixture(scope="module")
def encoder(models):
    return fense.SentenceEncoder(models / "paraphrase-TinyBERT-L6-v2", torch.device("cpu"))


@pytest.fixture(scope="module")
def detector(models):
    return fense.ErrorDetector(models / f"{fense.ECHECKER}.ckpt", models, torch.device("cpu"))


# ---------- sentence embeddings ----------

def test_an_embedding_is_the_mean_over_the_sentences_own_tokens_at_length_one(encoder, models):
    folder = models / "paraphrase-TinyBERT-L6-v2"
    tok, model = BertTokenizerFast.from_pretrained(str(folder)), BertModel.from_pretrained(str(folder)).eval()
    sentences = ["a dog barks", "rain falls on a roof while birds chirp loudly", "wind"]
    got = encoder.encode(sentences, batch_size=2)                       # batches of unequal length: padding at work
    for sentence, row in zip(sentences, got):
        with torch.no_grad():
            tokens = model(**tok(sentence, return_tensors="pt")).last_hidden_state[0]      # alone: no padding
        mean = tokens.mean(dim=0)
        assert torch.allclose(row, mean / mean.norm(), atol=1e-5)
        assert row.norm().item() == pytest.approx(1.0, abs=1e-5)
    assert got.shape == (3, 32) and encoder.encode([]).shape == (0, 32)
    assert float(got[0] @ encoder.encode(["  a dog barks "])[0]) == pytest.approx(1.0, abs=1e-5)       # stripped, as the reference does


def test_a_model_that_pools_another_way_is_refused(tmp_path):
    cls = {"pooling_mode_cls_token": True, "pooling_mode_mean_tokens": False}
    with pytest.raises(SystemExit, match="mean over tokens only"):
        fense.SentenceEncoder(sentence_model(tmp_path / "cls", pooling=cls), torch.device("cpu"))
    both = {"pooling_mode_cls_token": True, "pooling_mode_mean_tokens": True}
    with pytest.raises(SystemExit, match="mean over tokens only"):
        fense.SentenceEncoder(sentence_model(tmp_path / "both", pooling=both), torch.device("cpu"))
    three = [{"idx": 0, "path": "", "type": "sentence_transformers.models.Transformer"},
             {"idx": 1, "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
             {"idx": 2, "path": "2_Dense", "type": "sentence_transformers.models.Dense"}]
    with pytest.raises(SystemExit, match="Transformer \\+ Pooling only"):
        fense.SentenceEncoder(sentence_model(tmp_path / "dense", modules=three), torch.device("cpu"))
    plain = tmp_path / "plain"
    BertModel(tiny_bert(plain, 0)).save_pretrained(plain)
    with pytest.raises(SystemExit, match="not a complete sentence-transformers model folder"):
        fense.SentenceEncoder(plain, torch.device("cpu"))


def test_lower_casing_follows_the_models_own_setting(tmp_path):
    folder = sentence_model(tmp_path / "m")
    (folder / "sentence_bert_config.json").write_text(json.dumps({"max_seq_length": 6, "do_lower_case": True}))
    encoder = fense.SentenceEncoder(folder, torch.device("cpu"))
    assert encoder.lower and encoder.max_length == 6
    long = "a dog barks while rain falls on a roof and wind blows"
    assert torch.allclose(encoder.encode([long]), encoder.encode(["a dog barks while"]), atol=1e-6)    # cut at 6 tokens


# ---------- the error detector ----------

def test_the_error_probability_is_the_last_class_of_the_reference_classifier(detector, models):
    states = torch.load(models / f"{fense.ECHECKER}.ckpt", weights_only=True)["state_dict"]
    bert = BertModel(BertConfig.from_pretrained(str(models / TINY))).eval()
    bert.load_state_dict({k[len("encoder."):]: v for k, v in states.items()
                          if k.startswith("encoder.") and not k.endswith("position_ids")})
    tok = BertTokenizerFast.from_pretrained(str(models / TINY))
    sentences = ["a dog barks", "an engine in idling and a man is speaking and then"]
    got = detector.probabilities(sentences, batch_size=1)
    for sentence, p in zip(sentences, got):
        batch = tok(sentence, padding="max_length", max_length=64, return_tensors="pt")
        assert batch["input_ids"].shape == (1, 64)
        with torch.no_grad():
            first = bert(**batch).last_hidden_state[0, 0]
        logits = first @ states["clf.weight"].T + states["clf.bias"]
        assert p == pytest.approx(torch.sigmoid(logits)[-1].item(), abs=1e-6)
    assert got.shape == (2,) and detector.probabilities([]).shape == (0,)


def test_case_and_punctuation_do_not_reach_the_detector(detector):
    plain, marked = detector.probabilities(["a dog barks and a cat meows", "A dog barks, and a cat meows!"])
    assert plain == pytest.approx(marked, abs=1e-7)


def test_a_checkpoint_that_does_not_fill_the_model_is_refused(tmp_path):
    tiny_bert(tmp_path / TINY, 1).save_pretrained(tmp_path / TINY)
    path = checkpoint(tmp_path, drop="clf.bias")
    with pytest.raises(RuntimeError, match="clf.bias"):
        fense.ErrorDetector(path, tmp_path, torch.device("cpu"))
    path = checkpoint(tmp_path)
    with pytest.raises(SystemExit, match="not the reference checkpoint"):
        fense.ErrorDetector(path, tmp_path, torch.device("cpu"), expected_sha256="0" * 64)
    fense.ErrorDetector(path, tmp_path, torch.device("cpu"), expected_sha256=fense.sha256(path))
    with pytest.raises(SystemExit, match="missing .*nowhere.ckpt"):
        fense.ErrorDetector(tmp_path / "nowhere.ckpt", tmp_path, torch.device("cpu"))
    os.rename(tmp_path / TINY, tmp_path / "moved")
    with pytest.raises(SystemExit, match=f"the detector is a {TINY}"):
        fense.ErrorDetector(path, tmp_path, torch.device("cpu"))


@pytest.mark.skipif(not os.environ.get("FENSE_REAL_CKPT"), reason="set FENSE_REAL_CKPT to the reference checkpoint")
def test_the_reference_checkpoint_fills_a_standard_bert(tmp_path):
    folder = tmp_path / "bert-base-uncased"
    tiny_bert(folder, 0)
    BertConfig().save_pretrained(folder)                    # the defaults are bert-base-uncased
    fense.ErrorDetector(Path(os.environ["FENSE_REAL_CKPT"]), tmp_path, torch.device("cpu"), fense.ECHECKER_SHA256)


# ---------- the arithmetic ----------

def test_an_error_takes_nine_tenths_only_above_the_threshold():
    sbert, prob = np.array([0.8, 0.8, 0.8, -0.2]), np.array([0.1, 0.9, 0.9001, 0.99])
    assert fense.fense_of(sbert, prob).tolist() == pytest.approx([0.8, 0.8, 0.08, -0.02])


class Words:
    """Stands in for the sentence model: one axis per word, so the cosine of
    two sentences is their shared words over the geometric mean of their sizes."""

    def __init__(self):
        self.calls = []

    def encode(self, sentences, batch_size=64):
        self.calls.append(list(sentences))
        rows = torch.zeros((len(sentences), len(WORDS)))
        for i, sentence in enumerate(sentences):
            for word in set(sentence.split()):
                rows[i, WORDS.index(word)] = 1.0
        return torch.nn.functional.normalize(rows, dim=1)


class EndsBadly:
    """Stands in for the detector: a caption ending in 'then' is broken."""

    def probabilities(self, sentences, batch_size=64):
        return np.array([0.97 if s.split()[-1:] == ["then"] else 0.05 for s in sentences])


@pytest.fixture
def tokenized(monkeypatch):
    monkeypatch.setattr(by_style, "tokenize", plain_tokenize)


def test_similarity_is_the_mean_over_the_clips_own_references(tokenized):
    preds = {"x": {"prediction": "A dog barks.", "references": ["a dog barks.", "rain falls."]},
             "y": {"prediction": "rain falls and then", "references": ["Rain falls.", "rain falls on a roof.", "wind blows."]}}
    words = Words()
    sbert, prob = fense.Scorer(words, EndsBadly()).parts(preds)
    assert sbert.tolist() == pytest.approx([(1 + 0) / 2, (2 / math.sqrt(8) + 2 / math.sqrt(20) + 0) / 3], abs=1e-6)
    assert prob.tolist() == [0.05, 0.97]
    # Captions and references reach the models tokenized (lower case, no full stop), references first.
    assert words.calls == [["a dog barks", "rain falls", "rain falls", "rain falls on a roof", "wind blows"],
                           ["a dog barks", "rain falls and then"]]


def test_the_references_of_a_set_are_embedded_once(tokenized):
    refs = {"x": ["a dog barks."], "y": ["rain falls."]}
    make = lambda a, b: {"x": {"prediction": a, "references": refs["x"]}, "y": {"prediction": b, "references": refs["y"]}}
    words = Words()
    scorer = fense.Scorer(words, EndsBadly())
    first, _ = scorer.parts(make("a dog", "rain"))
    second, _ = scorer.parts(make("rain", "a dog"))
    assert len(words.calls) == 3 and first.tolist() != second.tolist()
    other = {"x": {"prediction": "a dog", "references": ["wind blows."]}}
    scorer.parts(other)
    assert len(words.calls) == 5                            # other references: embedded again


def test_scores_follow_the_order_of_the_captions_file(tokenized, monkeypatch):
    preds = {"b": {"prediction": "rain falls", "references": ["rain falls"]},
             "a": {"prediction": "a dog barks and then", "references": ["wind blows"]}}
    backwards = lambda gts, res: tuple(dict(reversed(list(d.items()))) for d in plain_tokenize(gts, res))
    monkeypatch.setattr(by_style, "tokenize", backwards)                # a tokenizer that hands the clips back reordered
    sbert, prob = fense.Scorer(Words(), EndsBadly()).parts(preds)
    assert sbert.tolist() == pytest.approx([1.0, 0.0]) and prob.tolist() == [0.05, 0.97]


def test_with_the_tiny_models_the_parts_are_what_each_model_gives(tokenized, encoder, detector):
    preds = {"x": {"prediction": "A dog barks.", "references": ["a dog barks loudly.", "rain falls."]}}
    sbert, prob = fense.Scorer(encoder, detector).parts(preds)
    e = encoder.encode(["a dog barks", "a dog barks loudly", "rain falls"])
    assert sbert[0] == pytest.approx(float((e[0] @ e[1] + e[0] @ e[2]) / 2), abs=1e-6)
    assert prob[0] == pytest.approx(detector.probabilities(["a dog barks"])[0], abs=1e-7)


# ---------- the self-check ----------

class Pair:
    def __init__(self, cut, whole):
        self.values = np.array([cut, whole])

    def probabilities(self, sentences, batch_size=64):
        assert list(sentences) == [fense.CUT_OFF, fense.COMPLETE]
        return self.values


def test_the_self_check_wants_the_cut_off_caption_flagged(capsys):
    fense.self_check(Words(), Pair(0.97, 0.10))
    out = capsys.readouterr().out
    assert "fluency error 0.970 for a caption cut off in mid-sentence, 0.100 for the same caption complete" in out
    for cut, whole in ((0.80, 0.10), (0.95, 0.99)):
        with pytest.raises(SystemExit, match="does not flag a caption that is cut off"):
            fense.self_check(Words(), Pair(cut, whole))
    fense.self_check(Words(), Pair(0.99, 0.95))
    assert "also flags the complete caption" in capsys.readouterr().out


def test_the_self_check_wants_a_sentence_to_equal_itself():
    class Off(Words):
        def encode(self, sentences, batch_size=64):
            return 0.9 * super().encode(sentences, batch_size)
    with pytest.raises(SystemExit, match="similarity 0.8100 with itself"):
        fense.self_check(Off(), Pair(0.97, 0.10))

    class Blind(Words):
        def encode(self, sentences, batch_size=64):
            return torch.nn.functional.normalize(torch.ones((len(sentences), 4)), dim=1)
    with pytest.raises(SystemExit, match="with an unrelated one"):
        fense.self_check(Blind(), Pair(0.97, 0.10))


def test_untrained_models_do_not_pass_for_the_real_ones(encoder, detector):
    """Random weights load without complaint; the self-check is what tells them apart."""
    with pytest.raises(SystemExit, match="self-check failed"):
        fense.self_check(encoder, detector)


# ---------- the models folder ----------

def test_nothing_is_fetched_when_everything_is_there(models, monkeypatch, capsys):
    import huggingface_hub

    def no_network(*args, **kwargs):
        raise AssertionError("tried to download")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", no_network)
    monkeypatch.setattr(fense.urllib.request, "urlretrieve", no_network)
    monkeypatch.setattr(fense, "ECHECKER_SHA256", fense.sha256(models / f"{fense.ECHECKER}.ckpt"))
    fense.download(models)
    assert capsys.readouterr().out == ""
    encoder, detector = fense.load_models(models, torch.device("cpu"))
    assert isinstance(encoder, fense.SentenceEncoder) and isinstance(detector, fense.ErrorDetector)


def test_without_models_or_internet_the_message_says_what_to_run(tmp_path, monkeypatch):
    import huggingface_hub

    def offline(*args, **kwargs):
        raise OSError("Network is unreachable")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", offline)
    with pytest.raises(SystemExit) as stopped:
        fense.load_models(tmp_path / "fense", torch.device("cpu"))
    assert f"python -m style_prior.fense --download --models_dir {tmp_path / 'fense'}" in str(stopped.value)
    assert "Network is unreachable" in str(stopped.value)


def test_a_download_with_the_wrong_content_is_not_kept(models, tmp_path, monkeypatch):
    import shutil
    shutil.copytree(models / "paraphrase-TinyBERT-L6-v2", tmp_path / "paraphrase-TinyBERT-L6-v2")
    monkeypatch.setattr(fense.urllib.request, "urlretrieve", lambda url, path: Path(path).write_bytes(b"not it"))
    with pytest.raises(SystemExit, match="does not have the reference SHA-256"):
        fense.download(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["paraphrase-TinyBERT-L6-v2"]


# ---------- stored scores and the table ----------

REFS = {f"c{i}": [f"{w} {v}.", f"a {w} {v} loudly."] for i, (w, v) in enumerate(
    [("dog", "barks"), ("cat", "meows"), ("rain", "falls"), ("wind", "blows"), ("man", "speaks"), ("engine", "idling")])}


def captions(make):
    return {clip: {"prediction": make(*refs[0].rstrip(".").split()), "references": refs} for clip, refs in REFS.items()}


@pytest.fixture
def run(tmp_path, tokenized):
    run = tmp_path / "c_paper_k0_x_s42"
    out = run / "style_prior"
    out.mkdir(parents=True)
    (out / "inputs.txt").write_text("FEAT_DIR=/f\nSET_test=data/test.csv:test\nDECODING=x\n")
    settings = {("base", ""): lambda w, v: w,                                           # one word
                ("length", "eos-1"): lambda w, v: f"a {w}",                             # two
                ("length", "eos-2"): lambda w, v: f"a {w} and then",                    # four, and broken
                ("clotho/lm", "a0.3_b0.6"): lambda w, v: f"a {w} {v}",                  # three
                ("clotho/lm", "a0.3_b0.6_eos-1"): lambda w, v: f"{w} {v} loudly and then"}
    for (folder, stem), make in settings.items():
        (out / folder).mkdir(parents=True, exist_ok=True)
        (out / folder / f"preds_test{f'_{stem}' if stem else ''}.json").write_text(json.dumps(captions(make)))
    (run / "decode").mkdir()
    (run / "decode" / "preds_test_lp1.json").write_text(json.dumps(captions(lambda w, v: w)))
    (run / "decode" / "metrics_test_lp1.json").write_text(json.dumps({"CIDEr": 1.0, "mean_words": 1.0}))
    return run


def metrics_for(run):
    """The table lists what has a metrics file, as decode leaves it after scoring."""
    for path in (run / "style_prior").rglob("preds_*.json"):
        path.with_name(path.name.replace("preds_", "metrics_")).write_text(json.dumps({"CIDEr": 0.5, "mean_words": 2.0}))


def test_every_setting_is_scored_once_and_kept_next_to_its_captions(run):
    metrics_for(run)
    words = Words()
    record = fense.analyse(str(run), None, fense.Scorer(words, EndsBadly()), resamples=200)
    out = run / "style_prior"
    assert sorted(str(p.relative_to(out)) for p in out.rglob("fense_*.json")) == [
        "base/fense_test.json", "clotho/lm/fense_test_a0.3_b0.6.json", "clotho/lm/fense_test_a0.3_b0.6_eos-1.json",
        "length/fense_test_eos-1.json", "length/fense_test_eos-2.json"]
    assert not list((run / "decode").glob("fense_*"))                   # another job's folder is left alone
    kept = json.loads((out / "clotho" / "lm" / "fense_test_a0.3_b0.6.json").read_text())
    assert kept["n_clips"] == 6 and set(kept["clips"]) == set(REFS) and kept["error_rate"] == 0.0
    # "a dog barks" against "dog barks" and "a dog barks loudly": (2/sqrt(6) + 3/sqrt(12)) / 2
    assert kept["clips"]["c0"] == {"sbert": pytest.approx((2 / math.sqrt(6) + 3 / math.sqrt(12)) / 2, abs=1e-6),
                                   "error_prob": 0.05}
    assert kept["FENSE"] == pytest.approx(kept["SBERT_sim"])
    calls = len(words.calls)
    again = fense.analyse(str(run), None, fense.Scorer(words, EndsBadly()), resamples=200)
    assert len(words.calls) == calls and again == record                # nothing scored twice, same numbers
    assert fense.analyse(str(run), None, None, resamples=200) == record


def test_the_table_reads_fense_against_plain_decoding_and_the_length_control(run):
    metrics_for(run)
    record = fense.analyse(str(run), None, fense.Scorer(Words(), EndsBadly()), resamples=500)
    rows = {r["label"]: r for r in record["sets"]["test"]["rows"]}
    assert list(rows) == ["plain decoding", "length control, eos -2", "length control, eos -1",
                          "clotho LM, prior lm, a=0.3 b=0.6", "clotho LM, prior lm, a=0.3 b=0.6 push=-1"]
    one, two, three = (1 / math.sqrt(2) + 1 / math.sqrt(4)) / 2, (1 / math.sqrt(4) + 2 / math.sqrt(8)) / 2, \
        (2 / math.sqrt(6) + 3 / math.sqrt(12)) / 2
    assert rows["plain decoding"]["fense"] == pytest.approx(one, abs=1e-6) and "change" not in rows["plain decoding"]
    fused = rows["clotho LM, prior lm, a=0.3 b=0.6"]
    assert fused["fense"] == pytest.approx(three, abs=1e-6) and fused["change"] == pytest.approx(three - one, abs=1e-6)
    assert fused["change_interval"] == pytest.approx([three - one] * 2, abs=1e-6)      # the same on every clip
    # At three words the length control is halfway between eos -1 (two words) and eos -2 (four, all broken).
    broken = 0.1 * (1 / math.sqrt(8) + 2 / math.sqrt(16)) / 2
    assert rows["length control, eos -2"]["fense"] == pytest.approx(broken, abs=1e-6)
    assert rows["length control, eos -2"]["error_rate"] == 1.0 and rows["length control, eos -2"]["sbert"] > 0.3
    assert fused["vs_length"] == pytest.approx(three - (two + broken) / 2, abs=1e-6)
    pushed = rows["clotho LM, prior lm, a=0.3 b=0.6 push=-1"]
    assert pushed["error_rate"] == 1.0 and pushed["words"] == 5.0 and "vs_length" not in pushed    # longer than the control
    text = fense.table(record)
    line, = [l for l in text.splitlines() if l.startswith("clotho LM, prior lm, a=0.3 b=0.6 ") and "push" not in l]
    assert line.split()[6:] == [f"{three:.3f}", f"{three:.3f}", "0.0%", "3.00", f"{three - one:+.3f}",
                                f"[{three - one:+.3f},", f"{three - one:+.3f}]", f"{three - (two + broken) / 2:+.3f}",
                                f"[{three - (two + broken) / 2:+.3f},", f"{three - (two + broken) / 2:+.3f}]"]
    assert "test: 6 clips" in text and "length penalty" not in text


def test_new_captions_under_an_old_name_are_scored_again(run):
    metrics_for(run)
    words = Words()
    fense.analyse(str(run), None, fense.Scorer(words, EndsBadly()), resamples=200)
    path = run / "style_prior" / "length" / "preds_test_eos-1.json"
    preds = captions(lambda w, v: f"a {w} {v}")
    path.write_text(json.dumps(preds))
    assert fense.stored(path.parent, "test", "eos-1", preds) is None
    calls = len(words.calls)
    record = fense.analyse(str(run), None, fense.Scorer(words, EndsBadly()), resamples=200)
    assert len(words.calls) == calls + 2                                # the references and that setting's captions; nothing else
    rows = {r["label"]: r for r in record["sets"]["test"]["rows"]}
    assert rows["length control, eos -1"]["fense"] == pytest.approx(rows["clotho LM, prior lm, a=0.3 b=0.6"]["fense"])
    assert fense.stored(path.parent, "test", "eos-1", preds) is not None


def test_settings_that_cannot_be_compared_stop_it(run):
    metrics_for(run)
    path = run / "style_prior" / "clotho" / "lm" / "preds_test_a0.3_b0.6.json"
    preds = json.loads(path.read_text())
    preds["c0"]["references"] = ["something else."]
    path.write_text(json.dumps(preds))
    with pytest.raises(SystemExit, match="does not hold the clips and references of plain decoding"):
        fense.analyse(str(run), None, fense.Scorer(Words(), EndsBadly()), resamples=200)
    assert not list(run.rglob("fense_test_a0.3*"))                     # stopped before that setting was scored


def test_without_plain_decoding_there_is_nothing_to_compare_with(run):
    metrics_for(run)
    for name in ("preds_test.json", "metrics_test.json"):
        (run / "style_prior" / "base" / name).unlink()
    with pytest.raises(SystemExit, match="no plain decoding for test"):
        fense.analyse(str(run), None, fense.Scorer(Words(), EndsBadly()), resamples=200)


def test_main_scores_with_the_models_folder_and_writes_the_table(run, models, monkeypatch, capsys):
    metrics_for(run)
    monkeypatch.setattr(fense, "ECHECKER_SHA256", fense.sha256(models / f"{fense.ECHECKER}.ckpt"))
    monkeypatch.setattr(fense, "self_check", lambda encoder, detector: print("self-check stood in for"))
    fense.main([str(run), "--models_dir", str(models), "--resamples", "200", "--device", "cpu"])
    out = capsys.readouterr().out
    assert "self-check stood in for" in out and "=== FENSE: plain decoding / test" in out
    assert (run / "style_prior" / "fense.txt").read_text() in out
    assert json.loads((run / "style_prior" / "fense.json").read_text())["sets"]["test"]["n_clips"] == 6
    (run / "style_prior" / "fense.txt").unlink()
    fense.main([str(run), "--stored_only", "--resamples", "200"])        # no models needed for the table
    assert "=== FENSE" not in capsys.readouterr().out and (run / "style_prior" / "fense.txt").is_file()


def test_main_refuses_what_it_cannot_do(run, monkeypatch):
    monkeypatch.delenv("FENSE_DIR", raising=False)
    with pytest.raises(SystemExit, match="--models_dir"):
        fense.main([str(run)])
    with pytest.raises(SystemExit, match="give a finished run folder"):
        fense.main(["--models_dir", "x"])
    with pytest.raises(SystemExit, match="--output_dir goes with a single run"):
        fense.main([str(run), str(run), "--output_dir", "x", "--stored_only"])
    with pytest.raises(SystemExit, match="--resamples"):
        fense.main([str(run), "--stored_only", "--resamples", "10"])
    with pytest.raises(SystemExit, match="holds no FENSE scores yet"):
        fense.main([str(run), "--stored_only"])


def test_download_asks_for_the_models_once_and_puts_them_in_one_folder(models, tmp_path, monkeypatch, capsys):
    """With stand-ins for the hub and the release download: what is asked for, and where it goes."""
    import shutil

    import huggingface_hub
    asked = []

    def snapshot(repo, local_dir, allow_patterns, ignore_patterns=None):
        asked.append((repo, Path(local_dir).name, allow_patterns))
        source = models / ("paraphrase-TinyBERT-L6-v2" if repo == fense.SBERT_REPO else TINY)
        shutil.copytree(source, local_dir, dirs_exist_ok=True)

    def release(url, path):
        asked.append((url, Path(path).name))
        shutil.copy(models / f"{fense.ECHECKER}.ckpt", path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    monkeypatch.setattr(fense.urllib.request, "urlretrieve", release)
    monkeypatch.setattr(fense, "ECHECKER_SHA256", fense.sha256(models / f"{fense.ECHECKER}.ckpt"))
    target = tmp_path / "style" / "fense"
    fense.main(["--download", "--models_dir", str(target)])
    assert asked == [(fense.SBERT_REPO, "paraphrase-TinyBERT-L6-v2", ["*.json", "vocab.txt", "model.safetensors"]),
                     (fense.ECHECKER_URL, f"{fense.ECHECKER}.ckpt.tmp"), (TINY, TINY, fense.TOKENIZER_FILES)]
    assert sorted(p.name for p in target.iterdir()) == [f"{fense.ECHECKER}.ckpt", "paraphrase-TinyBERT-L6-v2", TINY]
    assert f"everything FENSE needs is in {target}" in capsys.readouterr().out
    fense.main(["--download", "--models_dir", str(target)])              # a second time: nothing is asked for
    assert len(asked) == 3
    encoder, detector = fense.load_models(target, torch.device("cpu"), fetch=False)
    assert encoder.encode(["a dog barks"]).shape == (1, 32)
