"""FENSE for the captions style_prior.decode wrote, next to CIDEr.

    python -m style_prior.fense --download --models_dir <folder>     once, where there is internet
    python -m style_prior.fense <run> [--output_dir <results>] --models_dir <folder>

CIDEr counts shared word sequences. A language model that brings the wording
of the target dataset into the captions raises it whether or not the captions
say more of what is in the audio. FENSE (Zhou et al., 2022, "Can audio
captions be evaluated with image caption metrics?") does not count words:

    SBERT similarity   cosine similarity between the sentence embedding of the
                       caption and of each reference, averaged over the references
    fluency error      a classifier's probability that the caption is broken
                       (cut off, repeated, a missing verb); above 0.9 counts
    FENSE              the similarity, times 0.1 where there is a fluency error

This is a port of the reference code (github.com/blmoistawinde/fense, and
aac-metrics, which the DCASE challenge uses), with the same two models, the
same thresholds and the same text preparation: captions and references go
through the PTB tokenizer first, as in aac-metrics' evaluate(). It uses
transformers and torch only. Installing aac-metrics itself would change numpy
and add a second CLAP to the environment the captioner was trained in.

What stands in for running the reference package:
  * the sentence model's own files say how its embeddings are pooled
    (modules.json, 1_Pooling/config.json); anything but the plain mean over
    tokens that this code implements is refused;
  * the error detector's checkpoint is the reference file (SHA-256 checked)
    and every weight in it has to find its place in the model;
  * before anything is scored, a self-check: a sentence is identical to
    itself (similarity 1), a caption cut off in mid-sentence is flagged, and
    the same caption complete is not flagged more.
The numbers were not compared with the reference package's on the same
captions; do that before quoting FENSE against other papers.

Writes next to each setting's captions:
    fense_<set>[_<setting>].json     FENSE, SBERT similarity, error rate, and both parts for every clip
and into the results folder:
    fense.txt, fense.json            the table: FENSE with its change against plain decoding and
                                     against the length control at the same caption length, with
                                     95% intervals (paired bootstrap over clips, as in by_style.py)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.request
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch

from score_predictions import _build_io
from style_prior import by_style
from style_prior.by_style import group_rows, signed
from style_prior.summarize import load, set_names, settings

SBERT_REPO = "sentence-transformers/paraphrase-TinyBERT-L6-v2"
ECHECKER = "echecker_clotho_audiocaps_base"
ECHECKER_URL = f"https://github.com/blmoistawinde/fense/releases/download/V0.1/{ECHECKER}.ckpt"
ECHECKER_SHA256 = "1a719f090af70614bbdb9f9437530b7e133c48cfa4a58d964de0d47fc974a2fa"
ERROR_THRESHOLD = 0.9       # a fluency error: the detector's probability is above this
PENALTY = 0.9               # the share of the similarity a fluency error takes away
ECHECKER_MAX_LEN = 64
KINDS = ("base", "length", "mask", "fusion")       # what decode writes; not the decode job's own results
# The reference repository's own example: the first is cut off in mid-sentence.
CUT_OFF = "an engine in idling and a man is speaking and then"
COMPLETE = "an engine in idling and a man is speaking"
TOKENIZER_FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt", "special_tokens_map.json"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# ---------- the two models ----------

class SentenceEncoder:
    """Sentence embeddings of a sentence-transformers model, computed with
    transformers alone: tokens through the model, the mean over the real
    tokens, length 1. The model's own files decide whether that is right."""

    def __init__(self, folder: Path, device: torch.device):
        from transformers import AutoModel, AutoTokenizer

        folder = Path(folder)
        if not has_sentence_model(folder):
            raise SystemExit(f"{folder} is not a complete sentence-transformers model folder "
                             "(python -m style_prior.fense --download)")
        modules = sorted(load(folder / "modules.json"), key=lambda m: m["idx"])
        kinds = [m["type"].rsplit(".", 1)[-1] for m in modules]
        if kinds != ["Transformer", "Pooling"] or modules[0]["path"] not in ("", "."):
            raise SystemExit(f"{folder} is built from {kinds}; this code implements Transformer + Pooling only")
        pooling = load(folder / modules[1]["path"] / "config.json")
        modes = sorted(k for k, v in pooling.items() if k.startswith("pooling_mode") and v is True)
        if modes != ["pooling_mode_mean_tokens"] or pooling.get("include_prompt", True) is not True:
            raise SystemExit(f"{folder} pools with {modes or pooling}; this code implements the mean over tokens only")
        own = load(folder / "sentence_bert_config.json") if (folder / "sentence_bert_config.json").is_file() else {}
        self.max_length = int(own.get("max_seq_length") or 512)
        self.lower = bool(own.get("do_lower_case", False))
        self.tokenizer = AutoTokenizer.from_pretrained(str(folder))
        self.model = AutoModel.from_pretrained(str(folder)).to(device).eval()
        self.device = device

    @torch.no_grad()
    def encode(self, sentences: Sequence[str], batch_size: int = 64) -> torch.Tensor:
        """(sentences, width), each row of length 1, on the CPU."""
        texts = [str(s).strip() for s in sentences]
        if self.lower:
            texts = [t.lower() for t in texts]
        out = []
        for i in range(0, len(texts), batch_size):
            batch = self.tokenizer(texts[i:i + batch_size], padding=True, truncation="longest_first",
                                   max_length=self.max_length, return_tensors="pt").to(self.device)
            tokens = self.model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(tokens.dtype)
            mean = (tokens * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            out.append(torch.nn.functional.normalize(mean, p=2, dim=1).float().cpu())
        return torch.cat(out) if out else torch.zeros((0, self.model.config.hidden_size))


class _Classifier(torch.nn.Module):
    """The reference's BERTFlatClassifier, attribute for attribute, so that
    its checkpoint loads: a BERT, and a linear layer on the first token."""

    def __init__(self, config, num_classes: int):
        from transformers import AutoModel

        super().__init__()
        self.encoder = AutoModel.from_config(config)
        self.dropout = torch.nn.Dropout(config.hidden_dropout_prob)
        self.clf = torch.nn.Linear(config.hidden_size, num_classes)

    def forward(self, input_ids, attention_mask, token_type_ids):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                              token_type_ids=token_type_ids).last_hidden_state
        return self.clf(self.dropout(hidden[:, 0, :]))


class ErrorDetector:
    """The fluency-error detector of FENSE: the probability that a caption is broken."""

    def __init__(self, checkpoint: Path, models_dir: Path, device: torch.device, expected_sha256: Optional[str] = None):
        from transformers import AutoConfig, AutoTokenizer

        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise SystemExit(f"missing {checkpoint}")
        if expected_sha256 and sha256(checkpoint) != expected_sha256:
            raise SystemExit(f"{checkpoint} is not the reference checkpoint (SHA-256 differs): download it again")
        states = torch.load(checkpoint, map_location="cpu", weights_only=True)
        folder = Path(models_dir) / str(states["model_type"])
        if not has_tokenizer(folder):
            raise SystemExit(f"missing {folder}: the detector is a {states['model_type']}; its config and "
                             "tokenizer are needed (python -m style_prior.fense --download)")
        self.model = _Classifier(AutoConfig.from_pretrained(str(folder)), int(states["num_classes"]))
        weights = dict(states["state_dict"])
        weights.pop("encoder.embeddings.position_ids", None)    # a buffer older transformers versions saved
        self.model.load_state_dict(weights, strict=True)        # every weight has to find its place
        self.model.to(device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(str(folder))
        self.device = device

    @torch.no_grad()
    def probabilities(self, sentences: Sequence[str], batch_size: int = 64) -> np.ndarray:
        """The probability of a fluency error, one per sentence."""
        texts = [re.sub(r"[^\w\s]", "", str(s)).lower() for s in sentences]     # the reference's preparation
        out = []
        for i in range(0, len(texts), batch_size):
            batch = self.tokenizer(texts[i:i + batch_size], truncation=True, padding="max_length",
                                   max_length=ECHECKER_MAX_LEN, return_tensors="pt").to(self.device)
            logits = self.model(batch["input_ids"], batch["attention_mask"], batch["token_type_ids"])
            out.append(torch.sigmoid(logits.float())[:, -1].cpu().numpy())      # the last class is "any error"
        return np.concatenate(out).astype(np.float64) if out else np.zeros(0)


def fense_of(sbert: np.ndarray, error_prob: np.ndarray) -> np.ndarray:
    """FENSE per clip from its two parts."""
    return sbert * (1.0 - PENALTY * (error_prob > ERROR_THRESHOLD))


def models_in(models_dir: Path) -> tuple[Path, Path]:
    models_dir = Path(models_dir)
    return models_dir / SBERT_REPO.split("/")[-1], models_dir / f"{ECHECKER}.ckpt"


def has_tokenizer(folder: Path) -> bool:
    return (folder / "config.json").is_file() and any((folder / f).is_file() for f in ("vocab.txt", "tokenizer.json"))


def has_sentence_model(folder: Path) -> bool:
    return (has_tokenizer(folder) and (folder / "modules.json").is_file()
            and any((folder / f).is_file() for f in ("model.safetensors", "pytorch_model.bin")))


def download(models_dir: Path) -> None:
    """Everything FENSE needs, into one folder: nothing is read from the
    Hugging Face cache afterwards, so a job without internet can score."""
    from huggingface_hub import snapshot_download

    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    sbert_dir, checkpoint = models_in(models_dir)
    fetched = False
    if not has_sentence_model(sbert_dir):
        fetched = True
        print(f"downloading {SBERT_REPO} to {sbert_dir}", flush=True)
        for weights in ("model.safetensors", "pytorch_model.bin"):      # the first is there; the second is the older form
            snapshot_download(SBERT_REPO, local_dir=str(sbert_dir), allow_patterns=["*.json", "vocab.txt", weights],
                              ignore_patterns=["onnx/*", "openvino/*"])
            if has_sentence_model(sbert_dir):
                break
        else:
            raise SystemExit(f"{SBERT_REPO} was downloaded to {sbert_dir}, but it is not a complete "
                             "sentence-transformers model folder")
    if not checkpoint.is_file():
        fetched = True
        print(f"downloading {ECHECKER_URL} (438 MB) to {checkpoint}", flush=True)
        tmp = checkpoint.with_name(checkpoint.name + ".tmp")
        urllib.request.urlretrieve(ECHECKER_URL, tmp)
        if sha256(tmp) != ECHECKER_SHA256:
            tmp.unlink()
            raise SystemExit(f"the download of {ECHECKER_URL} does not have the reference SHA-256; try again")
        os.replace(tmp, checkpoint)
    model_type = str(torch.load(checkpoint, map_location="cpu", weights_only=True)["model_type"])
    if not has_tokenizer(models_dir / model_type):
        print(f"downloading the config and tokenizer of {model_type} to {models_dir / model_type}", flush=True)
        snapshot_download(model_type, local_dir=str(models_dir / model_type), allow_patterns=TOKENIZER_FILES)
        fetched = True
    if fetched:
        print(f"FENSE models are in {models_dir}")


def load_models(models_dir: Path, device: torch.device, fetch: bool = True) -> tuple[SentenceEncoder, ErrorDetector]:
    sbert_dir, checkpoint = models_in(models_dir)
    if fetch:
        try:
            download(models_dir)        # fetches only what is not there; no network use when all of it is
        except SystemExit:
            raise
        except Exception as error:      # no internet where the job runs
            raise SystemExit(f"the FENSE models are not all in {models_dir} and could not be downloaded here "
                             f"({type(error).__name__}: {error}). Where there is internet, run:\n"
                             f"  python -m style_prior.fense --download --models_dir {models_dir}")
    return SentenceEncoder(sbert_dir, device), ErrorDetector(checkpoint, models_dir, device, ECHECKER_SHA256)


def self_check(encoder: SentenceEncoder, detector: ErrorDetector) -> None:
    """Stops unless the two models behave as the metric needs them to."""
    e = encoder.encode([COMPLETE, COMPLETE, "rain falls on a roof"])
    same, other = float(e[0] @ e[1]), float(e[0] @ e[2])
    if abs(same - 1.0) > 1e-4 or not other < 0.99:
        raise SystemExit(f"FENSE self-check failed: a sentence has similarity {same:.4f} with itself and "
                         f"{other:.4f} with an unrelated one")
    cut, whole = detector.probabilities([CUT_OFF, COMPLETE])
    print(f"FENSE self-check: similarity with itself {same:.4f}, with an unrelated sentence {other:.4f}; "
          f"fluency error {cut:.3f} for a caption cut off in mid-sentence, {whole:.3f} for the same caption complete")
    if not (cut > ERROR_THRESHOLD and cut > whole):
        raise SystemExit("FENSE self-check failed: the error detector does not flag a caption that is cut off in "
                         "mid-sentence, so its weights or its tokenizer are not the reference's")
    if whole > ERROR_THRESHOLD:
        print("note: the detector also flags the complete caption; the reference example reads as if it should not")


# ---------- scoring ----------

def fense_path(folder: Path, name: str, stem: str) -> Path:
    return folder / f"fense_{name}{f'_{stem}' if stem else ''}.json"


def captions_key(preds: dict) -> str:
    """What a stored score belongs to: the clips, their captions and references."""
    text = json.dumps([[clip, v["prediction"], list(v["references"])] for clip, v in preds.items()], ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stored(folder: Path, name: str, stem: str, preds: dict) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """The two per-clip parts of FENSE (similarity, error probability) in the
    order of preds, if they were scored for exactly these captions."""
    path = fense_path(folder, name, stem)
    if not path.is_file():
        return None
    record = load(path)
    if record.get("captions") != captions_key(preds) or record.get("threshold") != ERROR_THRESHOLD \
            or record.get("penalty") != PENALTY:
        return None
    clips = record["clips"]
    return (np.array([clips[c]["sbert"] for c in preds], dtype=np.float64),
            np.array([clips[c]["error_prob"] for c in preds], dtype=np.float64))


class Scorer:
    """Scores captions, embedding each set's references once."""

    def __init__(self, encoder: SentenceEncoder, detector: ErrorDetector, batch_size: int = 64):
        self.encoder, self.detector, self.batch_size = encoder, detector, batch_size
        self._references: dict[str, torch.Tensor] = {}

    def parts(self, preds: dict) -> tuple[np.ndarray, np.ndarray]:
        """Similarity and error probability for every clip, in the order of preds."""
        gts, res = by_style.tokenize(*_build_io(preds))     # the PTB tokenizer first, as aac-metrics does
        candidates = [res[clip][0] for clip in gts]
        counts = [len(gts[clip]) for clip in gts]
        flat = [r for clip in gts for r in gts[clip]]
        key = hashlib.sha256("\n".join(flat).encode("utf-8")).hexdigest() + str(counts)
        if key not in self._references:
            self._references = {key: self.encoder.encode(flat, self.batch_size)}     # one set at a time is kept
        references = self._references[key]
        embedded = self.encoder.encode(candidates, self.batch_size)
        errors = self.detector.probabilities(candidates, self.batch_size)
        sims, probs, start = {}, {}, 0
        for i, (clip, n) in enumerate(zip(gts, counts)):
            sims[clip] = float((embedded[i] @ references[start:start + n].T).mean()) if n else 0.0
            probs[clip] = float(errors[i])
            start += n
        return (np.array([sims[clip] for clip in preds], dtype=np.float64),
                np.array([probs[clip] for clip in preds], dtype=np.float64))


def write_score(folder: Path, name: str, stem: str, preds: dict, sbert: np.ndarray, error_prob: np.ndarray) -> None:
    record = {"FENSE": float(fense_of(sbert, error_prob).mean()), "SBERT_sim": float(sbert.mean()),
              "error_rate": float((error_prob > ERROR_THRESHOLD).mean()), "n_clips": len(preds),
              "threshold": ERROR_THRESHOLD, "penalty": PENALTY, "sbert_model": SBERT_REPO, "error_detector": ECHECKER,
              "text": "PTB-tokenized captions and references", "captions": captions_key(preds),
              "clips": {clip: {"sbert": float(s), "error_prob": float(p)}
                        for clip, s, p in zip(preds, sbert, error_prob)}}
    path = fense_path(folder, name, stem)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(record))
    os.replace(tmp, path)


def analyse(run_dir: str, output_dir: Optional[str], scorer: Optional[Scorer], resamples: int = 10000,
            seed: int = 0) -> dict:
    """Scores what is not scored yet (with `scorer`; None: only what is stored)
    and returns the table's numbers."""
    run = Path(run_dir.rstrip("/"))
    out = Path(output_dir) if output_dir else run / "style_prior"
    if not (out / "inputs.txt").is_file():
        raise SystemExit(f"{out} holds no style_prior results (no inputs.txt)")
    found = [s for s in settings(run, out) if s[0] in KINDS]
    record = {"run": run.name, "resamples": resamples, "seed": seed, "sets": {}}
    for set_index, name in enumerate(set_names(out)):
        scored, references = [], None
        for kind, label, folder, stem in found:
            suffix = f"_{stem}" if stem else ""
            preds_path = folder / f"preds_{name}{suffix}.json"
            if not preds_path.is_file():
                continue
            preds = load(preds_path)
            refs = {clip: list(v["references"]) for clip, v in preds.items()}
            if references is None:
                if kind != "base":
                    raise SystemExit(f"{out} has no plain decoding for {name} ({out}/base/preds_{name}.json)")
                references = refs
            elif refs != references:
                raise SystemExit(f"{preds_path} does not hold the clips and references of plain decoding, "
                                 "so its captions cannot be compared clip by clip")
            parts = stored(folder, name, stem, preds)
            if parts is None:
                if scorer is None:
                    continue
                print(f"=== FENSE: {label} / {name}", flush=True)
                parts = scorer.parts(preds)
                write_score(folder, name, stem, preds, *parts)
            sbert, error_prob = parts
            words = np.array([len(str(v["prediction"]).split()) for v in preds.values()], dtype=np.float64)
            scored.append({"kind": kind, "label": label, "cider": fense_of(sbert, error_prob), "words": words,
                           "sbert": float(sbert.mean()), "error_rate": float((error_prob > ERROR_THRESHOLD).mean())})
        if references is None or not scored or scored[0]["kind"] != "base":
            continue
        # by_style's rows, with FENSE per clip where it has CIDEr per clip.
        rows = group_rows(scored, np.arange(len(references)), resamples, np.random.default_rng([seed, set_index]))
        for row, s in zip(rows, scored):
            row["fense"] = row.pop("cider")
            row["sbert"], row["error_rate"] = s["sbert"], s["error_rate"]
        record["sets"][name] = {"n_clips": len(references), "rows": rows}
    if not record["sets"]:
        raise SystemExit(f"{out} holds no FENSE scores" + ("" if scorer else " yet (run without --stored_only)"))
    return record


def table(record: dict) -> str:
    lines = [record["run"],
             f"FENSE: SBERT similarity to the references, times {1 - PENALTY:.1f} where the caption has a fluency "
             f"error (detector above {ERROR_THRESHOLD}); errors: share of captions with one",
             "change: FENSE minus plain decoding; vs length: FENSE minus the length control at the same mean length",
             f"95% intervals: paired bootstrap over clips, {record['resamples']} resamples"]
    unbounded = False
    for name, result in record["sets"].items():
        rows = result["rows"]
        width = max(len(r["label"]) for r in rows)
        lines += ["", f"{name}: {result['n_clips']} clips",
                  f"{'setting':{width}s}  {'FENSE':>6s} {'SBERT':>6s} {'errors':>6s} {'words':>6s}  {'change':>7s} "
                  f"{'95% interval':>17s}  {'vs length':>9s} {'95% interval':>17s}"]
        for r in rows:
            line = f"{r['label']:{width}s}  {r['fense']:6.3f} {r['sbert']:6.3f} {r['error_rate']:6.1%} {r['words']:6.2f}"
            if "change" in r:
                low, high = r["change_interval"]
                line += f"  {signed(r['change']):>7s} {f'[{signed(low)}, {signed(high)}]':>17s}"
            if "vs_length" in r:
                line += f"  {signed(r['vs_length']):>9s}"
                if "vs_length_interval" in r:
                    low, high = r["vs_length_interval"]
                    line += f" {f'[{signed(low)}, {signed(high)}]':>17s}"
                else:
                    line += f" {'*':>17s}"
                    unbounded = True
            lines.append(line)
    if unbounded:
        lines += ["", "* no interval: in too many resamples the captions are shorter or longer than anything the "
                      "length control produced"]
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="FENSE of style_prior.decode results.")
    p.add_argument("runs", nargs="*", help="Finished run folders")
    p.add_argument("--output_dir", default=None,
                   help="Results folder, if decode was given one (only with a single run)")
    p.add_argument("--models_dir", default=os.environ.get("FENSE_DIR"),
                   help="Where the two FENSE models are kept (default: $FENSE_DIR)")
    p.add_argument("--download", action="store_true", help="Download the models into --models_dir and stop")
    p.add_argument("--stored_only", action="store_true", help="Make the table from what is scored; score nothing")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--resamples", type=int, default=10000, help="Bootstrap resamples")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--no_write", action="store_true", help="Print only; do not write fense.txt and .json")
    args = p.parse_args(argv)
    if not args.stored_only and not args.models_dir:
        raise SystemExit("say where the FENSE models are: --models_dir (or FENSE_DIR)")
    if args.download:
        download(Path(args.models_dir))
        print(f"everything FENSE needs is in {args.models_dir}")
        return
    if not args.runs:
        raise SystemExit("give a finished run folder (or --download)")
    if args.output_dir and len(args.runs) > 1:
        raise SystemExit("--output_dir goes with a single run")
    if args.resamples < 100:
        raise SystemExit(f"--resamples must be 100 or more for a 95% interval (got {args.resamples})")
    scorer = None
    if not args.stored_only:
        from model.device import best_device

        device = torch.device(args.device) if args.device else best_device()
        encoder, detector = load_models(Path(args.models_dir), device)
        self_check(encoder, detector)
        scorer = Scorer(encoder, detector, args.batch_size)
    for i, run in enumerate(args.runs):
        record = analyse(run, args.output_dir, scorer, args.resamples, args.seed)
        text = table(record)
        print(("\n" if i else "") + text, end="", flush=True)
        if not args.no_write:
            out = Path(args.output_dir) if args.output_dir else Path(run.rstrip("/"), "style_prior")
            (out / "fense.txt").write_text(text)
            (out / "fense.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
