"""The standard audio-captioning metrics, from the reference package, for captions style_prior.decode wrote.

Runs in its own environment with aac-metrics installed (README.md, "Reference metrics"):

    python -m style_prior.aac_scores <results folder> [<results folder> ...]
    python -m style_prior.aac_scores <results folder> --limit 20     a try on 20 clips; writes nothing

aac-metrics is the package the DCASE challenge scores with. It is not installed
in the environment the captioner runs in, because it would change numpy there.
This file therefore imports nothing from the project, only the standard library,
numpy and aac_metrics.

For every preds_<set>[_<setting>].json under a results folder it runs
aac_metrics.evaluate on the captions and their references, with the package's
own PTB tokenization, for:

    meteor      METEOR
    spider_fl   CIDEr-D, SPICE, SPIDEr (the mean of the two), the fluency error
                (fer) and SPIDEr-FL (SPIDEr, cut to a tenth where there is one)
    fense       the SBERT similarity and FENSE

and writes aac_<set>[_<setting>].json next to the captions file: the package's
corpus value of each, and the value of each for every clip. A file is scored
again only if its captions changed. style_prior.aac_check reads these files in
the captioner's environment, sets them against the project's own CIDEr and
FENSE, and makes the tables.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Optional

METRICS = ("meteor", "spider_fl", "fense")


def captions_key(preds: dict) -> str:
    """What a stored score belongs to: the clips, their captions and references.
    The same as style_prior.fense.captions_key (a test checks it)."""
    text = json.dumps([[clip, v["prediction"], list(v["references"])] for clip, v in preds.items()], ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def aac_path(preds_path: Path) -> Path:
    return preds_path.with_name("aac_" + preds_path.name[len("preds_"):])


def caption_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("preds_*.json") if p.is_file())


def up_to_date(path: Path, preds: dict, metrics: tuple) -> bool:
    if not path.is_file():
        return False
    try:
        record = json.loads(path.read_text())
    except ValueError:
        return False
    return record.get("captions") == captions_key(preds) and tuple(record.get("metrics", ())) == tuple(metrics)


def as_float(value) -> float:
    return float(value.item() if hasattr(value, "item") else value)


def as_list(value) -> list:
    return [float(x) for x in (value.tolist() if hasattr(value, "tolist") else value)]


def score(preds: dict, metrics: tuple, evaluate, **options) -> tuple[dict, dict]:
    """Corpus values and per-clip values, as aac_metrics.evaluate gives them."""
    clips = list(preds)
    candidates = [str(preds[c]["prediction"]) for c in clips]
    references = [[str(r) for r in preds[c]["references"]] for c in clips]
    corpus, sents = evaluate(candidates, references, preprocess=True, metrics=list(metrics), **options)
    corpus = {k: as_float(v) for k, v in corpus.items()}
    per_clip = {}
    for name, values in sents.items():
        values = as_list(values)
        if len(values) != len(clips):
            raise SystemExit(f"aac-metrics gave {len(values)} values of {name} for {len(clips)} clips")
        per_clip[name] = values
    return corpus, {clip: {name: values[i] for name, values in per_clip.items()} for i, clip in enumerate(clips)}


def tolerate_java_build_names() -> bool:
    """aac-metrics reads the Java version with packaging.Version, which refuses
    the name conda-forge's Java gives itself ("11.0.33.1-internal"). Keep the
    numbers, so the check still holds Java to versions 8 to 13. Returns whether
    the check was found and wrapped."""
    try:
        from aac_metrics.utils import checks
    except ImportError:
        return False
    original = getattr(checks, "_get_java_version", None)
    if original is None:
        return False
    if getattr(original, "numbers_only", False):
        return True

    def numbers_only(java_path):
        version = original(java_path)
        found = re.match(r"\d+(?:\.\d+)*", str(version))
        return found.group(0) if found else version
    numbers_only.numbers_only = True
    checks._get_java_version = numbers_only
    return True


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Score style_prior results with aac-metrics.")
    p.add_argument("folders", nargs="+", help="Results folders of style_prior.decode")
    p.add_argument("--metrics", nargs="+", default=list(METRICS), help="aac-metrics metric names")
    p.add_argument("--device", default="cpu", help="For the FENSE models (default cpu)")
    p.add_argument("--cache_path", default=None, help="aac-metrics' folder of downloaded tools (its default if not given)")
    p.add_argument("--java_path", default=None, help="The Java to use (aac-metrics wants 8 to 13)")
    p.add_argument("--limit", type=int, default=None,
                   help="Score only the first N clips of the first captions file and write nothing: a try")
    p.add_argument("--force", action="store_true", help="Score again even what is up to date")
    args = p.parse_args(argv)
    try:
        import aac_metrics
        from aac_metrics import evaluate
    except ImportError:
        raise SystemExit("aac_metrics is not installed here: run this in the environment made for it "
                         "(style_prior/README.md, \"Reference metrics\")")
    version = getattr(aac_metrics, "__version__", "unknown")
    tolerate_java_build_names()
    metrics = tuple(args.metrics)
    options = {"device": args.device}
    if args.cache_path:
        options["cache_path"] = args.cache_path
    if args.java_path:
        options["java_path"] = args.java_path
    print(f"aac-metrics {version}; metrics: {', '.join(metrics)}", flush=True)

    files = []
    for folder in args.folders:
        folder = Path(folder.rstrip("/"))
        if not folder.is_dir():
            raise SystemExit(f"no folder {folder}")
        found = caption_files(folder)
        if not found:
            raise SystemExit(f"{folder} holds no captions files (preds_*.json)")
        files += found

    if args.limit is not None:
        if args.limit < 2:
            raise SystemExit("--limit takes 2 or more clips")
        preds = json.loads(files[0].read_text())
        preds = dict(list(preds.items())[:args.limit])
        start = time.perf_counter()
        corpus, _ = score(preds, metrics, evaluate, **options)
        print(f"try on {len(preds)} clips of {files[0]} ({time.perf_counter() - start:.0f} s); nothing written")
        print("  " + "  ".join(f"{k} {v:.4f}" for k, v in sorted(corpus.items())))
        return

    for path in files:
        preds = json.loads(path.read_text())
        out = aac_path(path)
        if not args.force and up_to_date(out, preds, metrics):
            print(f"skip {path} (scored)", flush=True)
            continue
        start = time.perf_counter()
        corpus, clips = score(preds, metrics, evaluate, **options)
        record = {"aac_metrics": version, "metrics": list(metrics), "text": "PTB-tokenized by aac-metrics",
                  "captions": captions_key(preds), "n_clips": len(preds), "corpus": corpus, "clips": clips}
        tmp = out.with_name(out.name + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(record))
        os.replace(tmp, out)
        shown = "  ".join(f"{k} {corpus[k]:.4f}" for k in ("cider_d", "spice", "spider", "spider_fl", "meteor", "fense")
                          if k in corpus)
        print(f"{path} ({len(preds)} clips, {time.perf_counter() - start:.0f} s): {shown}", flush=True)


if __name__ == "__main__":
    main()
