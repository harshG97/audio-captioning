"""Copy rates of EnCLAP's captions: how often a caption is, word for word, one of the
training captions of the target dataset or of the source dataset.

    python -m style_prior.enclap_copies <results folder> --tuned <picks> --captions <lms/captions>

The results folder is one enclap-confirm wrote on a test set. For plain
decoding, the tuned length control and every pick, three shares of the clips:

  target copies   the caption is one of the target dataset's training captions
                  (the ones the target LM was trained on: <captions>/<target>.json)
  source copies   the caption is one of the source dataset's (the checkpoint's own)
  distinct        captions that no other clip got

A fusion that only recalled target-style captions would show it here: its
target copies would rise well above plain decoding's. The tuned fusion minus
plain decoding gets a 95% interval from a paired bootstrap over the clips.
Captions are compared as score_predictions.py compares them for its copy rate
(lower case, spaces collapsed, end punctuation dropped). Only rates are
written, never a caption.

Writes copies.txt and copies.json into the results folder.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np

from score_predictions import _norm_caption
from style_prior.by_style import interval, signed
from style_prior.enclap_subset import ROLE_LABELS, wanted
from style_prior.summarize import load, set_names
from style_prior.tune import PICK_LABELS

DATASETS = ("audiocaps", "clotho")


def caption_set(path: Path) -> set[str]:
    if not path.is_file():
        raise SystemExit(f"no {path}: give the style LMs' caption folder (<lms>/captions)")
    captions = load(path)
    if not isinstance(captions, list) or not captions:
        raise SystemExit(f"{path} is not a list of captions (style_prior.enclap_lm captions writes them)")
    return {_norm_caption(c) for c in captions}


def flags(preds: dict, captions: set[str]) -> np.ndarray:
    return np.array([_norm_caption(v["prediction"]) in captions for v in preds.values()], dtype=np.float64)


def distinct(preds: dict) -> np.ndarray:
    counts = Counter(_norm_caption(v["prediction"]) for v in preds.values())
    return np.array([counts[_norm_caption(v["prediction"])] == 1 for v in preds.values()], dtype=np.float64)


def analyse(folder: str, tuned_path: str, captions_dir: str, set_name: Optional[str] = None,
            resamples: int = 10000, seed: int = 0) -> dict:
    out = Path(folder.rstrip("/"))
    if not (out / "inputs.txt").is_file():
        raise SystemExit(f"{out} holds no style_prior results (no inputs.txt)")
    names = set_names(out)
    if set_name is None:
        if len(names) != 1:
            raise SystemExit(f"{out} holds {len(names)} sets ({', '.join(names)}): name one with --set")
        set_name = names[0]
    tuned = load(Path(tuned_path))
    target = tuned["target"]
    if target not in DATASETS:
        raise SystemExit(f"the picks' target LM is {target!r}, not one of {DATASETS}")
    source = next(d for d in DATASETS if d != target)
    sets = {name: caption_set(Path(captions_dir, f"{name}.json")) for name in (target, source)}
    rows, clips = wanted(out, tuned, set_name), None
    for row in rows:
        preds = load(row["path"])
        if clips is None:
            clips = list(preds)
        elif list(preds) != clips:
            raise SystemExit(f"{row['path']} does not hold the clips of plain decoding in the same order")
        row["target"], row["source"], row["distinct"] = flags(preds, sets[target]), flags(preds, sets[source]), distinct(preds)
    role = {name: row for row in rows for name in row["roles"]}
    n = len(clips)
    draws = np.random.default_rng(seed).integers(0, n, size=(resamples, n))

    def versus(key: str, other: str) -> dict:
        d = role["tuned"][key] - role[other][key]
        return {"difference": float(d.mean()), "interval": interval(d[draws].mean(axis=1))}

    return {"folder": str(out), "set": set_name, "tuned": str(tuned_path), "clips": n, "target": target,
            "source": source, "training_captions": {name: len(s) for name, s in sets.items()},
            "resamples": resamples, "seed": seed,
            "rows": [{"label": r["label"], "roles": r["roles"], "target_copies": float(r["target"].mean()),
                      "source_copies": float(r["source"].mean()), "distinct": float(r["distinct"].mean())}
                     for r in rows],
            "tuned_minus_plain": {key: versus(key, "plain") for key in ("target", "source")}}


def table(record: dict) -> str:
    t, s = record["target"], record["source"]
    lines = [record["folder"],
             f"share of the {record['clips']} clips whose caption is one of the {t} training captions "
             f"({record['training_captions'][t]} distinct), of the {s} ones ({record['training_captions'][s]} "
             "distinct), or no other clip's caption", ""]
    width = max(len(r["label"]) for r in record["rows"])
    lines.append(f"{'setting':{width}s}  {t + ' copies':>17s} {s + ' copies':>17s} {'distinct':>9s}")
    for r in record["rows"]:
        marks = ", ".join(ROLE_LABELS.get(x) or PICK_LABELS[x] for x in r["roles"] if x != "plain")
        lines.append(f"{r['label']:{width}s}  {r['target_copies']:17.1%} {r['source_copies']:17.1%} "
                     f"{r['distinct']:9.1%}" + (f"  <- {marks}" if marks else ""))
    lines.append("")
    for key, name in (("target", t), ("source", s)):
        v = record["tuned_minus_plain"][key]
        lo, hi = v["interval"]
        lines.append(f"tuned fusion minus plain decoding, {name} copies: {100 * v['difference']:+.1f} points  "
                     f"[{100 * lo:+.1f}, {100 * hi:+.1f}]")
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="How often EnCLAP's captions are training captions, word for word.")
    p.add_argument("folder", help="Results folder of enclap-confirm on a test set")
    p.add_argument("--tuned", required=True, help="The picks written by style_prior.tune")
    p.add_argument("--captions", required=True, help="The style LMs' caption folder (<lms>/captions)")
    p.add_argument("--set", default=None, help="The evaluation set, if the folder holds several")
    p.add_argument("--resamples", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_write", action="store_true", help="Print only")
    args = p.parse_args(argv)
    record = analyse(args.folder, args.tuned, args.captions, args.set, args.resamples, args.seed)
    text = table(record)
    print(text, end="")
    if not args.no_write:
        out = Path(args.folder.rstrip("/"))
        (out / "copies.txt").write_text(text)
        (out / "copies.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
