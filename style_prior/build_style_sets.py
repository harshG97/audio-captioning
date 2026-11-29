"""Split a training caption file into style sets for the style language models.

    python -m style_prior.build_style_sets --train_csv data/paper_split/train.csv \
        --holdout_csv data/paper_split/val.csv data/paper_split/test.csv \
        --out_dir ~/scratch/recap/style_prior/sets

Sets (each a JSON list of captions, exactly as they appear in the CSV):
    all     every caption
    short   SHORT_MAX_WORDS words or fewer and no sequence word
    long    LONG_MIN_WORDS words or more, or contains "followed by"
plus, for --sizes N, a fixed random sample of N captions of each set
(short_1000.json, ...). sets.json records the rules and what came out.

The two style sets are meant to be more extreme than the AudioCaps validation
references (short) and test references (long, many "followed by").
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd

from data.access_id import DATASETS, build_access_id_column
from data.caption_filter import is_placeholder_caption

SHORT_MAX_WORDS = 7
LONG_MIN_WORDS = 11
SEQUENCE_RE = re.compile(r"\b(followed by|then|before|after)\b")


def n_words(caption: str) -> int:
    return len(caption.split())


def has_sequence_word(caption: str) -> bool:
    return SEQUENCE_RE.search(caption.lower()) is not None


def has_followed_by(caption: str) -> bool:
    return "followed by" in caption.lower()


def is_short(caption: str) -> bool:
    return n_words(caption) <= SHORT_MAX_WORDS and not has_sequence_word(caption)


def is_long(caption: str) -> bool:
    return n_words(caption) >= LONG_MIN_WORDS or has_followed_by(caption)


RULES = {
    "all": "every caption",
    "short": f"{SHORT_MAX_WORDS} words or fewer and none of: followed by, then, before, after",
    "long": f'{LONG_MIN_WORDS} words or more, or contains "followed by"',
}


def split_styles(captions: Sequence[str]) -> dict[str, list[str]]:
    return {
        "all": list(captions),
        "short": [c for c in captions if is_short(c)],
        "long": [c for c in captions if is_long(c)],
    }


def subsample(captions: Sequence[str], size: int, seed: int) -> list[str]:
    """A fixed random sample, in the original order."""
    if size >= len(captions):
        raise ValueError(f"asked for {size} captions of a set of {len(captions)}")
    keep = sorted(random.Random(seed).sample(range(len(captions)), size))
    return [captions[i] for i in keep]


def describe(captions: Sequence[str]) -> dict:
    n = len(captions)
    return {
        "n_captions": n,
        "mean_words": round(sum(map(n_words, captions)) / n, 3),
        "followed_by_rate": round(sum(map(has_followed_by, captions)) / n, 4),
        "short_rate": round(sum(n_words(c) <= SHORT_MAX_WORDS for c in captions) / n, 4),
        "long_rate": round(sum(n_words(c) >= LONG_MIN_WORDS for c in captions) / n, 4),
    }


def read_training_captions(train_csv: str, holdout_csvs: Iterable[str], dataset: str) -> list[str]:
    """Captions of train_csv, after checking no clip of it is in a holdout CSV."""
    df = build_access_id_column(pd.read_csv(train_csv), dataset)
    if "caption" not in df.columns:
        raise SystemExit(f"{train_csv} has no 'caption' column")
    train_ids = set(df["access_id"].astype(str))
    for path in holdout_csvs:
        held = build_access_id_column(pd.read_csv(path), dataset)
        shared = train_ids & set(held["access_id"].astype(str))
        if shared:
            raise SystemExit(f"{len(shared)} clips of {train_csv} are also in {path}, e.g. "
                             f"{sorted(shared)[:3]}: the style sets would hold evaluation clips")
    captions = [str(c).strip() for c in df["caption"].dropna()]
    kept = [c for c in captions if c and not is_placeholder_caption(c)]
    if len(kept) < len(captions):
        print(f"dropped {len(captions) - len(kept)} empty or placeholder captions")
    bad = [c for c in kept if "\n" in c or "\r" in c]
    if bad:
        raise SystemExit(f"{len(bad)} captions of {train_csv} contain a line break, e.g. {bad[0]!r}")
    return kept


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Build short / long / all caption sets from a training CSV.")
    p.add_argument("--train_csv", required=True)
    p.add_argument("--holdout_csv", nargs="*", default=[],
                   help="Evaluation CSVs; stops if a training clip is also in one of them.")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--dataset", default="audiocaps", choices=DATASETS)
    p.add_argument("--sizes", type=int, nargs="*", default=[1000, 5000],
                   help="Also write fixed random samples of these sizes (skipped where a set is smaller).")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    captions = read_training_captions(args.train_csv, args.holdout_csv, args.dataset)
    styles = split_styles(captions)
    for name, members in styles.items():
        if not members:
            raise SystemExit(f"no caption of {args.train_csv} falls in the '{name}' set")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    record = {"train_csv": args.train_csv, "holdout_csv": list(args.holdout_csv), "seed": args.seed,
              "rules": RULES, "sets": {}}
    for name, members in styles.items():
        variants = {name: members}
        for size in args.sizes:
            if size < len(members):
                variants[f"{name}_{size}"] = subsample(members, size, args.seed)
            else:
                print(f"note: '{name}' has {len(members)} captions; no sample of {size}")
        for variant, items in variants.items():
            (out / f"{variant}.json").write_text(json.dumps(items, ensure_ascii=False, indent=0) + "\n")
            record["sets"][variant] = describe(items)
    (out / "sets.json").write_text(json.dumps(record, indent=2) + "\n")

    print(f"{'set':14s}{'captions':>10s}{'mean words':>12s}{'followed by':>13s}")
    for variant, d in record["sets"].items():
        print(f"{variant:14s}{d['n_captions']:10d}{d['mean_words']:12.2f}{d['followed_by_rate']:13.1%}")
    print(f"wrote {len(record['sets'])} sets to {out}")


if __name__ == "__main__":
    main()
