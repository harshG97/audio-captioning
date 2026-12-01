"""Clotho's caption files in the form the project reads.

    python -m style_prior.clotho_captions --clotho_dir <folder with clotho_captions_*.csv> \
        --out_dir ~/scratch/recap/clotho

Clotho has one row per clip (file_name, caption_1 ... caption_5). The project
reads one row per caption, with a `caption` column. This writes

    train.csv   from clotho_captions_development.csv
    val.csv     from clotho_captions_validation.csv
    test.csv    from clotho_captions_evaluation.csv
    clotho.json the development captions as a list: the caption set a target
                language model is trained on (style_prior.train_style_lm)
    captions.json  what was read and how many captions each rule changed

with columns file_name, caption; five rows per clip, in the order of the file.

The captions are put in the form of the captioner's own training captions
(data/paper_split): lower case, single spaces, and exactly one full stop at
the end. That full stop is the captioner's end-of-caption token, so a
language model trained on captions that end any other way would disagree
with the captioner about where a caption stops. Nothing else is changed.

Stops if a clip is in two splits (the language model must not see evaluation
captions), if a clip does not have its five captions, or if two files of a
split would share a clip id (the file name without its extension).
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import pandas as pd

from data.access_id import build_access_id_column

SPLITS = {"train": "development", "val": "validation", "test": "evaluation"}
CAPTION_COLUMNS = [f"caption_{i}" for i in range(1, 6)]
LM_SET = "clotho"
_ENDING = re.compile(r"[\s.!?,;:]+$")


def normalise(caption: str) -> str:
    """Lower case, single spaces, one full stop at the end."""
    text = _ENDING.sub("", " ".join(str(caption).split()).lower())
    if not text:
        raise ValueError(f"caption {caption!r} is empty")
    return text + "."


def changes(caption: str) -> dict[str, bool]:
    """Which rules change this caption."""
    raw = str(caption)
    spaced = " ".join(raw.split())
    return {"spaces": spaced != raw, "case": spaced.lower() != spaced,
            "ending": _ENDING.sub("", spaced) + "." != spaced}


def write_whole(path: Path, text: str) -> None:
    """Under another name first: both Slurm stages write these files, and a
    job reading one must never see half of it."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        print(f"note: {path.name} is not UTF-8; read as Latin-1")
        return pd.read_csv(path, encoding="latin-1")


def read_split(path: Path) -> pd.DataFrame:
    """One row per caption (file_name, caption), normalised, with the raw caption kept beside it."""
    df = read_csv(path)
    needed = ["file_name", *CAPTION_COLUMNS]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise SystemExit(f"{path} has no column {missing}; found {list(df.columns)}")
    if df["file_name"].isna().any() or df["file_name"].duplicated().any():
        raise SystemExit(f"{path} has an empty or repeated file_name")
    incomplete = df[df[CAPTION_COLUMNS].isna().any(axis=1) |
                    (df[CAPTION_COLUMNS].astype(str).apply(lambda col: col.str.strip()) == "").any(axis=1)]
    if len(incomplete):
        raise SystemExit(f"{path}: {len(incomplete)} clips do not have five captions, e.g. "
                         f"{incomplete['file_name'].iloc[0]!r}")
    long = df.melt(id_vars="file_name", value_vars=CAPTION_COLUMNS, var_name="which", value_name="raw")
    order = {name: i for i, name in enumerate(df["file_name"])}
    long = long.assign(_clip=long["file_name"].map(order)).sort_values(["_clip", "which"], kind="stable")
    long["caption"] = long["raw"].map(normalise)
    ids = build_access_id_column(df[["file_name"]], "clotho")["access_id"]
    if ids.duplicated().any():
        raise SystemExit(f"{path}: two files share the clip id {ids[ids.duplicated()].iloc[0]!r}")
    return long[["file_name", "caption", "raw"]].reset_index(drop=True)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Clotho caption files, one row per caption, in the captioner's form.")
    p.add_argument("--clotho_dir", required=True, help="Folder holding clotho_captions_<split>.csv")
    p.add_argument("--out_dir", required=True)
    args = p.parse_args(argv)

    source = Path(args.clotho_dir)
    frames = {}
    for split, name in SPLITS.items():
        path = source / f"clotho_captions_{name}.csv"
        if not path.is_file():
            raise SystemExit(f"no {path}")
        frames[split] = read_split(path)

    clips = {split: set(build_access_id_column(df[["file_name"]], "clotho")["access_id"])
             for split, df in frames.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = clips[a] & clips[b]
        if shared:
            raise SystemExit(f"{len(shared)} clips are in both {SPLITS[a]} and {SPLITS[b]}, e.g. "
                             f"{sorted(shared)[:3]}")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    record = {"clotho_dir": str(source), "rules": "lower case, single spaces, one full stop at the end",
              "splits": {}}
    print(f"{'split':6s}{'from':>13s}{'clips':>7s}{'captions':>10s}{'mean words':>12s}"
          f"{'case':>8s}{'ending':>8s}{'spaces':>8s}")
    for split, df in frames.items():
        changed = pd.DataFrame([changes(c) for c in df["raw"]])
        info = {"source": f"clotho_captions_{SPLITS[split]}.csv", "n_clips": len(clips[split]),
                "n_captions": len(df),
                "mean_words": round(float(df["caption"].str.split().str.len().mean()), 3),
                "changed": {rule: int(changed[rule].sum()) for rule in ("case", "ending", "spaces")},
                "full_stop_inside": int(df["caption"].str[:-1].str.contains(".", regex=False).sum())}
        record["splits"][split] = info
        write_whole(out / f"{split}.csv", df[["file_name", "caption"]].to_csv(index=False))
        print(f"{split:6s}{SPLITS[split]:>13s}{info['n_clips']:7d}{info['n_captions']:10d}"
              f"{info['mean_words']:12.2f}" + "".join(f"{info['changed'][r]:8d}" for r in ("case", "ending", "spaces")))
    write_whole(out / f"{LM_SET}.json",
                json.dumps(frames["train"]["caption"].tolist(), ensure_ascii=False, indent=0) + "\n")
    write_whole(out / "captions.json", json.dumps(record, indent=2) + "\n")
    print("case, ending, spaces: captions changed by each rule")
    inside = {split: info["full_stop_inside"] for split, info in record["splits"].items()}
    print(f"captions with a full stop before their end (the captioner ends a caption at its first one): "
          + ", ".join(f"{split} {n}" for split, n in inside.items()))
    print(f"wrote train.csv, val.csv, test.csv and {LM_SET}.json ({len(frames['train'])} captions) to {out}")


if __name__ == "__main__":
    main()
