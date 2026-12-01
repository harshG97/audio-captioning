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

The language model must not see captions of a clip that is scored. Clotho's
splits are meant to share no audio, but a file name can turn up in two of
them. A development clip whose name is also in validation or evaluation is
therefore left out of train.csv and clotho.json, whether or not it is the
same recording, and is listed with how many of its captions the two splits
share. More than MAX_SHARED such clips means the files are not three
separate splits, and the script stops. A name in both validation and
evaluation is only reported: neither is training data here.

Also stops if a clip does not have its five captions, or if two files of a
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
MAX_SHARED = 20       # development clips whose name is also in a scored split, before it stops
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

    ids = {split: build_access_id_column(df[["file_name"]], "clotho")["access_id"] for split, df in frames.items()}
    clips = {split: set(ids[split]) for split in frames}

    def same_captions(clip: str, a: str, b: str) -> int:
        """How many captions the clip of that name has word for word in both splits."""
        return len(set(frames[a]["caption"][ids[a] == clip]) & set(frames[b]["caption"][ids[b] == clip]))

    left_out = [{"clip": clip, "also_in": SPLITS[other], "same_captions": same_captions(clip, "train", other)}
                for other in ("val", "test") for clip in sorted(clips["train"] & clips[other])]
    if len({entry["clip"] for entry in left_out}) > MAX_SHARED:
        raise SystemExit(f"{len({entry['clip'] for entry in left_out})} development clips have a name that is also "
                         f"in validation or evaluation, e.g. {[entry['clip'] for entry in left_out[:3]]}. These "
                         "are not three separate splits.")
    in_both_scored = [{"clip": clip, "same_captions": same_captions(clip, "val", "test")}
                      for clip in sorted(clips["val"] & clips["test"])]
    if left_out:
        keep = ~ids["train"].isin({entry["clip"] for entry in left_out})
        frames["train"], ids["train"] = frames["train"][keep].reset_index(drop=True), ids["train"][keep]
        clips["train"] = set(ids["train"])
        if not clips["train"]:
            raise SystemExit("every development clip has a name that is also in validation or evaluation")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    record = {"clotho_dir": str(source), "rules": "lower case, single spaces, one full stop at the end",
              "left_out_of_train": left_out, "in_validation_and_evaluation": in_both_scored, "splits": {}}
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
    for entry in left_out:
        print(f"left out of train.csv and {LM_SET}.json: '{entry['clip']}', a name that is also in "
              f"{entry['also_in']} ({entry['same_captions']} of 5 captions the same there)")
    for entry in in_both_scored:
        print(f"note: '{entry['clip']}' is a name in both validation and evaluation "
              f"({entry['same_captions']} of 5 captions the same)")
    lm_set = set(frames["train"]["caption"])
    word_for_word = {split: int(frames[split]["caption"].isin(lm_set).sum()) for split in ("val", "test")}
    record["captions_word_for_word_in_train"] = word_for_word
    print(f"captions that are word for word in train.csv: val {word_for_word['val']} of {len(frames['val'])}, "
          f"test {word_for_word['test']} of {len(frames['test'])}")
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
