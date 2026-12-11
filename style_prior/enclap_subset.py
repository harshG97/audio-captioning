"""CIDEr on EnCLAP's own AudioCaps test clips, for the comparison with published tables.

    python -m style_prior.enclap_subset <results folder> --tuned <picks> --theirs <repro/test_ours.csv>

The results folder is the one enclap-confirm decoded on AudioCaps test (975
clips). EnCLAP's test CSV, and DRCap's table that quotes EnCLAP-large, use 957
of them. The reproduction gate wrote that CSV with each clip renamed to ours
(repro/test_ours.csv), so it names the 957 clips and holds their captions.

For plain decoding, the tuned length control and every pick, the captions of
those clips are scored again with their references, CIDEr's word weights
taken over the 957 clips, as a 957-clip test set would. Nothing is decoded.
Each setting is first scored on all its clips and checked against the CIDEr
its decode stored, so the scoring here is the one the confirm read.
The tuned fusion minus plain decoding and minus the tuned length control get
95% intervals from a paired bootstrap over the clips. The rule is not read
here: it was read on the full test set (confirm.txt).

Our references for these clips come from the project's test CSV; the table
also says on how many clips they differ from theirs (after lower-casing and
dropping punctuation). --references ours scores with ours instead.

Writes subset_<clips>.txt and .json into the results folder.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from style_prior import by_style
from style_prior.by_style import SAME_CIDER, interval, signed
from style_prior.summarize import fmt, fusion_stem, load, set_names
from style_prior.tune import PICK_LABELS, describe

CAPTIONS = [f"caption_{i}" for i in range(1, 6)]     # EnCLAP's test CSVs
ROLE_LABELS = {"length": "tuned length control"}


def their_clips(path) -> dict[str, list[str]]:
    """{our clip name: their references}, in their order, from the gate's test_ours.csv."""
    df = pd.read_csv(path)
    missing = [c for c in ["file_path"] + CAPTIONS if c not in df.columns]
    if missing:
        raise SystemExit(f"{path} has no {missing}: give the gate's repro/test_ours.csv")
    names = [Path(str(p)).stem for p in df["file_path"]]
    if len(set(names)) != len(names):
        raise SystemExit(f"{path}: a clip is listed twice")
    return {name: [str(c) for c in row if isinstance(c, str) and c.strip()]
            for name, row in zip(names, df[CAPTIONS].itertuples(index=False))}


def normal(caption: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", caption.lower()).split())


def restrict(preds: dict, theirs: dict[str, list[str]], references: str) -> tuple[dict, int]:
    """preds on their clips, in their order, with the references asked for; and on how many
    clips our references differ from theirs."""
    missing = [c for c in theirs if c not in preds]
    if missing:
        raise SystemExit(f"{len(missing)} of their {len(theirs)} clips are not in the results ({missing[:5]})")
    differ = sum(sorted(map(normal, preds[c]["references"])) != sorted(map(normal, refs))
                 for c, refs in theirs.items())
    out = {c: {"prediction": preds[c]["prediction"],
               "references": list(theirs[c] if references == "theirs" else preds[c]["references"])}
           for c in theirs}
    return out, differ


def wanted(out: Path, tuned: dict, set_name: str) -> list[dict]:
    """Plain decoding, the tuned length control and each pick: label, roles and captions file."""
    eos = float(tuned["length"]["eos_bias"])
    rows = [{"label": "plain decoding", "roles": ["plain"] + (["length"] if eos == 0 else []),
             "path": out / "base" / f"preds_{set_name}.json"}]
    if eos != 0:
        rows.append({"label": f"length control, eos {eos:+g}", "roles": ["length"],
                     "path": out / "length" / f"preds_{set_name}_eos{fmt(eos)}.json"})
    by_setting: dict[tuple, list[str]] = {}
    for name, pick in tuned["picks"].items():
        by_setting.setdefault((pick["prior"], pick["a"], pick["b"], pick["push"]), []).append(name)
    for (prior, a, b, push), names in by_setting.items():
        rows.append({"label": f"{tuned['target']} LM, {describe(prior, a, b, push)}", "roles": names,
                     "path": out / tuned["target"] / prior / f"preds_{set_name}_{fusion_stem(a, b, push)}.json"})
    for row in rows:
        if not row["path"].is_file():
            raise SystemExit(f"{row['label']} is not decoded in {out} (no {row['path']}): run enclap-confirm first")
    return rows


def analyse(folder: str, tuned_path: str, theirs_path: str, set_name: Optional[str] = None,
            references: str = "theirs", resamples: int = 10000, seed: int = 0) -> dict:
    out = Path(folder.rstrip("/"))
    if not (out / "inputs.txt").is_file():
        raise SystemExit(f"{out} holds no style_prior results (no inputs.txt)")
    names = set_names(out)
    if set_name is None:
        if len(names) != 1:
            raise SystemExit(f"{out} holds {len(names)} sets ({', '.join(names)}): name one with --set")
        set_name = names[0]
    tuned = load(Path(tuned_path))
    theirs = their_clips(theirs_path)
    rows, differ = wanted(out, tuned, set_name), None
    for row in rows:
        full = load(row["path"])
        preds, differ_here = restrict(full, theirs, references)
        differ = differ_here if differ is None else differ
        row["full_clips"] = len(full)
        row["full_cider"] = float(by_style.clip_scores(full)[0].mean())
        stored = row["path"].with_name(row["path"].name.replace("preds_", "metrics_", 1))
        kept = load(stored).get("CIDEr") if stored.is_file() else None
        if kept is not None and abs(row["full_cider"] - kept) > SAME_CIDER:
            raise SystemExit(f"{row['path']}: scored here {row['full_cider']:.6f} on all {len(full)} clips, but "
                             f"{stored.name} says {kept:.6f}; nothing is reported")
        row["cider"], row["words"] = by_style.clip_scores(preds)
    role = {name: row for row in rows for name in row["roles"]}
    n = len(theirs)
    draws = np.random.default_rng(seed).integers(0, n, size=(resamples, n))

    def versus(other: str) -> dict:
        d = role["tuned"]["cider"] - role[other]["cider"]
        return {"difference": float(d.mean()), "interval": interval(d[draws].mean(axis=1))}

    return {"folder": str(out), "set": set_name, "tuned": str(tuned_path), "theirs": str(theirs_path),
            "clips": n, "references": references, "references_differ": differ, "resamples": resamples, "seed": seed,
            "rows": [{"label": r["label"], "roles": r["roles"], "cider": float(r["cider"].mean()),
                      "words": float(r["words"].mean()), "full_cider": r["full_cider"], "full_clips": r["full_clips"]}
                     for r in rows],
            "tuned_minus": {"length": versus("length"), "plain": versus("plain")}}


def table(record: dict) -> str:
    n, full = record["clips"], record["rows"][0]["full_clips"]
    lines = [record["folder"],
             f"CIDEr on their {n} clips (word weights over those clips), references: {record['references']}; "
             f"our references differ from theirs on {record['references_differ']} of {n} clips",
             f"95% intervals: paired bootstrap over the {n} clips, {record['resamples']} resamples", ""]
    width = max(len(r["label"]) for r in record["rows"])
    lines.append(f"{'setting':{width}s}  {f'{n} clips':>9s} {'words':>6s} {f'{full} clips':>9s}")
    for r in record["rows"]:
        marks = ", ".join(ROLE_LABELS.get(x) or PICK_LABELS[x] for x in r["roles"] if x != "plain")
        lines.append(f"{r['label']:{width}s}  {r['cider']:9.3f} {r['words']:6.2f} {r['full_cider']:9.3f}"
                     + (f"  <- {marks}" if marks else ""))
    lines.append("")
    for key, what in (("length", "the tuned length control"), ("plain", "plain decoding")):
        v = record["tuned_minus"][key]
        lo, hi = v["interval"]
        lines.append(f"tuned fusion minus {what}: {signed(v['difference'])}  [{signed(lo)}, {signed(hi)}]")
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="CIDEr on EnCLAP's own test clips, from captions already decoded.")
    p.add_argument("folder", help="Results folder of enclap-confirm on AudioCaps test")
    p.add_argument("--tuned", required=True, help="The picks written by style_prior.tune")
    p.add_argument("--theirs", required=True, help="The gate's repro/test_ours.csv (their clips, our names)")
    p.add_argument("--set", default=None, help="The evaluation set, if the folder holds several")
    p.add_argument("--references", default="theirs", choices=["theirs", "ours"],
                   help="Score with their CSV's captions (as their tables did) or the project's")
    p.add_argument("--resamples", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_write", action="store_true", help="Print only")
    args = p.parse_args(argv)
    record = analyse(args.folder, args.tuned, args.theirs, args.set, args.references, args.resamples, args.seed)
    text = table(record)
    print(text, end="")
    if not args.no_write:
        out = Path(args.folder.rstrip("/"))
        stem = f"subset_{record['clips']}" + ("" if args.references == "theirs" else "_our-references")
        (out / f"{stem}.txt").write_text(text)
        (out / f"{stem}.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
