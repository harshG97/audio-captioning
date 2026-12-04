"""The reference package's scores (style_prior.aac_scores) next to the project's own, and their tables.

    python -m style_prior.aac_check <results folder>

Runs in the captioner's environment, after style_prior.aac_scores has scored
the folder in the aac-metrics environment. Two parts:

agreement   for every setting: the project's CIDEr (pycocoevalcap, the number in
            every table so far) against aac-metrics' CIDEr-D, and the project's
            FENSE (style_prior.fense, a port) against aac-metrics' FENSE. The
            corpus values, the largest difference on any one clip, and on how
            many clips the two disagree about a fluency error. If they agree,
            the project's CIDEr and FENSE are the standard ones and can be
            quoted as such.

tables      SPICE, METEOR, SPIDEr and SPIDEr-FL for every setting, with the
            change against plain decoding and against the length control at
            the same caption length, and 95% intervals (paired bootstrap over
            clips, as in by_style.py and fense.py). "score" is the mean over
            clips, which the intervals are about; "package" is the corpus value
            aac-metrics reports. They are the same except for METEOR, whose
            corpus value is computed from counts pooled over all clips.

Writes aac.txt and aac.json into the results folder.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np

from style_prior import by_style, fense
from style_prior.by_style import group_rows, signed
from style_prior.summarize import load, set_names, settings

EXTRA = (("spice", "SPICE"), ("meteor", "METEOR"), ("spider", "SPIDEr"), ("spider_fl", "SPIDEr-FL"))
# What counts as the same number.
SAME_CIDER = 1e-4       # corpus CIDEr: the same algorithm on the same tokens
SAME_FENSE = 1e-3       # corpus FENSE: the same models, possibly on another device
SAME_FENSE_CLIP = 1e-2  # FENSE of one clip
FLIPS_OK = 0.01         # share of clips on which the fluency decision may differ


def aac_file(folder: Path, name: str, stem: str) -> Path:
    return folder / f"aac_{name}{f'_{stem}' if stem else ''}.json"


def stored(folder: Path, name: str, stem: str, preds: dict) -> Optional[tuple[dict, dict]]:
    """(per-clip arrays in the order of preds, corpus values), if aac_scores
    scored exactly these captions."""
    path = aac_file(folder, name, stem)
    if not path.is_file():
        return None
    record = load(path)
    clips = record.get("clips", {})
    if record.get("captions") != fense.captions_key(preds) or set(clips) != set(preds):
        return None
    keys = list(next(iter(clips.values()), {}))
    return {k: np.array([clips[c][k] for c in preds], dtype=np.float64) for k in keys}, dict(record["corpus"])


def agreement(label: str, preds: dict, cider: np.ndarray, aac: dict, folder: Path, name: str, stem: str) -> dict:
    row = {"label": label, "n_clips": len(preds), "cider": float(cider.mean())}
    if "cider_d" in aac:
        row["cider_aac"] = float(aac["cider_d"].mean())
        row["cider_clip"] = float(np.abs(cider - aac["cider_d"]).max())
    ours = fense.stored(folder, name, stem, preds)
    if ours is not None and "fense" in aac:
        mine = fense.fense_of(*ours)
        row["fense"] = float(mine.mean())
        row["fense_aac"] = float(aac["fense"].mean())
        row["fense_clip"] = float(np.abs(mine - aac["fense"]).max())
        if "fer" in aac:
            row["flips"] = int(((ours[1] > fense.ERROR_THRESHOLD) != (aac["fer"] > 0.5)).sum())
    return row


def verdict(rows: list[dict]) -> dict:
    cider = [abs(r["cider"] - r["cider_aac"]) for r in rows if "cider_aac" in r]
    fense_rows = [r for r in rows if "fense_aac" in r]
    out = {"settings": len(rows)}
    if cider:
        out["cider_max"] = max(cider)
        out["cider_same"] = bool(out["cider_max"] <= SAME_CIDER)
    if fense_rows:
        out["fense_max"] = max(abs(r["fense"] - r["fense_aac"]) for r in fense_rows)
        out["fense_clip_max"] = max(r["fense_clip"] for r in fense_rows)
        flips = [r.get("flips", 0) for r in fense_rows]
        out["flips"], out["flip_clips"] = sum(flips), sum(r["n_clips"] for r in fense_rows)
        out["fense_same"] = bool(out["fense_max"] <= SAME_FENSE and out["fense_clip_max"] <= SAME_FENSE_CLIP
                                 and out["flips"] <= FLIPS_OK * out["flip_clips"])
    return out


def analyse(folder: str, resamples: int = 10000, seed: int = 0) -> dict:
    out = Path(folder.rstrip("/"))
    if not (out / "inputs.txt").is_file():
        raise SystemExit(f"{out} holds no style_prior results (no inputs.txt)")
    found = [s for s in settings(out.parent, out) if s[0] in fense.KINDS]
    record = {"folder": str(out), "resamples": resamples, "seed": seed, "sets": {}}
    for set_index, name in enumerate(set_names(out)):
        entries, missing, references, check = [], [], None, []
        for kind, label, where, stem in found:
            preds_path = where / f"preds_{name}{f'_{stem}' if stem else ''}.json"
            if not preds_path.is_file():
                continue
            preds = load(preds_path)
            refs = {clip: list(v["references"]) for clip, v in preds.items()}
            if references is None:
                if kind != "base":
                    raise SystemExit(f"{out} has no plain decoding for {name}")
                references = refs
            elif refs != references:
                raise SystemExit(f"{preds_path} does not hold the clips and references of plain decoding")
            got = stored(where, name, stem, preds)
            if got is None:
                missing.append(label)
                continue
            aac, corpus = got
            cider, words = by_style.clip_scores(preds)
            check.append(agreement(label, preds, cider, aac, where, name, stem))
            entries.append({"kind": kind, "label": label, "words": words, "scores": aac, "corpus": corpus})
        result = {"n_clips": len(references or {}), "missing": missing, "agreement": check, "tables": {}}
        if not entries:
            record["sets"][name] = result
            continue
        result["verdict"] = verdict(check)
        if entries[0]["kind"] != "base":
            result["note"] = "plain decoding is not scored by aac-metrics, so there is nothing to compare with"
        else:
            for index, (metric, _) in enumerate(EXTRA):
                if not all(metric in e["scores"] for e in entries):
                    continue
                rng = np.random.default_rng([seed, set_index, index])
                rows = group_rows([{"kind": e["kind"], "label": e["label"], "cider": e["scores"][metric],
                                    "words": e["words"]} for e in entries], np.arange(len(references)), resamples, rng)
                for row, e in zip(rows, entries):
                    row["score"] = row.pop("cider")
                    row["package"] = e["corpus"].get(metric)
                result["tables"][metric] = rows
        record["sets"][name] = result
    if not any(r["agreement"] for r in record["sets"].values()):
        raise SystemExit(f"{out} holds no aac-metrics scores yet: run style_prior.aac_scores on it "
                         "in the aac-metrics environment (submit.sh clotho-aac)")
    return record


def bracket(pair) -> str:
    return f"[{signed(pair[0])}, {signed(pair[1])}]"


def table(record: dict) -> str:
    lines = [record["folder"],
             "agreement: the project's CIDEr and FENSE against aac-metrics' CIDEr-D and FENSE on the same captions",
             "tables: change against plain decoding, and against the length control at the same mean caption length;",
             f"95% intervals: paired bootstrap over clips, {record['resamples']} resamples"]
    unbounded = False
    for name, result in record["sets"].items():
        lines += ["", f"{name}: {result['n_clips']} clips"]
        if result["missing"]:
            lines.append(f"not scored by aac-metrics yet: {', '.join(result['missing'])}")
        if not result["agreement"]:
            continue
        rows = result["agreement"]
        width = max(len(r["label"]) for r in rows)
        lines += ["", "agreement",
                  f"{'setting':{width}s}  {'CIDEr':>7s} {'CIDEr-D':>7s} {'clip':>7s}  {'FENSE':>6s} {'package':>7s} "
                  f"{'clip':>6s} {'fluency':>7s}"]
        for r in rows:
            line = f"{r['label']:{width}s}  {r['cider']:7.4f} " + (
                f"{r['cider_aac']:7.4f} {r['cider_clip']:7.4f}" if "cider_aac" in r else f"{'':7s} {'':7s}")
            if "fense_aac" in r:
                line += f"  {r['fense']:6.4f} {r['fense_aac']:7.4f} {r['fense_clip']:6.4f} {r.get('flips', 0):7d}"
            lines.append(line.rstrip())
        lines.append("(clip: the largest difference on one clip; fluency: clips on which the two disagree "
                     "about a fluency error)")
        v = result["verdict"]
        if "cider_same" in v:
            lines.append(f"CIDEr: largest corpus difference {v['cider_max']:.2e}: "
                         + ("the project's CIDEr is aac-metrics' CIDEr-D" if v["cider_same"]
                            else "THEY DIFFER; look at the tokenization before quoting CIDEr against other papers"))
        if "fense_same" in v:
            lines.append(f"FENSE: largest corpus difference {v['fense_max']:.2e}, on one clip {v['fense_clip_max']:.2e}, "
                         f"fluency decisions differ on {v['flips']} of {v['flip_clips']} captions: "
                         + ("the port agrees with aac-metrics" if v["fense_same"]
                            else "THEY DIFFER; quote aac-metrics' FENSE, and look at the port"))
        else:
            lines.append("FENSE: the project's FENSE is not scored here (style_prior.fense), so there is nothing to compare")
        if result.get("note"):
            lines.append(result["note"])
        for metric, title in EXTRA:
            rows = result["tables"].get(metric)
            if not rows:
                continue
            width = max(len(r["label"]) for r in rows)
            lines += ["", title,
                      f"{'setting':{width}s}  {'score':>6s} {'package':>7s} {'words':>6s}  {'change':>7s} {'95% interval':>17s}"
                      f"  {'vs length':>9s} {'95% interval':>17s}"]
            for r in rows:
                package = f"{r['package']:7.3f}" if r.get("package") is not None else f"{'':7s}"
                line = f"{r['label']:{width}s}  {r['score']:6.3f} {package} {r['words']:6.2f}"
                if "change" in r:
                    line += f"  {signed(r['change']):>7s} {bracket(r['change_interval']):>17s}"
                if "vs_length" in r:
                    if "vs_length_interval" in r:
                        line += f"  {signed(r['vs_length']):>9s} {bracket(r['vs_length_interval']):>17s}"
                    else:
                        line += f"  {signed(r['vs_length']):>9s} {'*':>17s}"
                        unbounded = True
                lines.append(line)
    if unbounded:
        lines += ["", "* no interval: in too many resamples the captions are shorter or longer than anything the "
                      "length control produced"]
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="aac-metrics scores of style_prior results: agreement and tables.")
    p.add_argument("folder", help="Results folder of style_prior.decode, scored by style_prior.aac_scores")
    p.add_argument("--resamples", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_write", action="store_true", help="Print only; do not write aac.txt and aac.json")
    args = p.parse_args(argv)
    if args.resamples < 100:
        raise SystemExit(f"--resamples must be 100 or more for a 95% interval (got {args.resamples})")
    record = analyse(args.folder, args.resamples, args.seed)
    text = table(record)
    print(text, end="", flush=True)
    if not args.no_write:
        out = Path(args.folder.rstrip("/"))
        (out / "aac.txt").write_text(text)
        (out / "aac.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
