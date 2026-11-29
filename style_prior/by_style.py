"""CIDEr by the style of each clip's references, with a paired bootstrap.

    python -m style_prior.by_style ~/scratch/recap/runs/<run> [more runs]

The summary table scores an evaluation set as a whole. An evaluation set is a
mixture: some clips have long references, some short ones. A style LM that
helps the clips of its own style and hurts the others can come out flat on
the whole set. This script scores the captions style_prior.decode already
wrote, clip by clip, and averages over three groups of clips:

    long    more than half of the clip's references are long
    short   more than half of the clip's references are short
    other   the rest

"long" and "short" are the rules of build_style_sets.py, the ones the style
LMs were trained with. Nothing is decoded.

For every setting and group:
    CIDEr       mean per-clip CIDEr over the group's clips. The word weights
                (IDF) come from the references of the whole set, so over all
                clips this is exactly the CIDEr of the summary table.
    change      CIDEr minus plain decoding, on the same clips.
    vs length   CIDEr minus what the length control scores at the same mean
                caption length, both measured on the group's clips (see
                summarize.py).

Each difference comes with a 95% interval from a paired bootstrap: the
group's clips are drawn again with replacement, every setting is averaged
over the same draw, and the difference is taken. The word weights stay those
of the full set. An interval that excludes zero says the difference is
unlikely to come from which clips happen to be in the set; it says nothing
about a different training seed.

PTB tokenization needs Java, as in score_predictions.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from score_predictions import _build_io, _has_java, _ptb_tokenize
from style_prior.build_style_sets import RULES, is_long, is_short
from style_prior.summarize import load, set_names, settings

GROUPS = ("all", "long", "short", "other")
GROUP_LABELS = {"all": "all clips", "long": "long-reference clips", "short": "short-reference clips",
                "other": "other clips"}
CONTROL_KINDS = ("base", "length")              # the points of the length control
VERSUS_KINDS = ("mask", "fusion", "penalty")    # rows that get a "vs length"
MIN_IN_RANGE = 0.95        # share of resamples that must lie inside the length control for an interval
SAME_CIDER = 1e-6          # how far the mean per-clip CIDEr may be from the stored corpus CIDEr


def reference_style(references: Sequence[str]) -> str:
    """'long', 'short' or 'other', by what more than half of the references are."""
    refs = [str(r).strip() for r in references]
    if 2 * sum(map(is_long, refs)) > len(refs):
        return "long"
    if 2 * sum(map(is_short, refs)) > len(refs):
        return "short"
    return "other"


def tokenize(gts: dict, res: dict) -> tuple[dict, dict]:
    """PTB tokenization, as score_predictions.py does it."""
    if not _has_java():
        raise SystemExit("PTB tokenization needs `java` on PATH (install a JRE), as in score_predictions.py")
    return _ptb_tokenize(gts, res)


def clip_scores(preds: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per-clip CIDEr and caption length in words, in the order of preds.

    The CIDEr is pycocoevalcap's, with the word weights taken over every clip
    of preds, so its mean is the corpus CIDEr score_predictions.py reports.
    """
    from pycocoevalcap.cider.cider import Cider

    gts, res = tokenize(*_build_io(preds))
    _, per_clip = Cider().compute_score(gts, res)       # scored in the order of gts, which is that of preds
    per_clip = np.asarray(per_clip, dtype=np.float64)
    if per_clip.shape != (len(preds),):
        raise SystemExit(f"CIDEr returned {per_clip.shape} scores for {len(preds)} clips")
    words = np.array([len(str(v["prediction"]).split()) for v in preds.values()], dtype=np.float64)
    return per_clip, words


def control_at(words: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """CIDEr of the length control at `words` mean words, row by row.

    xs and ys hold one row per resample and one column per control point (its
    mean words and its CIDEr). Read off a straight line between the two
    nearest points, as summarize.at_same_length does; NaN where `words` is
    outside the points or there are fewer than two.
    """
    out = np.full(words.shape, np.nan)
    if xs.shape[1] < 2:
        return out
    order = np.argsort(xs, axis=1, kind="stable")
    xs, ys = np.take_along_axis(xs, order, axis=1), np.take_along_axis(ys, order, axis=1)
    for j in range(xs.shape[1] - 1):
        x0, x1, y0, y1 = xs[:, j], xs[:, j + 1], ys[:, j], ys[:, j + 1]
        inside = (x0 <= words) & (words <= x1) & np.isnan(out)
        wide = x1 > x0
        line = y0 + (y1 - y0) * (words - x0) / np.where(wide, x1 - x0, 1.0)
        out = np.where(inside, np.where(wide, line, y0), out)
    return out


def interval(values: np.ndarray) -> list[float]:
    low, high = np.percentile(values, [2.5, 97.5])
    return [float(low), float(high)]


def group_rows(scored: list[dict], members: np.ndarray, resamples: int, rng: np.random.Generator) -> list[dict]:
    """One row per setting for the clips in `members` (positions in the set).

    scored: [{"kind", "label", "cider": per-clip array, "words": per-clip array}], plain decoding first.
    """
    n = len(members)
    # Row b of `draws` is one resample: how often each clip was drawn, over n. All settings share it.
    draws = rng.multinomial(n, np.full(n, 1.0 / n), size=resamples) / n
    one = np.full((1, n), 1.0 / n)

    def means(weights: np.ndarray, values: np.ndarray) -> np.ndarray:
        return weights @ values[members]

    base = scored[0]
    control = [s for s in scored if s["kind"] in CONTROL_KINDS]

    def control_points(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (np.stack([means(weights, s["words"]) for s in control], axis=1),
                np.stack([means(weights, s["cider"]) for s in control], axis=1))

    exact_points, drawn_points = control_points(one), control_points(draws)
    rows = []
    for s in scored:
        row = {"kind": s["kind"], "label": s["label"], "cider": float(means(one, s["cider"])[0]),
               "words": float(means(one, s["words"])[0])}
        if s is not base:
            row["change"] = row["cider"] - float(means(one, base["cider"])[0])
            row["change_interval"] = interval(means(draws, s["cider"] - base["cider"]))
        if s["kind"] in VERSUS_KINDS:
            at_length = control_at(means(one, s["words"]), *exact_points)[0]
            if not np.isnan(at_length):
                row["vs_length"] = row["cider"] - float(at_length)
                drawn = means(draws, s["cider"]) - control_at(means(draws, s["words"]), *drawn_points)
                inside = np.isfinite(drawn)
                if inside.mean() >= MIN_IN_RANGE:
                    row["vs_length_interval"] = interval(drawn[inside])
        rows.append(row)
    return rows


def analyse(run_dir: str, output_dir: Optional[str] = None, resamples: int = 10000, seed: int = 0) -> dict:
    run = Path(run_dir.rstrip("/"))
    out = Path(output_dir) if output_dir else run / "style_prior"
    if not (out / "inputs.txt").is_file():
        raise SystemExit(f"{out} holds no style_prior results (no inputs.txt)")
    found = settings(run, out)
    record = {"run": run.name, "resamples": resamples, "seed": seed,
              "rules": {"long": RULES["long"], "short": RULES["short"]}, "sets": {}}
    for set_index, name in enumerate(set_names(out)):
        scored, references = [], None
        for kind, label, folder, stem in found:
            suffix = f"_{stem}" if stem else ""
            preds_path, metrics_path = folder / f"preds_{name}{suffix}.json", folder / f"metrics_{name}{suffix}.json"
            if not preds_path.is_file():
                continue
            preds = load(preds_path)
            refs = {clip: list(v["references"]) for clip, v in preds.items()}
            if references is None:
                if kind != "base":
                    raise SystemExit(f"{out} has no plain decoding for {name} ({out}/base/preds_{name}.json)")
                references = refs
            elif refs != references:
                if kind == "penalty":       # the decode job's own results, shown for reference only
                    print(f"note: {preds_path} does not hold the clips and references of plain decoding; "
                          "left out", file=sys.stderr)
                    continue
                raise SystemExit(f"{preds_path} does not hold the clips and references of plain decoding, "
                                 "so its captions cannot be compared clip by clip")
            cider, words = clip_scores(preds)
            if metrics_path.is_file():
                stored = load(metrics_path).get("CIDEr")
                if stored is not None and abs(cider.mean() - stored) > SAME_CIDER:
                    raise SystemExit(f"{preds_path}: the per-clip CIDEr averages {cider.mean():.6f}, but "
                                     f"{metrics_path.name} says {stored:.6f}. The scoring here differs from "
                                     "score_predictions.py, so nothing is reported.")
            scored.append({"kind": kind, "label": label, "cider": cider, "words": words})
        if references is None:
            continue
        styles = np.array([reference_style(r) for r in references.values()])
        groups = {}
        for group_index, group in enumerate(GROUPS):
            members = np.flatnonzero(np.ones(len(styles), bool) if group == "all" else styles == group)
            if len(members) < 2:
                groups[group] = {"n_clips": int(len(members)), "rows": []}
                continue
            rng = np.random.default_rng([seed, set_index, group_index])
            groups[group] = {"n_clips": int(len(members)), "rows": group_rows(scored, members, resamples, rng)}
        record["sets"][name] = {"n_clips": len(references), "groups": groups}
    if not record["sets"]:
        raise SystemExit(f"{out} holds no captions to score")
    return record


def signed(x: float) -> str:
    return f"{x:+.3f}"


def table(record: dict) -> str:
    lines = [record["run"],
             f"long-reference clips: more than half of the references are long ({record['rules']['long']})",
             f"short-reference clips: more than half are short ({record['rules']['short']})",
             "change: CIDEr minus plain decoding; vs length: CIDEr minus the length control at the same mean "
             "length; both on the same clips",
             f"95% intervals: paired bootstrap over clips, {record['resamples']} resamples, "
             "word weights (IDF) of the full set"]
    unbounded = False
    for name, result in record["sets"].items():
        for group in GROUPS:
            g = result["groups"][group]
            lines += ["", f"{name}, {GROUP_LABELS[group]}: {g['n_clips']} of {result['n_clips']}"]
            if not g["rows"]:
                lines.append("  too few clips to score")
                continue
            width = max(len(r["label"]) for r in g["rows"])
            lines.append(f"{'setting':{width}s}  {'CIDEr':>6s} {'words':>6s}  {'change':>7s} {'95% interval':>17s}"
                         f"  {'vs length':>9s} {'95% interval':>17s}")
            for r in g["rows"]:
                line = f"{r['label']:{width}s}  {r['cider']:6.3f} {r['words']:6.2f}"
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
        lines += ["", f"* no interval: in more than {1 - MIN_IN_RANGE:.0%} of the resamples the captions are "
                      "shorter or longer than anything the length control produced"]
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="CIDEr of style_prior.decode results by reference style.")
    p.add_argument("runs", nargs="+", help="Finished run folders")
    p.add_argument("--output_dir", default=None,
                   help="Results folder, if decode was given one (only with a single run)")
    p.add_argument("--resamples", type=int, default=10000, help="Bootstrap resamples")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_write", action="store_true", help="Print only; do not write by_style.txt and .json")
    args = p.parse_args(argv)
    if args.output_dir and len(args.runs) > 1:
        raise SystemExit("--output_dir goes with a single run")
    if args.resamples < 100:
        raise SystemExit(f"--resamples must be 100 or more for a 95% interval (got {args.resamples})")
    for i, run in enumerate(args.runs):
        record = analyse(run, args.output_dir, args.resamples, args.seed)
        text = table(record)
        print(("\n" if i else "") + text, end="", flush=True)
        if not args.no_write:
            out = Path(args.output_dir) if args.output_dir else Path(run.rstrip("/"), "style_prior")
            (out / "by_style.txt").write_text(text)
            (out / "by_style.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
