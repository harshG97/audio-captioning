"""The settings picked on validation, read on the evaluation set.

    python -m style_prior.confirm <results folder> --tuned tuned.json

The folder is what style_prior.decode wrote for one run on the evaluation
set, after the picks of style_prior.tune were decoded there (submit.sh
clotho-confirm does both). Nothing is decoded here.

Two tables per metric: CIDEr; FENSE, where style_prior.fense has scored the
captions; and SPICE, METEOR, SPIDEr and SPIDEr-FL, where style_prior.aac_scores
has (from aac-metrics, the package the DCASE challenge uses):

  * every pick, plain decoding and the tuned length control, with the change
    against plain decoding and against the length control at the same mean
    caption length (as in by_style.py);
  * the tuned fusion against each thing it has to beat, clip by clip:
      the tuned length control   the baseline with the same tuning. This is
                                 the comparison the rule reads.
      the pick without a prior   is anything gained by subtracting the prior?
                                 Without it the method is plain LM fusion.
      the pick without a push    does the length push add to the language models?
      the setting fixed before   did tuning change anything?

Every difference has a 95% interval from a paired bootstrap over clips: the
clips are drawn again with replacement, both settings are averaged over the
same draw, and the difference is taken (the word weights of CIDEr stay those
of the full set). The interval covers which clips are in the set, not another
training seed; that is what running a second seed is for.

Then the rule that was fixed before the run, applied to this run:
    go     the tuned fusion is at least --go CIDEr above the tuned length
           control and the interval excludes zero
    stop   it is less than --stop above, or the interval includes zero
and whether FENSE falls (an interval entirely below zero) against plain
decoding, or, with --fense_against length, against the tuned length control.
The rule itself asks for the same on every seed. Stage 2 used the defaults;
stage 3 (captioners with retrieved captions) reads --go 0.02 --stop 0.01
--fense_against length, fixed in its plan.

Writes confirm.txt and confirm.json into the results folder.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np

from style_prior import aac_check, by_style, fense
from style_prior.by_style import SAME_CIDER, group_rows, interval, signed
from style_prior.summarize import fmt, fusion_stem, load, set_names, settings
from style_prior.tune import PICK_LABELS, dataset_of, describe, retrieval_of, set_line

METRICS = ("cider", "fense") + tuple(metric for metric, _ in aac_check.EXTRA)   # cider, fense first: their draws stay as they were
METRIC_NAMES = {"cider": "CIDEr", "fense": "FENSE", **dict(aac_check.EXTRA)}
ROUNDING = 1e-9     # a difference of means that is the bar itself must not miss it by floating point
VERSUS = (("no_prior", "the pick without a prior"), ("no_push", "the pick without a length push"),
          ("untuned", "the setting fixed before tuning"))


def paired(a: np.ndarray, b: np.ndarray, draws: np.ndarray) -> dict:
    """Mean of a minus mean of b over the clips, and its interval over the resamples."""
    return {"difference": float(a.mean() - b.mean()), "interval": interval(draws @ (a - b))}


def analyse(folder: str, tuned_path: str, set_name: Optional[str] = None, resamples: int = 10000, seed: int = 0,
            go: float = 0.03, stop: float = 0.015, fense_against: str = "plain") -> dict:
    out = Path(folder.rstrip("/"))
    if not (out / "inputs.txt").is_file():
        raise SystemExit(f"{out} holds no style_prior results (no inputs.txt)")
    tuned = load(Path(tuned_path))
    names = set_names(out)
    if set_name is None:
        if len(names) != 1:
            raise SystemExit(f"{out} holds {len(names)} evaluation sets ({', '.join(names)}): name one with --set")
        set_name = names[0]
    elif set_name not in names:
        raise SystemExit(f"{out} has no evaluation set '{set_name}'")
    if tuned.get("retrieval", {}) != retrieval_of(out):
        raise SystemExit(f"the picks in {tuned_path} were made on runs decoded with "
                         f"{tuned.get('retrieval') or 'no retrieval'}, but {out} was decoded with "
                         f"{retrieval_of(out) or 'no retrieval'}")
    if "dataset" in tuned and tuned["dataset"] != dataset_of(out):       # picks made before stage 4 do not say
        own = "the run's own dataset"
        raise SystemExit(f"the picks in {tuned_path} were made on {tuned['dataset'] or own}, but "
                         f"{out} was decoded on {dataset_of(out) or own}")
    if set_line(out, set_name).split("=", 1)[1] == tuned["set_spec"] or str(out) in tuned["folders"]:
        raise SystemExit(f"'{set_name}' in {out} is the set the picks were chosen on ({tuned['set_spec']}). "
                         "Confirming on it would show nothing: give the results on the evaluation set.")

    # What has to be there: plain decoding, the length control, every pick.
    wanted = [("base", "plain decoding", out / "base", "", [])]
    eos_bias = float(tuned["length"]["eos_bias"])
    control_stem = f"eos{fmt(eos_bias)}"
    points = [(label, stem) for kind, label, _, stem in settings(out.parent, out) if kind == "length"]
    if eos_bias != 0 and control_stem not in [stem for _, stem in points]:
        points.append((f"length control, eos {eos_bias:+g}", control_stem))     # asked for by name: missing is an error
    for label, stem in points:
        wanted.append(("length", label, out / "length", stem, ["tuned length control"] if stem == control_stem else []))
    by_setting: dict[tuple, list[str]] = {}
    for name, pick in tuned["picks"].items():
        by_setting.setdefault((pick["prior"], pick["a"], pick["b"], pick["push"]), []).append(name)
    for (prior, a, b, push), picks in by_setting.items():
        wanted.append(("fusion", f"{tuned['target']} LM, {describe(prior, a, b, push)}",
                       out / tuned["target"] / prior, fusion_stem(a, b, push), picks))

    scored, references = [], None
    for kind, label, where, stem, roles in wanted:
        suffix = f"_{stem}" if stem else ""
        preds_path, metrics_path = where / f"preds_{set_name}{suffix}.json", where / f"metrics_{set_name}{suffix}.json"
        if not preds_path.is_file():
            if kind == "length" and not roles:
                continue
            raise SystemExit(f"{label} is not decoded for '{set_name}' in {out} (no {preds_path}). "
                             "Decode the picks there first (submit.sh clotho-confirm).")
        preds = load(preds_path)
        refs = {clip: list(v["references"]) for clip, v in preds.items()}
        if references is None:
            references = refs
        elif refs != references:
            raise SystemExit(f"{preds_path} does not hold the clips and references of plain decoding, "
                             "so its captions cannot be compared clip by clip")
        cider, words = by_style.clip_scores(preds)
        if metrics_path.is_file():
            kept = load(metrics_path).get("CIDEr")
            if kept is not None and abs(cider.mean() - kept) > SAME_CIDER:
                raise SystemExit(f"{preds_path}: the per-clip CIDEr averages {cider.mean():.6f}, but "
                                 f"{metrics_path.name} says {kept:.6f}; nothing is reported")
        parts = fense.stored(where, set_name, stem, preds)
        aac = aac_check.stored(where, set_name, stem, preds)
        scored.append({"kind": kind, "label": label, "roles": roles, "cider": cider, "words": words,
                       "fense": fense.fense_of(*parts) if parts else None,
                       **{metric: (aac[0].get(metric) if aac else None) for metric, _ in aac_check.EXTRA}})
    if eos_bias == 0:
        scored[0]["roles"].append("tuned length control")   # the control's best point is plain decoding itself
    role = {name: s for s in scored for name in s["roles"]}

    n = len(references)
    record = {"run": out.parent.name, "folder": str(out), "set": set_name, "n_clips": n, "resamples": resamples,
              "seed": seed, "tuned": str(tuned_path), "chosen_on": tuned["set"], "made": tuned.get("made"),
              "go": go, "stop": stop, "fense_against": fense_against, "metrics": {}}
    for index, metric in enumerate(METRICS):
        if any(s[metric] is None for s in scored):
            continue
        rng = np.random.default_rng([seed, index])
        rows = group_rows([{**s, "cider": s[metric]} for s in scored], np.arange(n), resamples, rng)
        for row, s in zip(rows, scored):
            row["score"] = row.pop("cider")
            row["roles"] = s["roles"]
        draws = rng.multinomial(n, np.full(n, 1.0 / n), size=resamples) / n
        best = role["tuned"][metric]
        against = [{"against": "the tuned length control", **paired(best, role["tuned length control"][metric], draws)}]
        for name, label in VERSUS:
            if name in role and role[name] is not role["tuned"]:
                against.append({"against": label, **paired(best, role[name][metric], draws)})
        record["metrics"][metric] = {"rows": rows, "tuned_against": against}

    gain = record["metrics"]["cider"]["tuned_against"][0]
    low, high = gain["interval"]
    record["rule"] = {"gain": gain["difference"], "interval": gain["interval"],
                      "go": bool(gain["difference"] >= go - ROUNDING and low > 0),
                      "stop": bool(gain["difference"] < stop - ROUNDING or low <= 0 <= high)}
    if "fense" in record["metrics"]:
        if fense_against == "length":
            versus = record["metrics"]["fense"]["tuned_against"][0]       # the tuned length control
            change, change_interval = versus["difference"], versus["interval"]
        else:
            row = next(r for r in record["metrics"]["fense"]["rows"] if "tuned" in r["roles"])
            change, change_interval = row["change"], row["change_interval"]
        record["rule"]["fense_change"] = change
        record["rule"]["fense_interval"] = change_interval
        record["rule"]["fense_falls"] = bool(change_interval[1] < 0)
    return record


def bracket(pair: list[float]) -> str:
    return f"[{signed(pair[0])}, {signed(pair[1])}]"


def table(record: dict) -> str:
    lines = [record["run"], f"{record['set']}: {record['n_clips']} clips",
             f"settings picked on {record['chosen_on']} ({record['tuned']}, made {record['made']})",
             f"95% intervals: paired bootstrap over clips, {record['resamples']} resamples"]
    names = METRIC_NAMES
    for metric, result in record["metrics"].items():
        rows = result["rows"]
        marks = [", ".join(PICK_LABELS.get(r, r) for r in row["roles"]) for row in rows]
        width = max(len(r["label"]) for r in rows)
        lines += ["", f"{names[metric]}",
                  f"{'setting':{width}s}  {names[metric]:>6s} {'words':>6s}  {'change':>7s} {'95% interval':>17s}"
                  f"  {'vs length':>9s} {'95% interval':>17s}"]
        for r, mark in zip(rows, marks):
            line = f"{r['label']:{width}s}  {r['score']:6.3f} {r['words']:6.2f}"
            line += f"  {signed(r['change']):>7s} {bracket(r['change_interval']):>17s}" if "change" in r else " " * 27
            if "vs_length" in r:
                line += f"  {signed(r['vs_length']):>9s} " + (f"{bracket(r['vs_length_interval']):>17s}"
                                                              if "vs_length_interval" in r else f"{'*':>17s}")
            elif mark:
                line += " " * 29
            lines.append(line.rstrip() if not mark else f"{line}  <- {mark}")
        wide = max(len(a["against"]) for a in result["tuned_against"])
        lines += ["", f"{names[metric]} of the tuned fusion, minus",
                  *(f"  {a['against']:{wide}s}  {signed(a['difference']):>7s} {bracket(a['interval']):>17s}"
                    for a in result["tuned_against"])]
    if "fense" not in record["metrics"]:
        lines += ["", "FENSE: not scored for every setting here (python -m style_prior.fense, or submit.sh clotho-fense)"]
    if not any(metric in record["metrics"] for metric, _ in aac_check.EXTRA):
        lines += ["", "SPICE, METEOR, SPIDEr, SPIDEr-FL: not scored for every setting here (submit.sh clotho-aac)"]
    rule = record["rule"]
    if rule["go"]:
        verdict = f"reaches the bar for going on (at least {signed(record['go'])}, interval clear of zero)"
    elif rule["stop"]:
        verdict = (f"is at the bar for stopping (under {signed(record['stop'])}, or an interval that includes zero)")
    else:
        verdict = f"is between the two bars ({signed(record['stop'])} and {signed(record['go'])})"
    lines += ["", f"the rule on this run: tuned fusion minus tuned length control is {signed(rule['gain'])} "
                  f"{bracket(rule['interval'])} CIDEr, which {verdict}"]
    if "fense_falls" in rule:
        against = "the tuned length control" if record.get("fense_against") == "length" else "plain decoding"
        lines.append(f"FENSE against {against}: {signed(rule['fense_change'])} {bracket(rule['fense_interval'])}, "
                     + ("which is a fall: the interval is entirely below zero" if rule["fense_falls"]
                        else "which is not a fall"))
    lines.append("the rule asks for the same on every seed")
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="The settings picked on validation, read on the evaluation set.")
    p.add_argument("folder", help="Results folder of style_prior.decode on the evaluation set, for one run")
    p.add_argument("--tuned", required=True, help="The picks written by style_prior.tune")
    p.add_argument("--set", default=None, help="The evaluation set, if the folder holds several")
    p.add_argument("--go", type=float, default=0.03, help="CIDEr over the tuned length control that counts as a go")
    p.add_argument("--stop", type=float, default=0.015, help="Under this, a stop")
    p.add_argument("--fense_against", default="plain", choices=["plain", "length"],
                   help="What the tuned fusion's FENSE must not fall against: plain decoding (stage 2) or the "
                        "tuned length control (stage 3)")
    p.add_argument("--resamples", type=int, default=10000, help="Bootstrap resamples")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_write", action="store_true", help="Print only; do not write confirm.txt and .json")
    args = p.parse_args(argv)
    if args.resamples < 100:
        raise SystemExit(f"--resamples must be 100 or more for a 95% interval (got {args.resamples})")
    if not 0 <= args.stop <= args.go:
        raise SystemExit("--stop is 0 or more and at most --go")
    record = analyse(args.folder, args.tuned, args.set, args.resamples, args.seed, args.go, args.stop,
                     args.fense_against)
    text = table(record)
    print(text, end="", flush=True)
    if not args.no_write:
        out = Path(args.folder.rstrip("/"))
        (out / "confirm.txt").write_text(text)
        (out / "confirm.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
