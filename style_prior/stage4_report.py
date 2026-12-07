"""Stage 4's report: captioners trained on Clotho, on AudioCaps test.

    python -m style_prior.stage4_report

Reads what the jobs decoded and scored; decodes nothing. Arms, per seed (see
the stage 4 plan, project doc clotho-stage4-reverse-plan.md):

    A  K0-clotho, plain decoding                      <K0 run>/style_prior_audiocaps<_tag>
    A' K0-clotho, its tuned length control             the same folder, picks audiocaps_tuned_<V>.json
    B  K0-clotho, its tuned fusion                     the same folder
    C  KR-clotho, Clotho captions in the prompt, plain <KR run>/style_prior_audiocaps_ds-clotho
    D  KR-clotho, AudioCaps captions, plain            <KR run>/style_prior_audiocaps_ds-ac
    D' the same, with its tuned length control         the same folder, picks audiocaps_tuned_<V>_kr-<family>.json
    E  the same, with its tuned fusion                 the same folder
    F  no captioner: the top retrieved AudioCaps caption, copied

Two rules, each read from the runs' confirm.json and checked against the
captions here (made with these picks and these bars, and its gain the
difference of the captions):

    K0-clotho, B minus A' (stage 2's rule, fixed in stage 4's plan):
        transfers          on both seeds +0.03 CIDEr or more, interval clear of
                           zero, FENSE not falling against plain decoding
        does not transfer  under +0.015 on both seeds, or both intervals include zero
        more seeds         anything else
    KR-clotho, E minus D' (stage 3's rule, copied unchanged):
        stacks             on both seeds +0.02 or more, interval clear of zero,
                           FENSE not falling against D'
        redundant          under +0.01 on both seeds, or both intervals include zero
        more seeds         anything else

Next to them, as in stage 3: B minus D' with its bands (+-0.02), D minus C,
C minus A, E and D against F, copy rates, how often a clip's own reference is
retrieved (expected 0), and the published Clotho to AudioCaps numbers.

Every difference has a 95% interval from a paired bootstrap over clips; within
a seed all comparisons share one set of draws. Writes report.txt and
report.json into --out; neither holds any caption.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Optional

import numpy as np

from style_prior import retrieve
from style_prior.by_style import signed
from style_prior.confirm import METRIC_NAMES, ROUNDING, bracket
from style_prior.stage3_report import (align, band, compare, copied, copy_rates, family_of, norm, own_reference_rate,
                                       picked, scored, set_line, set_names)
from style_prior.summarize import load
from style_prior.tune import dataset_of, retrieval_of

K0_RUN = "c_clotho_k0_beats-medium"
FAMILIES = {"drcap": "a_clotho_k3_beats-medium-drcap"}
TARGET, SOURCE = "ds-ac", "ds-clotho"
K0_RULE = {"go": 0.03, "stop": 0.015, "fense_against": "plain",
           "words": ("transfers", "does not transfer", "more seeds")}
KR_RULE = {"go": 0.02, "stop": 0.01, "fense_against": "length", "words": ("stacks", "redundant", "more seeds")}
PUBLISHED = (                   # Clotho to AudioCaps, AudioCaps test, CIDEr
    ("Prefix AAC (Kim et al.), no retrieval", 0.211),
    ("RECAP, Clotho captions retrieved (source only)", 0.191),
    ("RECAP, AudioCaps captions retrieved (LAION-CLAP, trained on AudioCaps)", 0.359),
    ("DRCap, its own CLAP, 450k-caption datastore (957 test clips)", 0.443),
    ("DRCap with LAION-CLAP (957 test clips)", 0.454),
)
ARM_LABELS = {"A": "A  K0, plain", "At": "A' K0, tuned length control", "B": "B  K0, tuned fusion",
              "C": "C  KR, Clotho captions, plain", "D": "D  KR, AudioCaps captions, plain",
              "Dt": "D' KR, AudioCaps captions, tuned length control", "E": "E  KR, AudioCaps captions, tuned fusion",
              "F": "F  copy the top AudioCaps caption"}


def on_audiocaps(folder: Path) -> None:
    if dataset_of(folder) != "audiocaps":
        raise SystemExit(f"{folder} was decoded on {dataset_of(folder) or 'the run own dataset'}, not AudioCaps")


def evaluation_set(folder: Path) -> str:
    names = set_names(folder)
    if len(names) != 1:
        raise SystemExit(f"{folder} holds {len(names)} evaluation sets ({', '.join(names)}); the report reads one")
    if not set_line(folder, names[0]).rstrip().endswith(":test"):
        raise SystemExit(f"{folder}: '{names[0]}' is not AudioCaps test ({set_line(folder, names[0])})")
    return names[0]


def k0_arms(folder: Path, tuned: dict) -> tuple[dict, Optional[dict]]:
    """A, A', B for one K0 run, and its confirm.json."""
    if not (folder / "inputs.txt").is_file():
        return {}, None
    on_audiocaps(folder)
    if retrieval_of(folder):
        raise SystemExit(f"{folder} was decoded with retrieval; K0's arms are decoded without")
    if tuned.get("retrieval"):
        raise SystemExit(f"K0's picks were made with retrieval ({tuned['retrieval']})")
    name = evaluation_set(folder)
    (cw, cs), (fw, fs) = picked(folder, tuned)
    arms = {k: v for k, v in (("A", scored(folder / "base", name, "")), ("At", scored(cw, name, cs)),
                              ("B", scored(fw, name, fs))) if v}
    confirmed = load(folder / "confirm.json") if (folder / "confirm.json").is_file() else None
    return arms, confirmed


def kr_arms(target: Path, source: Path, tuned: dict, family: str) -> tuple[dict, Optional[dict]]:
    """C, D, D', E for one KR run, and its confirm.json."""
    arms, confirmed = {}, None
    for folder, datastore in ((target, TARGET), (source, SOURCE)):
        if not (folder / "inputs.txt").is_file():
            continue
        on_audiocaps(folder)
        found = retrieval_of(folder)
        if found.get("datastore") != datastore or family_of(found.get("retriever")) != family:
            raise SystemExit(f"{folder} was decoded with {found or 'no retrieval'}, not KR-{family} with {datastore}")
        name = evaluation_set(folder)
        if datastore == SOURCE:
            got = scored(folder / "base", name, "")
            if got:
                arms["C"] = got
            continue
        if tuned.get("retrieval") != found:
            raise SystemExit(f"the KR-{family} picks were made on {tuned.get('retrieval')}, but {folder} was decoded "
                             f"with {found}")
        (cw, cs), (fw, fs) = picked(folder, tuned)
        for key, where, stem in (("D", folder / "base", ""), ("Dt", cw, cs), ("E", fw, fs)):
            got = scored(where, name, stem)
            if got:
                arms[key] = got
        if (folder / "confirm.json").is_file():
            confirmed = load(folder / "confirm.json")
    return arms, confirmed


def rule_of(confirmed: Optional[dict], fused: Optional[dict], control: Optional[dict], picks_path: Path,
            bars: dict, job: str) -> Optional[dict]:
    """The rule as the confirming job applied it, checked against the captions here."""
    if confirmed is None:
        return None
    if Path(confirmed.get("tuned", "")).resolve() != picks_path.resolve():
        raise SystemExit(f"{confirmed['folder']}/confirm.json was made with the picks in {confirmed.get('tuned')}, "
                         f"not {picks_path}")
    if (abs(confirmed.get("go", -1) - bars["go"]) > ROUNDING or abs(confirmed.get("stop", -1) - bars["stop"]) > ROUNDING
            or confirmed.get("fense_against") != bars["fense_against"]):
        raise SystemExit(f"{confirmed['folder']}/confirm.json applied go={confirmed.get('go')}, "
                         f"stop={confirmed.get('stop')}, FENSE against {confirmed.get('fense_against')}; the plan's "
                         f"rule here is go={bars['go']}, stop={bars['stop']}, FENSE against {bars['fense_against']}")
    rule = confirmed["rule"]
    if fused is not None and control is not None:
        here = float(fused["scores"]["cider"].mean() - control["scores"]["cider"].mean())
        if abs(here - rule["gain"]) > 1e-9:
            raise SystemExit(f"{confirmed['folder']}/confirm.json has a gain of {rule['gain']:.6f}, but the captions "
                             f"there give {here:.6f}: decoded again after confirming? Run {job} again")
    return rule


def verdict(rules: list[Optional[dict]], bars: dict) -> Optional[str]:
    if not rules or any(r is None for r in rules):
        return None
    yes, no, more = bars["words"]
    includes_zero = [r["interval"][0] <= 0 <= r["interval"][1] for r in rules]
    if all(r["gain"] >= bars["go"] - ROUNDING and r["interval"][0] > 0 for r in rules):
        if any("fense_falls" not in r for r in rules):
            return None                     # the rule needs FENSE too
        if not any(r["fense_falls"] for r in rules):
            return yes
    if all(r["gain"] < bars["stop"] - ROUNDING for r in rules) or all(includes_zero):
        return no
    return more


COMPARISONS = (   # (name, family of a or None for K0, arm a, family of b, arm b, what it asks)
    ("B - A'", None, "B", None, "At", "K0's rule: does the fusion transfer to this direction?"),
    ("E - D'", "{f}", "E", "{f}", "Dt", "KR's rule: does the fusion add to retrieval?"),
    ("B - D'", None, "B", "{f}", "Dt", "the fusion alone against retrieval alone"),
    ("D - C", "{f}", "D", "{f}", "C", "AudioCaps captions in the prompt instead of Clotho ones"),
    ("C - A", "{f}", "C", None, "A", "the retrieval captioner against K0, before AudioCaps captions enter"),
    ("E - F", "{f}", "E", "{f}", "F", "the tuned fusion against copying the top caption"),
    ("D' - F", "{f}", "Dt", "{f}", "F", "retrieval with a length control against copying"),
    ("D - F", "{f}", "D", "{f}", "F", "plain retrieval decoding against copying"),
)


def analyse(scratch: str, seeds: list[str], variant: str = "first10", tag: str = "", style_dir: Optional[str] = None,
            ac_train_csv: str = "data/paper_split/train.csv", k: int = 3, resamples: int = 10000,
            seed: int = 0) -> dict:
    root = Path(scratch)
    runs, style = root / "runs", Path(style_dir) if style_dir else root / "style_prior"
    tag = f"_{tag}" if tag else ""
    record = {"scratch": str(root), "variant": variant, "seeds": seeds, "k": k, "resamples": resamples, "seed": seed,
              "k0_folders": {}, "k0": {}, "families": {}, "per_seed": {}, "missing": []}
    k0_path = style / f"audiocaps_tuned_{variant}.json"
    k0_tuned = load(k0_path) if k0_path.is_file() else None
    if k0_tuned is None:
        record["missing"].append(f"K0: no picks ({k0_path})")
    datastore = None
    caches, picks = {}, {}
    for family in FAMILIES:
        path = style / f"audiocaps_tuned_{variant}_kr-{family}.json"
        if path.is_file():
            picks[family] = (path, load(path))
        else:
            record["missing"].append(f"KR-{family}: no picks ({path})")
        cache_path = root / f"audiocaps_retrieval_{family}" / f"retrieved_top4_{TARGET}_test.json"
        if cache_path.is_file():
            caches[family] = cache_path
        else:
            record["missing"].append(f"KR-{family}: no AudioCaps test cache ({cache_path})")
    k0_rules: list[Optional[dict]] = []
    rules = {f: [] for f in FAMILIES}
    bands = {f: [] for f in FAMILIES}
    for s in seeds:
        arms: dict[tuple, dict] = {}
        k0_confirmed = None
        if k0_tuned is not None:
            k0_folder = runs / f"{K0_RUN}_s{s}" / f"style_prior_audiocaps{tag}"
            record["k0_folders"][s] = str(k0_folder)
            found, k0_confirmed = k0_arms(k0_folder, k0_tuned)
            for key, arm in found.items():
                arms[(None, key)] = arm
        confirmed = {}
        for family, run in FAMILIES.items():
            if family not in picks:
                continue
            base = runs / f"{run}_s{s}" / "style_prior_audiocaps"
            found, confirmed[family] = kr_arms(Path(f"{base}_{TARGET}{tag}"), Path(f"{base}_{SOURCE}{tag}"),
                                               picks[family][1], family)
            for key, arm in found.items():
                arms[(family, key)] = arm
        if not arms:
            record["missing"].append(f"seed {s}: nothing decoded")
            continue
        first = next(iter(arms.values()))
        order = list(first["preds"])
        references = {c: list(first["preds"][c]["references"]) for c in order}
        for family, cache_path in caches.items():
            arms[(family, "F")] = copied(cache_path, references)
        align(arms, order, references)
        n = len(order)
        draws = np.random.default_rng([seed, int(s)]).multinomial(n, np.full(n, 1.0 / n), size=resamples) / n
        result = {"n_clips": n, "arms": {}, "comparisons": [], "copy": {}, "own_reference": {}, "rules": {}}
        shown = [(None, "A"), (None, "At"), (None, "B")] + [(f, x) for f in FAMILIES for x in ("C", "D", "Dt", "E", "F")]
        for family, key in (fk for fk in shown if fk in arms):
            arm = arms[(family, key)]
            name = key if family is None else f"{key}:{family}"
            result["arms"][name] = {"label": ARM_LABELS[key] + ("" if family is None else f" (KR-{family})"),
                                    "words": float(arm["words"].mean()),
                                    "scores": {m: float(v.mean()) for m, v in arm["scores"].items()}}
        if k0_tuned is not None:
            rule = rule_of(k0_confirmed, arms.get((None, "B")), arms.get((None, "At")), k0_path, K0_RULE, "ac-confirm")
            k0_rules.append(rule)
            result["rules"]["K0"] = rule
            if rule is None:
                record["missing"].append(f"seed {s}: no confirm.json for K0 (submit.sh ac-confirm)")
        for family in FAMILIES:
            for name, fa, a, fb, b, asks in COMPARISONS:
                if fa is None and fb is None and family != next(iter(FAMILIES)):
                    continue                # K0's own comparison, once
                left = arms.get((family if fa else None, a))
                right = arms.get((family if fb else None, b))
                got = compare(left, right, draws)
                if got:
                    result["comparisons"].append({"name": name, "family": family if (fa or fb) else "K0",
                                                  "asks": asks, "metrics": got})
            if family in caches and any((family, x) in arms for x in ("D", "Dt", "E")):
                cache = arms[(family, "F")]["cache"]
                if datastore is None:
                    _, captions = retrieve.datastore(ac_train_csv, "audiocaps")
                    datastore = {norm(c) for c in captions}
                result["copy"][family] = {x: copy_rates(arms[(family, x)], cache, k, datastore)
                                          for x in ("D", "Dt", "E") if (family, x) in arms}
                result["own_reference"][family] = own_reference_rate(cache, references, 4)
            if family in picks:
                rule = rule_of(confirmed.get(family), arms.get((family, "E")), arms.get((family, "Dt")),
                               picks[family][0], KR_RULE, "ac-confirm with RETRIEVER and DATASTORE=ac")
                rules[family].append(rule)
                result["rules"][f"KR-{family}"] = rule
                if rule is None:
                    record["missing"].append(f"seed {s}: no confirm.json for KR-{family} (submit.sh ac-confirm)")
                versus = next((c for c in result["comparisons"] if c["name"] == "B - D'" and c["family"] == family), None)
                bands[family].append(versus["metrics"]["cider"] if versus else None)
        record["per_seed"][s] = result
    record["k0"] = {"verdict": verdict(k0_rules, K0_RULE) if len(k0_rules) == len(seeds) else None,
                    "picks": str(k0_path) if k0_tuned is not None else None}
    record["families"] = {f: {"verdict": verdict(rules[f], KR_RULE) if len(rules[f]) == len(seeds) else None,
                              "second_question": band(bands[f]) if len(bands[f]) == len(seeds) else None,
                              "picks": str(picks[f][0]) if f in picks else None}
                          for f in FAMILIES}
    record["published"] = [{"system": name, "cider": value} for name, value in PUBLISHED]
    return record


def table(record: dict) -> str:
    lines = ["Stage 4 report: Clotho-trained captioners on AudioCaps test "
             f"({record['variant']}, seeds {', '.join(record['seeds'])})",
             f"95% intervals: paired bootstrap over clips, {record['resamples']} resamples, shared within a seed", "",
             f"K0-clotho (stage 2's rule, B - A'): {record['k0']['verdict'] or 'not read yet'}"]
    for family, v in record["families"].items():
        lines.append(f"KR-{family} (stage 3's rule, E - D'): {v['verdict'] or 'not read yet'}; fusion alone against "
                     f"retrieval alone: {v['second_question'] or 'not read yet'}")
    lines.append("")
    for s, result in record["per_seed"].items():
        metrics = [m for m in METRIC_NAMES if any(m in a["scores"] for a in result["arms"].values())]
        width = max(len(a["label"]) for a in result["arms"].values())
        lines += [f"=== seed {s}: {result['n_clips']} clips",
                  f"{'arm':{width}s}  " + " ".join(f"{METRIC_NAMES[m]:>9s}" for m in metrics) + f" {'words':>6s}"]
        for a in result["arms"].values():
            lines.append(f"{a['label']:{width}s}  " + " ".join(
                f"{a['scores'][m]:9.3f}" if m in a["scores"] else f"{'':>9s}" for m in metrics) + f" {a['words']:6.2f}")
        for who, rule in result["rules"].items():
            if rule is None:
                continue
            pair = "B - A'" if who == "K0" else "E - D'"
            fense_part = (f"; FENSE {signed(rule['fense_change'])} {bracket(rule['fense_interval'])}"
                          f"{' (a fall)' if rule.get('fense_falls') else ''}" if "fense_change" in rule else "")
            lines.append(f"the rule, {who} (as confirm.json applied it): {pair} {signed(rule['gain'])} "
                         f"{bracket(rule['interval'])} CIDEr" + fense_part)
        lines += ["", "comparisons (CIDEr; other metrics where every arm is scored)"]
        name_width = max([len(c["name"]) + len(c["family"]) + 4 for c in result["comparisons"]] or [10])
        for c in result["comparisons"]:
            label = f"{c['name']} [{c['family']}]"
            parts = [f"{METRIC_NAMES[m]} {signed(v['difference'])} {bracket(v['interval'])}"
                     for m, v in c["metrics"].items()]
            lines.append(f"  {label:{name_width}s} " + "; ".join(parts) + f"   ({c['asks']})")
        if result["copy"]:
            lines += ["", f"copy rates: captions equal to one of the {record['k']} captions in the prompt / to any "
                          "caption of the datastore (normalised)"]
            for family, rates in result["copy"].items():
                lines.append(f"  KR-{family}: " + "; ".join(
                    f"{ARM_LABELS[x][:2].strip()} {100 * r['in_prompt']:.1f}% / {100 * r['in_datastore']:.1f}%"
                    for x, r in rates.items()))
            lines.append("  own reference among the 4 retrieved captions (expected 0): " + "; ".join(
                f"KR-{f} {100 * r:.1f}%" for f, r in result["own_reference"].items()))
        lines.append("")
    means = {}
    for result in record["per_seed"].values():
        for name, arm in result["arms"].items():
            means.setdefault(name, []).append(arm["scores"]["cider"])
    if means:
        lines.append("mean CIDEr over the seeds here, against the published numbers (other encoders, decoders "
                     "and datastores: orientation only)")
        for name in sorted(means):
            lines.append(f"  {name:10s} {np.mean(means[name]):.3f}  (seeds: {len(means[name])})")
        lines += [f"  {p['system']}: {p['cider']:.3f}" for p in record["published"]]
    if record["missing"]:
        lines += ["", "not there yet:", *(f"  {m}" for m in record["missing"])]
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Stage 4's report: Clotho-trained captioners on AudioCaps test.")
    p.add_argument("--tag", default="", help="OUT_TAG of the AudioCaps folders, if they have one")
    p.add_argument("--scratch", default=os.environ.get("SCRATCH_RECAP", str(Path.home() / "scratch" / "recap")))
    p.add_argument("--style_dir", default=None, help="Where the picks are [<scratch>/style_prior]")
    p.add_argument("--ac_train_csv", default="data/paper_split/train.csv", help="ds-ac, for the copy rates")
    p.add_argument("--variant", default="first10")
    p.add_argument("--seeds", nargs="+", default=["42", "1"])
    p.add_argument("--k", type=int, default=3, help="Captions in the prompt (the KR runs' K)")
    p.add_argument("--resamples", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="Where report.txt and .json go [<style_dir>/stage4_report_<variant>]")
    args = p.parse_args(argv)
    if args.resamples < 100:
        raise SystemExit(f"--resamples must be 100 or more for a 95% interval (got {args.resamples})")
    if any(not s.isdigit() for s in args.seeds):
        raise SystemExit(f"--seeds are whole numbers (got {args.seeds})")
    record = analyse(args.scratch, args.seeds, args.variant, args.tag, args.style_dir, args.ac_train_csv, args.k,
                     args.resamples, args.seed)
    text = table(record)
    print(text, end="", flush=True)
    out = Path(args.out) if args.out else (Path(args.style_dir) if args.style_dir else Path(args.scratch) / "style_prior") \
        / f"stage4_report_{args.variant}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.txt").write_text(text)
    (out / "report.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
