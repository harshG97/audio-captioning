"""Stage 3's report: the two retrieval families side by side, on Clotho evaluation.

    python -m style_prior.stage3_report --k0_tag a100

Reads what the jobs decoded and scored; decodes nothing. Arms, per seed (see
the stage 3 plan):

    A  K0 (no retrieval), plain decoding            <K0 run>/style_prior_clotho_<V><_k0_tag>
    B  K0, stage 2's tuned fusion                     the same folder, picks clotho_tuned_<V>.json
    C  KR, AudioCaps captions in the prompt, plain   <KR run>/style_prior_clotho_<V>_ds-ac
    D  KR, Clotho captions in the prompt, plain      <KR run>/style_prior_clotho_<V>_ds-clotho
    D' the same, with its tuned length control       the same folder, picks clotho_tuned_<V>_kr-<family>.json
    E  the same, with its tuned fusion               the same folder
    F  no captioner: the top retrieved Clotho caption, copied

The rule (E minus D' on both seeds) is read from each run's confirm.json, the
record the confirming job wrote with stage 3's bars; the report checks that it
was made with this family's picks and those bars, and that its gain is the
difference of the captions here. Family verdicts, fixed in the plan:

    stacks      on both seeds: at least +0.02 CIDEr, interval clear of zero,
                and FENSE not falling against D'
    redundant   under +0.01 on both seeds, or both intervals include zero
    more seeds  anything else

and the reading of the two together (KR-drcap is the headline). Next to it:
B minus D' with the bands fixed in the plan (+-0.02), D minus C, C minus A,
E and D against F, KR-drcap minus KR-laion for C, D, D' and E, the copy rates
(captions equal, after normalising, to one of the K captions in the prompt, or
to any caption of the datastore), how often a clip's own reference is among
its retrieved captions (expected 0), and the published numbers.

Every difference has a 95% interval from a paired bootstrap over clips, as in
confirm.py; within a seed all comparisons share one set of draws.

Writes report.txt and report.json into --out. Neither holds any caption.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Optional

import numpy as np

from style_prior import aac_check, by_style, fense, retrieve
from style_prior.by_style import SAME_CIDER, interval, signed
from style_prior.confirm import METRIC_NAMES, ROUNDING, bracket, paired
from style_prior.summarize import fmt, fusion_stem, load, set_names
from style_prior.tune import retrieval_of, set_line

FAMILIES = {"laion": "a_paper_k3_beats-medium-official", "drcap": "a_paper_k3_beats-medium-drcap"}
K0_RUN = "c_paper_k0_beats-medium"
GO, STOP = 0.02, 0.01           # the rule's bars, fixed in the plan
BAND = 0.02                     # the second question's reading bands
PUBLISHED = (                   # AudioCaps to Clotho, Clotho evaluation, CIDEr
    ("RECAP, Clotho training captions retrieved (LAION-CLAP, trained on Clotho)", 0.332),
    ("RECAP, large datastore", 0.331),
    ("DRCap, its own CLAP (AudioCaps and Clotho filtered out), large datastore", 0.333),
    ("DRCap with LAION-CLAP", 0.248),
)
ARM_LABELS = {"A": "A  K0, plain", "B": "B  K0, tuned fusion", "C": "C  KR, AudioCaps captions, plain",
              "D": "D  KR, Clotho captions, plain", "Dt": "D' KR, Clotho captions, tuned length control",
              "E": "E  KR, Clotho captions, tuned fusion", "F": "F  copy the top Clotho caption"}


def norm(text: str) -> str:
    """Lower case, punctuation dropped, single spaces: what counts as the same caption."""
    return " ".join(re.sub(r"[^\w\s]", " ", str(text).lower()).split())


def family_of(retriever: Optional[str]) -> Optional[str]:
    if retriever == retrieve.LAION_MODEL:
        return "laion"
    if retriever and retriever.startswith("drcap-clap"):
        return "drcap"
    return None


def scored(where: Path, set_name: str, stem: str) -> Optional[dict]:
    """One setting's captions and per-clip scores, or None if it is not decoded."""
    suffix = f"_{stem}" if stem else ""
    preds_path = where / f"preds_{set_name}{suffix}.json"
    if not preds_path.is_file():
        return None
    preds = load(preds_path)
    cider, words = by_style.clip_scores(preds)
    metrics_path = where / f"metrics_{set_name}{suffix}.json"
    if metrics_path.is_file():
        kept = load(metrics_path).get("CIDEr")
        if kept is not None and abs(cider.mean() - kept) > SAME_CIDER:
            raise SystemExit(f"{preds_path}: the per-clip CIDEr averages {cider.mean():.6f}, but "
                             f"{metrics_path.name} says {kept:.6f}; nothing is reported")
    scores = {"cider": cider}
    parts = fense.stored(where, set_name, stem, preds)
    if parts is not None:
        scores["fense"] = fense.fense_of(*parts)
    aac = aac_check.stored(where, set_name, stem, preds)
    if aac is not None:
        scores.update({m: aac[0][m] for m, _ in aac_check.EXTRA if m in aac[0]})
    return {"preds": preds, "scores": scores, "words": words, "path": str(preds_path)}


def evaluation_set(folder: Path) -> str:
    names = set_names(folder)
    if len(names) != 1:
        raise SystemExit(f"{folder} holds {len(names)} evaluation sets ({', '.join(names)}); the report reads one")
    if not set_line(folder, names[0]).rstrip().endswith(":test"):
        raise SystemExit(f"{folder}: '{names[0]}' is not Clotho evaluation ({set_line(folder, names[0])})")
    return names[0]


def picked(folder: Path, tuned: dict) -> tuple[tuple[Path, str], tuple[Path, str]]:
    """Where the tuned length control and the tuned fusion of a picks file are in a folder."""
    eos = float(tuned["length"]["eos_bias"])
    control = (folder / "base", "") if eos == 0 else (folder / "length", f"eos{fmt(eos)}")
    pick = tuned["picks"]["tuned"]
    fusion = (folder / tuned["target"] / pick["prior"], fusion_stem(pick["a"], pick["b"], pick["push"]))
    return control, fusion


def k0_arms(folder: Path, tuned: dict) -> dict:
    if not (folder / "inputs.txt").is_file():
        return {}
    if retrieval_of(folder):
        raise SystemExit(f"{folder} was decoded with retrieval; K0's arms are decoded without")
    if tuned.get("retrieval"):
        raise SystemExit(f"K0's picks were made with retrieval ({tuned['retrieval']})")
    name = evaluation_set(folder)
    _, (where, stem) = picked(folder, tuned)
    return {k: v for k, v in (("A", scored(folder / "base", name, "")), ("B", scored(where, name, stem))) if v}


def kr_arms(clotho: Path, ac: Path, tuned: dict, family: str) -> tuple[dict, Optional[dict]]:
    """C, D, D', E for one run, and its confirm.json."""
    arms, confirmed = {}, None
    if (clotho / "inputs.txt").is_file():
        found = retrieval_of(clotho)
        if found.get("datastore") != "ds-clotho" or family_of(found.get("retriever")) != family:
            raise SystemExit(f"{clotho} was decoded with {found or 'no retrieval'}, not KR-{family} with ds-clotho")
        if tuned.get("retrieval") != found:
            raise SystemExit(f"the KR-{family} picks were made on {tuned.get('retrieval')}, but {clotho} was decoded "
                             f"with {found}")
        name = evaluation_set(clotho)
        (cw, cs), (fw, fs) = picked(clotho, tuned)
        for key, where, stem in (("D", clotho / "base", ""), ("Dt", cw, cs), ("E", fw, fs)):
            got = scored(where, name, stem)
            if got:
                arms[key] = got
        if (clotho / "confirm.json").is_file():
            confirmed = load(clotho / "confirm.json")
    if (ac / "inputs.txt").is_file():
        found = retrieval_of(ac)
        if found.get("datastore") != "ds-ac" or family_of(found.get("retriever")) != family:
            raise SystemExit(f"{ac} was decoded with {found or 'no retrieval'}, not KR-{family} with ds-ac")
        got = scored(ac / "base", evaluation_set(ac), "")
        if got:
            arms["C"] = got
    return arms, confirmed


def copied(cache_path: Path, references: dict) -> dict:
    """Arm F: the top retrieved caption of every clip, scored like a decode."""
    cache = load(cache_path)
    lost = [c for c in references if c not in cache or not cache[c]]
    if lost:
        raise SystemExit(f"{len(lost)} clips have no retrieved caption in {cache_path}, e.g. {lost[0]}")
    preds = {c: {"prediction": cache[c][0], "references": references[c]} for c in references}
    cider, words = by_style.clip_scores(preds)
    return {"preds": preds, "scores": {"cider": cider}, "words": words, "path": str(cache_path), "cache": cache}


def align(arms: dict, order: list[str], references: dict) -> None:
    """Put every arm's per-clip arrays in one clip order; refuse other clips or references."""
    for key, arm in arms.items():
        preds = arm["preds"]
        if set(preds) != set(order) or any(list(preds[c]["references"]) != references[c] for c in order):
            raise SystemExit(f"{arm['path']} does not hold the clips and references of the other arms, so it "
                             "cannot be compared clip by clip")
        index = {c: i for i, c in enumerate(preds)}
        at = np.array([index[c] for c in order])
        arm["scores"] = {m: v[at] for m, v in arm["scores"].items()}
        arm["words"] = arm["words"][at]
        arm["preds"] = {c: preds[c] for c in order}


def copy_rates(arm: dict, cache: dict, k: int, datastore: set) -> dict:
    preds = arm["preds"]
    in_prompt = sum(norm(v["prediction"]) in {norm(c) for c in cache[c_id][:k]} for c_id, v in preds.items())
    anywhere = sum(norm(v["prediction"]) in datastore for v in preds.values())
    return {"in_prompt": in_prompt / len(preds), "in_datastore": anywhere / len(preds)}


def own_reference_rate(cache: dict, references: dict, depth: int) -> float:
    hits = sum(bool({norm(c) for c in cache[clip][:depth]} & {norm(r) for r in refs}) for clip, refs in references.items())
    return hits / len(references)


def rule_of(confirmed: Optional[dict], arms: dict, picks_path: Path) -> Optional[dict]:
    """The rule as the confirming job applied it, checked against the captions here."""
    if confirmed is None:
        return None
    if Path(confirmed.get("tuned", "")).resolve() != picks_path.resolve():
        raise SystemExit(f"{confirmed['folder']}/confirm.json was made with the picks in {confirmed.get('tuned')}, "
                         f"not {picks_path}")
    if (abs(confirmed.get("go", -1) - GO) > ROUNDING or abs(confirmed.get("stop", -1) - STOP) > ROUNDING
            or confirmed.get("fense_against") != "length"):
        raise SystemExit(f"{confirmed['folder']}/confirm.json applied go={confirmed.get('go')}, "
                         f"stop={confirmed.get('stop')}, FENSE against {confirmed.get('fense_against')}; stage 3's "
                         f"rule is go={GO}, stop={STOP}, FENSE against the tuned length control")
    rule = confirmed["rule"]
    if "E" in arms and "Dt" in arms:
        here = float(arms["E"]["scores"]["cider"].mean() - arms["Dt"]["scores"]["cider"].mean())
        if abs(here - rule["gain"]) > 1e-9:
            raise SystemExit(f"{confirmed['folder']}/confirm.json has a gain of {rule['gain']:.6f}, but the captions "
                             f"there give {here:.6f}: decoded again after confirming? Run clotho-confirm again")
    return rule


def family_verdict(rules: list[Optional[dict]]) -> Optional[str]:
    if not rules or any(r is None for r in rules):
        return None
    gains = [r["gain"] for r in rules]
    includes_zero = [r["interval"][0] <= 0 <= r["interval"][1] for r in rules]
    if all(r["gain"] >= GO - ROUNDING and r["interval"][0] > 0 for r in rules):
        if any("fense_falls" not in r for r in rules):
            return None                     # the rule needs FENSE too: score it first (clotho-fense)
        if not any(r["fense_falls"] for r in rules):
            return "stacks"
    if all(g < STOP - ROUNDING for g in gains) or all(includes_zero):
        return "redundant"
    return "more seeds"


def together(verdicts: dict) -> str:
    laion, drcap = verdicts.get("laion"), verdicts.get("drcap")
    if laion is None or drcap is None:
        return "not read yet: both families need their confirm on both seeds"
    if "more seeds" in (laion, drcap):
        waiting = [f"KR-{f}" for f, v in verdicts.items() if v == "more seeds"]
        return f"not decided: {', '.join(waiting)} needs the three more seeds the rule asks for"
    if laion == drcap == "stacks":
        return "the fusion is complementary to retrieval, whichever retriever"
    if laion == drcap == "redundant":
        return "the fusion is redundant once retrieval is in"
    stacking = "KR-drcap" if drcap == "stacks" else "KR-laion"
    return (f"the fusion adds to retrieval with {stacking} only: it depends on the retriever (look at what each "
            "retrieves: the copy rates and F)")


def band(results: list[Optional[dict]]) -> Optional[str]:
    if not results or any(r is None for r in results):
        return None
    if all(r["interval"][0] > -BAND for r in results):
        return f"the fusion alone is within {BAND:g} of retrieval"
    if all(r["interval"][1] < -BAND for r in results):
        return "retrieval is clearly better"
    return "reported as it is"


def compare(a: Optional[dict], b: Optional[dict], draws: np.ndarray) -> dict:
    if a is None or b is None:
        return {}
    return {m: paired(a["scores"][m], b["scores"][m], draws) for m in a["scores"] if m in b["scores"]}


COMPARISONS = (   # (name, family of a or None for K0, arm a, family of b, arm b, what it asks)
    ("E - D'", "{f}", "E", "{f}", "Dt", "the rule: does the fusion add to retrieval?"),
    ("B - D'", None, "B", "{f}", "Dt", "the fusion alone against retrieval alone"),
    ("D - C", "{f}", "D", "{f}", "C", "Clotho captions in the prompt instead of AudioCaps ones"),
    ("C - A", "{f}", "C", None, "A", "the retrieval captioner against K0, before Clotho captions enter"),
    ("E - F", "{f}", "E", "{f}", "F", "the tuned fusion against copying the top caption"),
    ("D' - F", "{f}", "Dt", "{f}", "F", "retrieval with a length control against copying"),
    ("D - F", "{f}", "D", "{f}", "F", "plain retrieval decoding against copying"),
)
ACROSS = ("C", "D", "Dt", "E", "F")     # KR-drcap minus KR-laion


def analyse(scratch: str, k0_tag: str, seeds: list[str], variant: str = "first10", kr_tag: str = "",
            style_dir: Optional[str] = None, clotho_data: Optional[str] = None, k: int = 3,
            resamples: int = 10000, seed: int = 0) -> dict:
    root = Path(scratch)
    runs, style = root / "runs", Path(style_dir) if style_dir else root / "style_prior"
    clotho_data = Path(clotho_data) if clotho_data else root / "clotho"
    k0_tag = f"_{k0_tag}" if k0_tag else ""
    kr_tag = f"_{kr_tag}" if kr_tag else ""
    k0_picks = style / f"clotho_tuned_{variant}.json"
    if not k0_picks.is_file():
        raise SystemExit(f"no {k0_picks}: stage 2's picks")
    k0_tuned = load(k0_picks)
    record = {"scratch": str(root), "variant": variant, "seeds": seeds, "k": k, "resamples": resamples,
              "seed": seed, "k0_folders": {}, "families": {}, "per_seed": {}, "missing": []}
    datastore = None
    caches, picks = {}, {}
    for family in FAMILIES:
        path = style / f"clotho_tuned_{variant}_kr-{family}.json"
        if path.is_file():
            picks[family] = (path, load(path))
        else:
            record["missing"].append(f"KR-{family}: no picks ({path})")
        cache_path = root / f"clotho_retrieval_{family}" / f"retrieved_top4_ds-clotho_test.json"
        if cache_path.is_file():
            caches[family] = cache_path
        else:
            record["missing"].append(f"KR-{family}: no Clotho evaluation cache ({cache_path})")
    rules = {f: [] for f in FAMILIES}
    bands = {f: [] for f in FAMILIES}
    for s in seeds:
        arms: dict[tuple, dict] = {}
        k0_folder = runs / f"{K0_RUN}_s{s}" / f"style_prior_clotho_{variant}{k0_tag}"
        record["k0_folders"][s] = str(k0_folder)
        for key, arm in k0_arms(k0_folder, k0_tuned).items():
            arms[(None, key)] = arm
        confirmed = {}
        for family, run in FAMILIES.items():
            if family not in picks:
                continue
            base = runs / f"{run}_s{s}" / f"style_prior_clotho_{variant}"
            found, confirmed[family] = kr_arms(Path(f"{base}_ds-clotho{kr_tag}"), Path(f"{base}_ds-ac{kr_tag}"),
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
        result = {"n_clips": n, "arms": {}, "comparisons": [], "copy": {}, "own_reference": {}}
        shown = [(None, "A"), (None, "B")] + [(f, x) for f in FAMILIES for x in ("C", "D", "Dt", "E", "F")]
        for family, key in (fk for fk in shown if fk in arms):
            arm = arms[(family, key)]
            name = f"{key}" if family is None else f"{key}:{family}"
            result["arms"][name] = {"label": ARM_LABELS[key] + ("" if family is None else f" (KR-{family})"),
                                    "words": float(arm["words"].mean()),
                                    "scores": {m: float(v.mean()) for m, v in arm["scores"].items()}}
        for family in FAMILIES:
            for name, fa, a, fb, b, asks in COMPARISONS:
                left = arms.get((family if fa else None, a))
                right = arms.get((family if fb else None, b))
                got = compare(left, right, draws)
                if got:
                    result["comparisons"].append({"name": name, "family": family, "asks": asks, "metrics": got})
            if family in caches and any((family, x) in arms for x in ("D", "Dt", "E")):
                cache = arms[(family, "F")]["cache"]
                if datastore is None:
                    _, captions = retrieve.datastore(str(clotho_data / "train.csv"), "clotho")
                    datastore = {norm(c) for c in captions}
                result["copy"][family] = {x: copy_rates(arms[(family, x)], cache, k, datastore)
                                          for x in ("D", "Dt", "E") if (family, x) in arms}
                result["own_reference"][family] = own_reference_rate(cache, references, 4)
            if family in picks:
                rule = rule_of(confirmed.get(family), {x: arms[(family, x)] for x in ("E", "Dt") if (family, x) in arms},
                               picks[family][0])
                rules[family].append(rule)
                if rule is None:
                    record["missing"].append(f"seed {s}: no confirm.json for KR-{family} (submit.sh clotho-confirm)")
                versus = next((c for c in result["comparisons"] if c["name"] == "B - D'" and c["family"] == family), None)
                bands[family].append(versus["metrics"]["cider"] if versus else None)
        for x in ACROSS:
            if ("drcap", x) in arms and ("laion", x) in arms:
                got = compare(arms[("drcap", x)], arms[("laion", x)], draws)
                result["comparisons"].append({"name": f"{x} drcap - laion".replace("Dt", "D'"), "family": "both",
                                              "asks": "what the retriever changes", "metrics": got})
        result["rules"] = {f: rules[f][-1] for f in FAMILIES if rules[f]}
        record["per_seed"][s] = result
    record["families"] = {f: {"verdict": family_verdict(rules[f]) if len(rules[f]) == len(seeds) else None,
                              "second_question": band(bands[f]) if len(bands[f]) == len(seeds) else None,
                              "picks": str(picks[f][0]) if f in picks else None}
                          for f in FAMILIES}
    record["together"] = together({f: v["verdict"] for f, v in record["families"].items()})
    record["published"] = [{"system": name, "cider": value} for name, value in PUBLISHED]
    return record


def table(record: dict) -> str:
    lines = ["Stage 3 report: AudioCaps-trained captioners on Clotho evaluation "
             f"({record['variant']}, seeds {', '.join(record['seeds'])})",
             f"95% intervals: paired bootstrap over clips, {record['resamples']} resamples, shared within a seed",
             f"K0 folders: {', '.join(record['k0_folders'].values())}", ""]
    for family, v in record["families"].items():
        lines.append(f"KR-{family}: rule {v['verdict'] or 'not read yet'}; fusion alone against retrieval alone: "
                     f"{v['second_question'] or 'not read yet'}")
    lines += [f"read together (KR-drcap is the headline): {record['together']}", ""]
    for s, result in record["per_seed"].items():
        metrics = [m for m in METRIC_NAMES if any(m in a["scores"] for a in result["arms"].values())]
        width = max(len(a["label"]) for a in result["arms"].values())
        lines += [f"=== seed {s}: {result['n_clips']} clips",
                  f"{'arm':{width}s}  " + " ".join(f"{METRIC_NAMES[m]:>9s}" for m in metrics) + f" {'words':>6s}"]
        for a in result["arms"].values():
            lines.append(f"{a['label']:{width}s}  " + " ".join(
                f"{a['scores'][m]:9.3f}" if m in a["scores"] else f"{'':>9s}" for m in metrics) + f" {a['words']:6.2f}")
        for family, rule in result["rules"].items():
            if rule is None:
                continue
            fense_part = (f"; FENSE {signed(rule['fense_change'])} {bracket(rule['fense_interval'])}"
                          f"{' (a fall)' if rule.get('fense_falls') else ''}" if "fense_change" in rule else "")
            lines.append(f"the rule, KR-{family} (as confirm.json applied it): E - D' {signed(rule['gain'])} "
                         f"{bracket(rule['interval'])} CIDEr" + fense_part)
        lines += ["", "comparisons (CIDEr; other metrics where every arm is scored)"]
        name_width = max([len(c["name"]) + len(c["family"]) + 4 for c in result["comparisons"]] or [10])
        for c in result["comparisons"]:
            tag = f"{c['name']} [{c['family']}]"
            parts = [f"{METRIC_NAMES[m]} {signed(v['difference'])} {bracket(v['interval'])}"
                     for m, v in c["metrics"].items()]
            lines.append(f"  {tag:{name_width}s} " + "; ".join(parts) + f"   ({c['asks']})")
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
    p = argparse.ArgumentParser(description="Stage 3's report: both retrieval families on Clotho evaluation.")
    p.add_argument("--k0_tag", required=True,
                   help="The tag of K0's evaluation folders (style_prior_clotho_<variant>_<tag>), the card they "
                        "were decoded on: a100, h200; '' for none")
    p.add_argument("--kr_tag", default="", help="OUT_TAG of the KR folders, if they have one")
    p.add_argument("--scratch", default=os.environ.get("SCRATCH_RECAP", str(Path.home() / "scratch" / "recap")))
    p.add_argument("--style_dir", default=None, help="Where the picks are [<scratch>/style_prior]")
    p.add_argument("--clotho_data", default=None, help="Clotho caption CSVs [<scratch>/clotho]")
    p.add_argument("--variant", default="first10")
    p.add_argument("--seeds", nargs="+", default=["42", "1"])
    p.add_argument("--k", type=int, default=3, help="Captions in the prompt (the runs' K)")
    p.add_argument("--resamples", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="Where report.txt and .json go [<style_dir>/stage3_report_<variant>]")
    args = p.parse_args(argv)
    if args.resamples < 100:
        raise SystemExit(f"--resamples must be 100 or more for a 95% interval (got {args.resamples})")
    if any(not s.isdigit() for s in args.seeds):
        raise SystemExit(f"--seeds are whole numbers (got {args.seeds})")
    record = analyse(args.scratch, args.k0_tag, args.seeds, args.variant, args.kr_tag, args.style_dir,
                     args.clotho_data, args.k, args.resamples, args.seed)
    text = table(record)
    print(text, end="", flush=True)
    out = Path(args.out) if args.out else (Path(args.style_dir) if args.style_dir else Path(args.scratch) / "style_prior") \
        / f"stage3_report_{args.variant}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.txt").write_text(text)
    (out / "report.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
