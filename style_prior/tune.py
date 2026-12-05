"""Pick the fusion setting on a validation set, before the evaluation set is decoded with it.

    python -m style_prior.tune <results folder> [<results folder> ...] --output tuned.json

Each folder is what style_prior.decode wrote for one run on the validation
set (for Clotho: <run>/style_prior_clotho_<variant>_val), one folder per
training seed. Every folder has to hold the same settings. Nothing is decoded
or scored here: the CIDEr of each setting is read from its metrics file.

A setting's score is its CIDEr averaged over the folders. The picks:

    tuned      the best fusion setting (target LM, prior, a, b, length push)
    no_push    the best one without a length push
    no_prior   the best one with nothing subtracted (prior "none")
    untuned    the setting that was fixed before any tuning (--untuned), if it was decoded
    length     the best point of the length control, plain decoding included:
               the baseline gets the same tuning as the fusion

They are written to --output, and that file is what the confirming job reads
(submit.sh clotho-confirm). It is not replaced by other picks unless --force
is given: once the evaluation set has been decoded with a pick, choosing
again is no longer choosing on validation.

    python -m style_prior.tune --show tuned.json      the picks, one per line, for the job
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

from style_prior.summarize import PRIOR_ORDER, fmt, fusion_setting, result, set_names, settings

PICKS = ("tuned", "no_push", "no_prior", "untuned")
PICK_LABELS = {"tuned": "tuned", "no_push": "best without a push", "no_prior": "best without a prior",
               "untuned": "fixed before tuning"}


def set_line(out: Path, name: str) -> str:
    return next(line for line in (out / "inputs.txt").read_text().splitlines() if line.startswith(f"SET_{name}="))


def retrieval_of(out: Path) -> dict:
    """The retriever and datastore a results folder was decoded with ({} for runs without retrieval)."""
    found = {}
    for line in (out / "inputs.txt").read_text().splitlines():
        key, _, value = line.partition("=")
        if key in ("RETRIEVER", "DATASTORE"):
            found[key.lower()] = value
    return found


def dataset_of(out: Path) -> str:
    """The dataset a results folder was decoded on, when it is not the run's own ('' when it is)."""
    for line in (out / "inputs.txt").read_text().splitlines():
        key, _, value = line.partition("=")
        if key == "DATASET":
            return value
    return ""


def read_folder(out: Path, name: str) -> dict:
    """{(kind, folder relative to the results, stem): {"label", "cider", "words"}} for one results folder."""
    found = {}
    for kind, label, folder, stem in settings(out.parent, out):
        if kind == "penalty":           # the decode job's own results, not part of this grid
            continue
        r = result(folder, name, stem)
        if r:
            found[kind, str(folder.relative_to(out)), stem] = {"label": label, "cider": r["cider"], "words": r["words"]}
    return found


def describe(prior: str, a: float, b: float, push: float) -> str:
    return f"prior {prior}, a={fmt(a)} b={fmt(b)}" + (f" push={fmt(push)}" if push else "")


def choose(folders: list[str], set_name: Optional[str] = None, target: Optional[str] = None,
           untuned: tuple[str, float, float] = ("lm", 0.3, 0.3), incomplete_ok: bool = False) -> dict:
    outs = [Path(f.rstrip("/")) for f in folders]
    if len({o.resolve() for o in outs}) != len(outs):
        raise SystemExit("the same results folder is given twice")
    for out in outs:
        if not (out / "inputs.txt").is_file():
            raise SystemExit(f"{out} holds no style_prior results (no inputs.txt)")
    names = set_names(outs[0])
    if set_name is None:
        if len(names) != 1:
            raise SystemExit(f"{outs[0]} holds {len(names)} evaluation sets ({', '.join(names)}): name one with --set")
        set_name = names[0]
    for out in outs:
        if set_name not in set_names(out):
            raise SystemExit(f"{out} has no evaluation set '{set_name}'")
    spec = set_line(outs[0], set_name)
    for out in outs[1:]:
        if set_line(out, set_name) != spec:
            raise SystemExit(f"'{set_name}' is not the same set in every folder:\n  {outs[0]}: {spec}\n"
                             f"  {out}: {set_line(out, set_name)}")
    # One pick per family: runs with retrieval are tuned with the runs of their own retriever and datastore.
    family = retrieval_of(outs[0])
    for out in outs[1:]:
        if retrieval_of(out) != family:
            raise SystemExit(f"the folders were not decoded with the same retriever and datastore:\n"
                             f"  {outs[0]}: {family or 'no retrieval'}\n  {out}: {retrieval_of(out) or 'no retrieval'}")

    dataset = dataset_of(outs[0])
    for out in outs[1:]:
        if dataset_of(out) != dataset:
            raise SystemExit(f"the folders were decoded on different datasets: {outs[0]}: {dataset or 'its own'}, "
                             f"{out}: {dataset_of(out) or 'its own'}")

    per_folder = [read_folder(out, set_name) for out in outs]
    keys = list(dict.fromkeys(k for found in per_folder for k in found))
    missing = [(k, [str(o) for o, found in zip(outs, per_folder) if k not in found]) for k in keys]
    missing = [(k, where) for k, where in missing if where]
    notes = []
    if missing:
        lines = [f"  {next(f[k]['label'] for f in per_folder if k in f)}: not in {', '.join(where)}"
                 for k, where in missing[:10]]
        text = (f"{len(missing)} settings are not decoded for '{set_name}' in every folder:\n" + "\n".join(lines)
                + ("\n  ..." if len(missing) > 10 else ""))
        if not incomplete_ok:
            raise SystemExit(text + "\nRun the tuning job again for those runs (it decodes only what is missing), "
                                    "or pass --incomplete_ok to choose among the settings every folder has.")
        notes.append(text.splitlines()[0] + " They were left out.")
    complete = [k for k in keys if all(k in found for found in per_folder)]

    def entry(key) -> dict:
        ciders = [found[key]["cider"] for found in per_folder]
        return {"label": per_folder[0][key]["label"], "cider": ciders, "mean_cider": sum(ciders) / len(ciders),
                "mean_words": sum(found[key]["words"] for found in per_folder) / len(per_folder)}

    if ("base", "base", "") not in complete:
        raise SystemExit(f"plain decoding of '{set_name}' is not in every folder")
    plain = entry(("base", "base", ""))

    control = [{"eos_bias": 0.0, **plain}]
    for key in complete:
        if key[0] == "length":
            control.append({"eos_bias": float(key[2][3:]), **entry(key)})
    length = min(control, key=lambda c: (-c["mean_cider"], abs(c["eos_bias"])))

    fusion = []
    for key in complete:
        if key[0] == "fusion":
            fusion.append({**fusion_setting(Path(key[1]), key[2]), **entry(key)})
    targets = sorted({f["target"] for f in fusion})
    if not targets:
        raise SystemExit(f"no fusion setting is decoded for '{set_name}' in every folder: nothing to choose from")
    if target is None:
        if len(targets) > 1:
            raise SystemExit(f"the folders hold several target LMs ({', '.join(targets)}): name one with --target")
        target = targets[0]
    fusion = [f for f in fusion if f["target"] == target]
    if not fusion:
        raise SystemExit(f"no setting with target LM '{target}' (found: {', '.join(targets)})")

    def best(candidates: list[dict]) -> Optional[dict]:
        """Highest mean CIDEr; on a tie the weaker push, then the smaller weights."""
        order = lambda f: (-f["mean_cider"], abs(f["push"]), f["b"], f["a"],
                           PRIOR_ORDER.index(f["prior"]) if f["prior"] in PRIOR_ORDER else 9)
        return min(candidates, key=order) if candidates else None

    picks = {"tuned": best(fusion), "no_push": best([f for f in fusion if f["push"] == 0]),
             "no_prior": best([f for f in fusion if f["prior"] == "none"]),
             "untuned": next((f for f in fusion if (f["prior"], f["a"], f["b"], f["push"]) == (*untuned, 0.0)), None)}
    for name in ("no_push", "no_prior", "untuned"):
        if picks[name] is None:
            what = {"no_push": "no setting without a length push", "no_prior": "no setting with prior 'none'",
                    "untuned": f"the setting fixed before tuning ({describe(*untuned, 0.0)}) is not"}[name]
            notes.append(f"{what} in the grid, so there is no '{name}' pick")
    picks = {name: pick for name, pick in picks.items() if pick is not None}

    grid = {"prior": sorted({f["prior"] for f in fusion}, key=lambda x: PRIOR_ORDER.index(x) if x in PRIOR_ORDER else 9),
            "a": sorted({f["a"] for f in fusion if f["prior"] != "none"}), "b": sorted({f["b"] for f in fusion}),
            "push": sorted({f["push"] for f in fusion}), "eos_bias": sorted(c["eos_bias"] for c in control)}
    tuned = picks["tuned"]
    again = "add values beyond it and run the tuning job again (it decodes only what is new) before confirming"
    if len(grid["b"]) > 1 and tuned["b"] == grid["b"][-1]:
        notes.append(f"the tuned b ({fmt(tuned['b'])}) is the largest tried: {again}")
    if tuned["prior"] != "none" and len(grid["a"]) > 1 and tuned["a"] == grid["a"][-1]:
        notes.append(f"the tuned a ({fmt(tuned['a'])}) is the largest tried: {again}")
    below = "add smaller values and run the tuning job again (it decodes only what is new) before confirming"
    if len(grid["b"]) > 1 and tuned["b"] == grid["b"][0]:
        notes.append(f"the tuned b ({fmt(tuned['b'])}) is the smallest tried: {below}")
    if tuned["prior"] != "none" and len(grid["a"]) > 1 and tuned["a"] == grid["a"][0]:
        notes.append(f"the tuned a ({fmt(tuned['a'])}) is the smallest tried: {below}")
    if len(grid["push"]) > 1 and tuned["push"] in (grid["push"][0], grid["push"][-1]) and tuned["push"] != 0:
        notes.append(f"the tuned push ({fmt(tuned['push'])}) is the strongest tried: {again}")
    if len(grid["eos_bias"]) > 1 and length["eos_bias"] in (grid["eos_bias"][0], grid["eos_bias"][-1]) \
            and length["eos_bias"] != 0:
        notes.append(f"the length control's best point (eos {fmt(length['eos_bias'])}) is the strongest tried: {again}")
    alone = [best([{**f, "mean_cider": f["cider"][i]} for f in fusion]) for i in range(len(outs))]
    if any((f["prior"], f["a"], f["b"], f["push"]) != (tuned["prior"], tuned["a"], tuned["b"], tuned["push"])
           for f in alone):
        notes.append("on its own, each folder would pick: " + "; ".join(
            f"{out.parent.name}: {describe(f['prior'], f['a'], f['b'], f['push'])}" for out, f in zip(outs, alone)))

    return {"made": time.strftime("%Y-%m-%d %H:%M:%S"), "set": set_name, "set_spec": spec.split("=", 1)[1],
            "folders": [str(o) for o in outs], "target": target, "chosen_by": "CIDEr averaged over the folders",
            "picks": picks, "length": length, "plain": plain, "grid": grid, "notes": notes,
            "ranking": sorted(fusion, key=lambda f: -f["mean_cider"]), **({"retrieval": family} if family else {}),
            **({"dataset": dataset} if dataset else {})}


def same_picks(a: dict, b: dict) -> bool:
    key = lambda f: (f["prior"], f["a"], f["b"], f["push"])
    return (a.get("target") == b.get("target") and a.get("set_spec") == b.get("set_spec")
            and {n: key(f) for n, f in a["picks"].items()} == {n: key(f) for n, f in b["picks"].items()}
            and a["length"]["eos_bias"] == b["length"]["eos_bias"])


def table(record: dict, top: int = 12) -> str:
    n = len(record["folders"])
    lines = [f"set: {record['set']} ({record['set_spec']})", f"target LM: {record['target']}",
             "chosen by: " + record["chosen_by"]]
    lines += [f"  run {i + 1}: {folder}" for i, folder in enumerate(record["folders"])]
    marks = {}
    for name, pick in record["picks"].items():
        marks.setdefault((pick["prior"], pick["a"], pick["b"], pick["push"]), []).append(PICK_LABELS[name])
    shown = record["ranking"][:top] + [f for f in record["ranking"][top:]
                                       if (f["prior"], f["a"], f["b"], f["push"]) in marks]
    rows = [("plain decoding", record["plain"], "")]
    rows += [(f["label"], f, ", ".join(marks.get((f["prior"], f["a"], f["b"], f["push"]), []))) for f in shown]
    width = max(len(label) for label, _, _ in rows)
    head = f"{'setting':{width}s}  " + " ".join(f"{f'run {i + 1}':>6s}" for i in range(n)) + f" {'mean':>6s} {'words':>6s}"
    lines += ["", f"fusion settings, best first ({len(record['ranking'])} decoded; the top {min(top, len(shown))} "
                  "and the picks are shown)", head]
    for label, f, mark in rows:
        lines.append(f"{label:{width}s}  " + " ".join(f"{c:6.3f}" for c in f["cider"])
                     + f" {f['mean_cider']:6.3f} {f['mean_words']:6.2f}" + (f"  <- {mark}" if mark else ""))
    length = record["length"]
    what = "plain decoding" if length["eos_bias"] == 0 else f"eos {length['eos_bias']:+g}"
    lines += ["", f"length control, best point: {what}  " + " ".join(f"{c:.3f}" for c in length["cider"])
              + f"  mean {length['mean_cider']:.3f}  {length['mean_words']:.2f} words"]
    tuned = record["picks"]["tuned"]
    lines.append(f"tuned fusion minus tuned length control, on {record['set']}: "
                 f"{tuned['mean_cider'] - length['mean_cider']:+.3f}")
    lines += [f"note: {note}" for note in record["notes"]]
    return "\n".join(lines) + "\n"


def show(path: str) -> str:
    """The picks for the confirming job: 'fusion <target> <prior> <a> <b> <push>'
    once per distinct setting, and 'length <eos bias>'."""
    record = json.loads(Path(path).read_text())
    seen = dict.fromkeys((f["prior"], f["a"], f["b"], f["push"]) for f in record["picks"].values())
    lines = [f"fusion {record['target']} {prior} {fmt(a)} {fmt(b)} {fmt(push)}" for prior, a, b, push in seen]
    return "\n".join(lines + [f"length {fmt(record['length']['eos_bias'])}"]) + "\n"


def parse_untuned(text: str) -> tuple[str, float, float]:
    parts = text.split(":")
    try:
        prior, a, b = parts[0], float(parts[1]), float(parts[2])
    except (IndexError, ValueError):
        raise SystemExit(f"--untuned takes prior:a:b, e.g. lm:0.3:0.3 (got {text!r})")
    if len(parts) != 3 or prior not in PRIOR_ORDER:
        raise SystemExit(f"--untuned takes prior:a:b, e.g. lm:0.3:0.3 (got {text!r})")
    return prior, (0.0 if prior == "none" else a), b


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Pick the fusion setting on a validation set.")
    p.add_argument("folders", nargs="*", help="Results folders of style_prior.decode on the validation set, one per run")
    p.add_argument("--output", default=None, help="Where the picks are written (tuned.json)")
    p.add_argument("--set", default=None, help="The evaluation set to choose on, if the folders hold several")
    p.add_argument("--target", default=None, help="The target LM, if the folders hold several")
    p.add_argument("--untuned", default="lm:0.3:0.3", metavar="PRIOR:A:B",
                   help="The setting that was fixed before tuning, to keep next to the tuned one")
    p.add_argument("--incomplete_ok", action="store_true",
                   help="Choose among the settings every folder has, when some are missing")
    p.add_argument("--force", action="store_true", help="Replace an --output file that holds other picks")
    p.add_argument("--top", type=int, default=12, help="How many settings the table lists")
    p.add_argument("--show", default=None, metavar="TUNED_JSON", help="Print the picks of a file, one per line")
    args = p.parse_args(argv)
    if args.show:
        if args.folders:
            raise SystemExit("--show takes the file alone")
        print(show(args.show), end="")
        return
    if not args.folders:
        raise SystemExit("give the results folders of the validation set, one per run")
    record = choose(args.folders, args.set, args.target, parse_untuned(args.untuned), args.incomplete_ok)
    print(table(record, args.top), end="")
    if not args.output:
        print("not written: no --output given", file=sys.stderr)
        return
    path = Path(args.output)
    if path.is_file() and not args.force:
        before = json.loads(path.read_text())
        if not same_picks(before, record):
            raise SystemExit(f"{path} holds other picks (made {before.get('made')}). If the evaluation set was "
                             "decoded with them, choosing again is no longer choosing on validation. "
                             "Pass --force to replace it anyway.")
        print(f"{path} already holds these picks (made {before.get('made')}); left as it is")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.replace(path)
    print(f"written: {path}")


if __name__ == "__main__":
    main()
