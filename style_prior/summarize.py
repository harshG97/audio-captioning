"""One table per run from the results of style_prior.decode.

    python -m style_prior.summarize ~/scratch/recap/runs/<run> [more runs]

For every decoded setting and evaluation set: CIDEr, its change against plain
decoding, mean caption length, and the share of captions with "followed by".

"vs length" is the question the pilot turns on. A style LM also changes how
long the captions are, and length alone moves CIDEr on AudioCaps. The length
control (decode --eos_bias) changes length with no language model, so its
results give CIDEr as a function of caption length. "vs length" is a
setting's CIDEr minus what the length control scores at the same mean
length (read off a straight line between the two nearest control points). Above
zero: the style LM does something length alone does not. It is left empty
where the setting's length is outside what the control covered.

A fusion row with "push" is the language models together with a length push
(decode --push); its "vs length" is read the same way.

"allowed tokens only" is the second control: the fusion's limit on which
tokens can be chosen, with no language model. A fusion row should be read
against it as well, since the limit alone changes what beam search returns.

Also shown, when the run has them: the length-penalty results of the decode
job (<run>/decode/), for reference.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Optional

NUMBER = r"-?\d+(?:\.\d+)?(?:e-?\d+)?"
FUSION_STEM = rf"a{NUMBER}_b{NUMBER}(?:_eos{NUMBER})?"      # decode.fusion_stem
PRIOR_ORDER = ("none", "zero", "lm")


def fmt(x: float) -> str:
    """A number as it appears in file names: 0.3 -> '0.3', 1.0 -> '1', -2.0 -> '-2'."""
    return f"{x:g}"


def fusion_stem(a: float, b: float, push: float = 0.0) -> str:
    """The name of one fusion setting in its files. Without a length push it
    is the name the pilot's results already have."""
    return f"a{fmt(a)}_b{fmt(b)}" + (f"_eos{fmt(push)}" if push else "")


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def followed_by_rate(preds_path: Path) -> Optional[float]:
    if not preds_path.is_file():
        return None
    preds = load(preds_path)
    return sum("followed by" in str(v["prediction"]) for v in preds.values()) / max(1, len(preds))


def result(folder: Path, name: str, stem: str) -> Optional[dict]:
    """CIDEr, mean words and "followed by" share of one setting on one set."""
    suffix = f"_{stem}" if stem else ""
    metrics_path = folder / f"metrics_{name}{suffix}.json"
    if not metrics_path.is_file():
        return None
    m = load(metrics_path)
    return {"cider": m["CIDEr"], "words": m["mean_words"],
            "followed_by": followed_by_rate(folder / f"preds_{name}{suffix}.json")}


def stems(folder: Path, pattern: str) -> list[str]:
    """Setting names found in a folder's metrics files, e.g. 'a0.3_b0.6'."""
    found = set()
    for path in folder.glob("metrics_*.json"):
        match = re.fullmatch(rf"metrics_.+?_({pattern})\.json", path.name)
        if match:
            found.add(match.group(1))
    return sorted(found, key=lambda s: [float(x) for x in re.findall(NUMBER, s)])


def set_names(out: Path) -> list[str]:
    """Evaluation sets, in the order inputs.txt lists them."""
    names = [line[4:].split("=", 1)[0] for line in (out / "inputs.txt").read_text().splitlines()
             if line.startswith("SET_")]
    if not names:
        raise SystemExit(f"{out}/inputs.txt lists no evaluation sets")
    return names


def at_same_length(control: list[tuple[float, float]], words: float) -> Optional[float]:
    """CIDEr of the length control at `words` mean words, on a straight line
    between the two nearest control points; None outside their range."""
    points = sorted(set(control))
    if len(points) < 2 or not points[0][0] <= words <= points[-1][0]:
        return None
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= words <= x1:
            return y0 if x1 == x0 else y0 + (y1 - y0) * (words - x0) / (x1 - x0)
    return None


def settings(run: Path, out: Path) -> list[tuple[str, str, Path, str]]:
    """Every setting the results folder holds, in table order, as
    (kind, label, folder, stem). A setting's files are
    <folder>/preds_<set>[_<stem>].json and metrics_<set>[_<stem>].json."""
    found = [("base", "plain decoding", out / "base", "")]
    for stem in stems(out / "length", rf"eos{NUMBER}"):
        found.append(("length", f"length control, eos {float(stem[3:]):+g}", out / "length", stem))
    for stem in stems(out / "mask", rf"alpha{NUMBER}"):
        found.append(("mask", f"allowed tokens only, alpha={stem[5:]}", out / "mask", stem))
    for lm_dir in sorted(d for d in out.iterdir() if d.is_dir() and d.name not in ("base", "length", "mask")):
        for prior_dir in sorted((d for d in lm_dir.iterdir() if d.is_dir()),
                                key=lambda d: (PRIOR_ORDER.index(d.name) if d.name in PRIOR_ORDER else 9, d.name)):
            for stem in stems(prior_dir, FUSION_STEM):
                a, b, *push = re.findall(NUMBER, stem)
                label = f"{lm_dir.name} LM, prior {prior_dir.name}, a={a} b={b}" + (f" push={push[0]}" if push else "")
                found.append(("fusion", label, prior_dir, stem))
    if (run / "decode").is_dir():
        for stem in stems(run / "decode", rf"lp{NUMBER}"):
            found.append(("penalty", f"length penalty {stem[2:]} (decode job)", run / "decode", stem))
    return found


def fusion_setting(folder: Path, stem: str) -> dict:
    """What a fusion setting's folder and file name say it is: the target LM,
    the prior, the two weights and the length push (0: none)."""
    a, b, *push = (float(x) for x in re.findall(NUMBER, stem))
    return {"target": folder.parent.name, "prior": folder.name, "a": a, "b": b, "push": push[0] if push else 0.0}


def table(run_dir: str, output_dir: Optional[str] = None) -> str:
    run = Path(run_dir.rstrip("/"))
    out = Path(output_dir) if output_dir else run / "style_prior"
    if not (out / "inputs.txt").is_file():
        raise SystemExit(f"{out} holds no style_prior results (no inputs.txt)")
    sets = set_names(out)

    rows: list[tuple[str, str, dict]] = []      # (kind, label, {set: result})
    for kind, label, folder, stem in settings(run, out):
        results = {name: result(folder, name, stem) for name in sets}
        if any(results.values()):
            rows.append((kind, label, results))

    base = next((r for kind, _, r in rows if kind == "base"), {})
    control = {name: [(r[name]["words"], r[name]["cider"]) for kind, _, r in rows
                      if kind in ("base", "length") and r.get(name)] for name in sets}

    width = max([len(label) for _, label, _ in rows] + [8])
    lines = [run.name, " " * width + "".join(f" | {name:^37s}" for name in sets),
             f"{'setting':{width}s}" + "".join(
                 f" | {'CIDEr':>6s} {'change':>7s} {'words':>6s} {'f.by':>5s} {'vs length':>9s}" for _ in sets)]
    for kind, label, results in rows:
        line = f"{label:{width}s}"
        for name in sets:
            r = results.get(name)
            if not r:
                line += " | " + " " * 37
                continue
            b = base.get(name)
            change = f"{r['cider'] - b['cider']:+7.3f}" if b and kind != "base" else " " * 7
            fb = f"{r['followed_by']:5.0%}" if r["followed_by"] is not None else " " * 5
            same = at_same_length(control[name], r["words"]) if kind in ("mask", "fusion", "penalty") else None
            versus = f"{r['cider'] - same:+9.3f}" if same is not None else " " * 9
            line += f" | {r['cider']:6.3f} {change} {r['words']:6.2f} {fb} {versus}"
        lines.append(line)
    if not any(kind == "length" for kind, _, _ in rows):
        lines.append("no length control decoded (decode --eos_bias), so 'vs length' is empty")
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Tables of style_prior.decode results.")
    p.add_argument("runs", nargs="+", help="Finished run folders")
    p.add_argument("--output_dir", default=None,
                   help="Results folder, if decode was given one (only with a single run)")
    p.add_argument("--no_write", action="store_true", help="Print only; do not write summary.txt")
    args = p.parse_args(argv)
    if args.output_dir and len(args.runs) > 1:
        raise SystemExit("--output_dir goes with a single run")
    for i, run in enumerate(args.runs):
        text = table(run, args.output_dir)
        print(("\n" if i else "") + text, end="")
        if not args.no_write:
            out = Path(args.output_dir) if args.output_dir else Path(run.rstrip("/"), "style_prior")
            (out / "summary.txt").write_text(text)


if __name__ == "__main__":
    main()
