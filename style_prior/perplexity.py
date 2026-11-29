"""How well each style LM fits the reference captions of each evaluation set.

    python -m style_prior.perplexity --lm <lms>/short <lms>/long <lms>/all \
        --csv val:data/paper_split/val.csv test:data/paper_split/test.csv \
        --output <dir>/perplexity.json

This is the first check of the pilot, before any decoding. The style-prior
idea needs the evaluation sets to differ in style in a way the LMs can see:
the short-style LM should fit one set better than the long-style LM does,
and the long-style LM the other. The table says whether that happens.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from model.device import best_device
from style_prior.lm_utils import encode, load_style_lm, perplexity, token_nll


def read_references(csv_path: str) -> list[str]:
    df = pd.read_csv(csv_path)
    if "caption" not in df.columns:
        raise SystemExit(f"{csv_path} has no 'caption' column")
    captions = [str(c).strip() for c in df["caption"].dropna()]
    return [c for c in captions if c]


def crossing(table: dict[str, dict[str, float]], sets: list[str]) -> str:
    """For each pair of LMs, the difference of their losses on each of two
    sets, and what it says.

    The pilot needs one LM to be relatively better on the first set and the
    other on the second. They cross when each is better outright on one set.
    """
    lms = list(table)
    if len(sets) != 2 or len(lms) < 2:
        return ""
    lines = []
    for i, a in enumerate(lms):
        for b in lms[i + 1:]:
            gap = [table[a][s] - table[b][s] for s in sets]        # below zero: a fits that set better
            if gap[0] * gap[1] < 0:
                first, second = (a, b) if gap[0] < 0 else (b, a)
                verdict = f"They cross: {first} fits {sets[0]} better, {second} fits {sets[1]} better."
            else:
                verdict = f"No crossing: {a if gap[0] < 0 else b} fits both sets better."
            move = gap[1] - gap[0]                                 # above zero: a is relatively better on the first set
            where, other = (sets[0], sets[1]) if move > 0 else (sets[1], sets[0])
            lines.append(f"{a} minus {b}: {gap[0]:+.3f} on {sets[0]}, {gap[1]:+.3f} on {sets[1]}. {verdict} "
                         f"Relative to {b}, {a} is {abs(move):.3f} better on {where} than on {other}.")
    return "\n".join(lines)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Perplexity of reference captions under style LMs.")
    p.add_argument("--lm", nargs="+", required=True, help="Style LM folders")
    p.add_argument("--csv", nargs="+", required=True, help="name:path of caption CSVs")
    p.add_argument("--output", default=None, help="Optional JSON file for the table")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    device = torch.device(args.device) if args.device else best_device()
    sets = {}
    for spec in args.csv:
        name, _, path = spec.partition(":")
        if not path:
            raise SystemExit(f"--csv takes name:path (got {spec!r})")
        sets[name] = read_references(path)

    table: dict[str, dict[str, float]] = {}
    for lm_dir in args.lm:
        model, tokenizer, info = load_style_lm(lm_dir, device)
        name = Path(lm_dir.rstrip("/")).name
        if name in table:
            raise SystemExit(f"two style LMs are both named {name}")
        table[name] = {}
        for set_name, captions in sets.items():
            examples = encode(tokenizer, captions, info["start_token_id"], info.get("max_length", 128))
            table[name][set_name] = token_nll(model, examples, tokenizer.pad_token_id, device, args.batch_size)
        del model

    names = list(sets)
    print("loss per caption token (perplexity); lower fits better")
    print(f"{'style LM':16s}" + "".join(f"{n:>22s}" for n in names))
    for lm, row in table.items():
        print(f"{lm:16s}" + "".join(f"{row[n]:12.4f} ({perplexity(row[n]):7.1f})" for n in names))
    verdict = crossing(table, names)
    if verdict:
        print(verdict)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps({"loss": table, "n_captions": {n: len(c) for n, c in sets.items()},
                                                 "verdict": verdict}, indent=2) + "\n")


if __name__ == "__main__":
    main()
