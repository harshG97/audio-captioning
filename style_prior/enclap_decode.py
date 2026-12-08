"""Decode an EnCLAP-base checkpoint on the other dataset, in the `audio` environment.

    python -m style_prior.enclap_decode --checkpoint audiocaps --checkpoint_dir <ckpt> --enclap_dir <their repo> \
        --features <enclap features> --home_check <ckpt>/repro --dataset clotho \
        --sets evaluation:<clotho test.csv>:test --output_dir <ckpt>/style_prior_clotho

The model and its decoding are theirs (style_prior.enclap_model); the inputs
are the EnCodec codes and CLAP embeddings style_prior.enclap_features made with
their preprocessing. Results go where decode.py would write them, in its
format, so tune.py, confirm.py, fense.py, aac and summarize.py read them
unchanged:

    inputs.txt              what the results were made with
    home_check.json         the home check passed (home_check_diff.json: the clips that differ, if any)
    base/preds_<set>.json, metrics_<set>.json      plain decoding

Order of work, each step skipped when its result is already there:
  0. the gate: <home_check>/gate.json must say this checkpoint passed its
     reproduction, with these weights and these features.
  1. the home check: their own test set (the gate's test_ours.csv) decoded
     plain here must give the captions their evaluate.py wrote there
     (captions.csv), on all but at most MAX_DIFFERENT of the clips. That
     checks the shim, the newer transformers and torch, and the loading at
     once. If it fails, nothing of the other dataset is decoded.
  2. base: plain decoding of --sets, which are the other dataset's (an
     EnCLAP checkpoint is decoded here on the dataset it was not trained on).

Captions are kept as their tokenizer writes them (casing and full stop
included): scoring tokenizes them as it does the references.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from data.access_id import build_access_id_column
from style_prior.decode import differing, guard_folder, parse_sets, score, write_json
from style_prior.enclap_features import DATASETS, SHA256, read_record, sha256
from style_prior.enclap_model import GENERATION, WEIGHTS, EnClap

MAX_DIFFERENT = 0.01        # share of clips whose caption may differ from their evaluate.py's (the plan's bar)


def features_of(features: Path, dataset: str, split: str, clip_id: str) -> tuple[np.ndarray, np.ndarray]:
    return (np.load(features / dataset / "encodec" / split / f"{clip_id}.npy"),
            np.load(features / dataset / "clap" / split / f"{clip_id}.npy"))


def clips_of(csv, dataset: str) -> dict[str, list[str]]:
    """{access id: references} of a caption CSV in the project's form (one row per caption), in its order."""
    df = build_access_id_column(pd.read_csv(csv), dataset)
    if "caption" not in df.columns:
        raise SystemExit(f"{csv} has no 'caption' column")
    references: dict[str, list[str]] = {}
    for clip_id, caption in zip(df["access_id"].astype(str), df["caption"].astype(str)):
        references.setdefault(clip_id, []).append(caption)
    if not references:
        raise SystemExit(f"{csv} lists no clips")
    return references


def require_features(features: Path, dataset: str, split: str, clip_ids) -> None:
    missing = [c for c in clip_ids if not all((features / dataset / kind / split / f"{c}.npy").is_file()
                                              for kind in ("encodec", "clap"))]
    if missing:
        raise SystemExit(f"{len(missing)} clips have no {dataset} {split} features in {features}, e.g. {missing[0]}: "
                         "run style_prior.enclap_features for them")


def read_gate(home: Path, checkpoint: str, weights_sha: str, features: Path) -> dict:
    """The gate must have passed for this checkpoint, these weights and these features."""
    path = home / "gate.json"
    if not path.is_file():
        raise SystemExit(f"no {path}: run the reproduction gate (submit.sh enclap-repro) first")
    gate = json.loads(path.read_text())
    if gate.get("checkpoint") != f"enclap-base-{checkpoint}":
        raise SystemExit(f"{path} is the gate of {gate.get('checkpoint')}, not of enclap-base-{checkpoint}")
    if gate.get("passed") is not True:
        raise SystemExit(f"{path}: the gate failed (CIDEr {gate.get('ours')} against {gate.get('published')}); "
                         "nothing is decoded with this checkpoint until the cause is found")
    if weights_sha != SHA256[checkpoint] or gate.get("weights_sha256") != weights_sha:
        raise SystemExit(f"the weights are not the ones the gate passed with (sha256 {weights_sha})")
    if gate.get("features_made_with") != read_record(features / "features.txt"):
        raise SystemExit(f"{features} holds other features than the gate was run with")
    return gate


def home_check(model: EnClap, home: Path, checkpoint: str, features: Path, out: Path) -> None:
    """Their test set, decoded plain here, against the captions their evaluate.py wrote."""
    marker = out / "home_check.json"
    if marker.is_file():
        print("=== skip the home check (done)")
        return
    rows = pd.read_csv(home / "test_ours.csv")
    theirs = pd.read_csv(home / "captions.csv", keep_default_na=False)
    if theirs["file_path"].astype(str).tolist() != rows["file_path"].astype(str).tolist():
        raise SystemExit(f"{home}/captions.csv does not hold one caption per clip of test_ours.csv")
    split = {p.split("/", 1)[0] for p in rows["file_path"].astype(str)}
    if len(split) != 1:
        raise SystemExit(f"{home}/test_ours.csv mixes splits {sorted(split)}")
    split = split.pop()
    ids = [Path(p).stem for p in rows["file_path"].astype(str)]
    require_features(features, checkpoint, split, ids)
    print(f"=== home check: their {len(ids)} {checkpoint} {split} clips, plain  {time.strftime('%T')}", flush=True)
    began = time.time()
    own, new = {}, {}
    for clip_id, caption in zip(ids, theirs["prediction"].astype(str)):
        ours, _, _ = model.generate(*features_of(features, checkpoint, split, clip_id))
        own[clip_id], new[clip_id] = {"prediction": caption}, {"prediction": ours}
    took = time.time() - began
    differ = differing(own, new)
    print(f"    {len(ids)} clips in {took:.0f} s; their captions reproduced for {len(ids) - differ} of {len(ids)}",
          flush=True)
    write_json(out / "home_check_diff.json",
               {k: {"theirs": own[k]["prediction"], "ours": new[k]["prediction"]}
                for k in own if own[k]["prediction"] != new[k]["prediction"]})
    if differ > MAX_DIFFERENT * len(ids):
        raise SystemExit(f"STOPPED: plain decoding here gives other captions than their evaluate.py for {differ} of "
                         f"{len(ids)} clips (allowed {MAX_DIFFERENT:.0%}); see {out}/home_check_diff.json. Nothing "
                         "of the other dataset was decoded.")
    write_json(marker, {"checkpoint": f"enclap-base-{checkpoint}", "clips": len(ids), "differ": differ,
                        "allowed": MAX_DIFFERENT, "test_csv": str(home / "test_ours.csv")})


def inputs_record(checkpoint: str, record: dict, features: Path, dataset: str, home: Path,
                  sets: list[tuple[str, str, str]]) -> str:
    made = read_record(features / "features.txt")
    lines = [f"MODEL=enclap-base-{checkpoint}", f"WEIGHTS_SHA256={record['weights_sha256']}",
             f"ENCLAP_COMMIT={record['enclap_commit']}", f"FEATURES={features}",
             "FEATURES_MADE_WITH=" + " ".join(f"{k}={v}" for k, v in sorted(made.items())),
             f"DATASET={dataset}", f"HOME_CHECK={home}"]
    lines += [f"SET_{name}={csv}:{split}" for name, csv, split in sets]
    lines.append("DECODING=" + ", ".join(f"{k} {v}" for k, v in GENERATION.items()))
    return "\n".join(lines) + "\n"


def decode_set(model: EnClap, features: Path, dataset: str, csv: str, split: str, make_processor=None) -> dict:
    """Captions for one set, in the format decode.py writes."""
    references = clips_of(csv, dataset)
    predictions = {}
    for clip_id, refs in references.items():
        processor = make_processor() if make_processor is not None else None
        caption, stop, _ = model.generate(*features_of(features, dataset, split, clip_id), processor)
        predictions[clip_id] = {"references": refs, "prediction": caption, "raw_prediction": caption,
                                "stop_reason": stop, "cut_by_postprocessing": False}
    return predictions


def main(argv: Optional[list[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Decode an EnCLAP-base checkpoint on the other dataset.")
    p.add_argument("--checkpoint", required=True, choices=DATASETS, help="the dataset the checkpoint was trained on")
    p.add_argument("--checkpoint_dir", required=True)
    p.add_argument("--enclap_dir", required=True, help="their repository")
    p.add_argument("--features", required=True, type=Path, help="made by style_prior.enclap_features")
    p.add_argument("--home_check", required=True, type=Path, help="the checkpoint's repro folder (gate.json, "
                                                                     "test_ours.csv, captions.csv)")
    p.add_argument("--dataset", required=True, choices=DATASETS, help="the dataset of --sets: the other one")
    p.add_argument("--sets", nargs="+", required=True, help="name:csv:split of each set to decode")
    p.add_argument("--train_csv", default=None, help="the checkpoint's training captions, for the copy rate "
                                                     "[<enclap_dir>/csv/<checkpoint>/train.csv]")
    p.add_argument("--output_dir", required=True, type=Path)
    p.add_argument("--spice", action="store_true", help="Also compute SPICE (slow)")
    p.add_argument("--no_score", action="store_true", help="Write captions only")
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    if args.dataset == args.checkpoint:
        raise SystemExit(f"--dataset is the other dataset; the {args.checkpoint} checkpoint on its own dataset is "
                         "what the gate and the home check decode")
    sets = parse_sets(args.sets)
    train_csv = args.train_csv or os.path.join(args.enclap_dir, "csv", args.checkpoint, "train.csv")
    weights = Path(args.checkpoint_dir, WEIGHTS)
    for f in [weights, args.features / "features.txt", train_csv, *(csv for _, csv, _ in sets)]:
        if not os.path.isfile(f):
            raise SystemExit(f"missing {f}")
    weights_sha = sha256(weights)
    gate = read_gate(args.home_check, args.checkpoint, weights_sha, args.features)
    for _, csv, split in sets:
        require_features(args.features, args.dataset, split, clips_of(csv, args.dataset))
    print(f"checkpoint: enclap-base-{args.checkpoint} ({args.checkpoint_dir}); gate passed, CIDEr {gate['ours']}")
    print(f"features: {args.features}  dataset: {args.dataset}  results: {args.output_dir}")

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = EnClap(args.checkpoint_dir, args.enclap_dir, device)
    record = {"weights_sha256": weights_sha, "enclap_commit": model.commit}
    out = args.output_dir
    guard_folder(out, inputs_record(args.checkpoint, record, args.features, args.dataset, args.home_check, sets))

    home_check(model, args.home_check, args.checkpoint, args.features, out)

    folder = out / "base"
    folder.mkdir(parents=True, exist_ok=True)
    for name, csv, split in sets:
        preds_path, metrics_path = folder / f"preds_{name}.json", folder / f"metrics_{name}.json"
        if (metrics_path if not args.no_score else preds_path).is_file():
            print(f"=== skip base / {name} (done)")
            continue
        if not preds_path.is_file():
            print(f"=== base / {name}  {time.strftime('%T')}", flush=True)
            began = time.time()
            preds = decode_set(model, args.features, args.dataset, csv, split)
            took = time.time() - began
            print(f"    {len(preds)} clips in {took:.0f} s ({took / len(preds):.2f} s per clip)", flush=True)
            write_json(preds_path, preds)
        if not args.no_score:
            score(preds_path, metrics_path, train_csv, args.spice)
    print(f"=== all done  {time.strftime('%c')}")


if __name__ == "__main__":
    main()
