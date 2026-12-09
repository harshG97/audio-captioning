"""Decode an EnCLAP checkpoint (base or large) on the other dataset, in the `audio` environment.

    python -m style_prior.enclap_decode --checkpoint audiocaps --checkpoint_dir <ckpt> --enclap_dir <their repo> \
        --features <enclap features> --home_check <ckpt>/repro --dataset clotho \
        --sets evaluation:<clotho test.csv>:test --output_dir <ckpt>/style_prior_clotho \
        [--target_lm <lms>/clotho --prior none lm --prior_lm <lms>/audiocaps --a .. --b .. --push .. --eos_bias ..]

The model and its decoding are theirs (style_prior.enclap_model); the inputs
are the EnCodec codes and CLAP embeddings style_prior.enclap_features made with
their preprocessing. Results go where decode.py would write them, in its
format, so tune.py, confirm.py, fense.py, aac and summarize.py read them
unchanged:

    inputs.txt              what the results were made with
    home_check.json         the home check passed (home_check_diff.json: the clips that differ, if any)
    base/preds_<set>.json, metrics_<set>.json      plain decoding
    length/..._eos<bias>    the length control
    mask/..._alpha<alpha>   the plausibility limit on its own
    <target LM>/<prior>/..._a<a>_b<b>[_eos<push>]   the fusion (lms.json: the LMs)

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
  3. the length control (--eos_bias), then, with --target_lm, the mask on its
     own and the fusion grid, as decode.py runs them. The style LMs are
     style_prior.enclap_lm's, in EnCLAP's layout: they see [2, 0] and then
     what EnCLAP generated (LMScorer(lm, [2, 0], 2)); a GPT-2 LM is refused.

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
from style_prior.decode import PRIORS, differing, fusion_grid, guard_folder, guard_lms, lm_record, parse_sets, \
    score, write_json
from style_prior.enclap_features import DATASETS, SIZES, default_checksums, expected_sha256, read_record, sha256
from style_prior.enclap_features import label as model_label
from style_prior.enclap_lm import PREFIX, check_compatible, read_info
from style_prior.enclap_model import EOS, GENERATION, WEIGHTS, EnClap
from style_prior.fusion import (EosBiasLogitsProcessor, LMScorer, PlausibleOnlyLogitsProcessor,
                                PriorSwapLogitsProcessor)
from style_prior.summarize import fmt, fusion_stem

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


def read_gate(home: Path, name: str, weights_sha: str, expected_sha: str, features: Path) -> dict:
    """The gate must have passed for this checkpoint, these weights and these features."""
    path = home / "gate.json"
    if not path.is_file():
        raise SystemExit(f"no {path}: run the reproduction gate (submit.sh enclap-repro) first")
    gate = json.loads(path.read_text())
    if gate.get("checkpoint") != name:
        raise SystemExit(f"{path} is the gate of {gate.get('checkpoint')}, not of {name}")
    if gate.get("passed") is not True:
        raise SystemExit(f"{path}: the gate failed (CIDEr {gate.get('ours')} against {gate.get('published')}); "
                         "nothing is decoded with this checkpoint until the cause is found")
    if weights_sha != expected_sha or gate.get("weights_sha256") != weights_sha:
        raise SystemExit(f"the weights are not the ones the gate passed with (sha256 {weights_sha})")
    if gate.get("features_made_with") != read_record(features / "features.txt"):
        raise SystemExit(f"{features} holds other features than the gate was run with")
    return gate


def home_check(model: EnClap, home: Path, checkpoint: str, features: Path, out: Path, name: str) -> None:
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
    write_json(marker, {"checkpoint": name, "clips": len(ids), "differ": differ,
                        "allowed": MAX_DIFFERENT, "test_csv": str(home / "test_ours.csv")})


def inputs_record(name: str, record: dict, features: Path, dataset: str, home: Path,
                  sets: list[tuple[str, str, str]]) -> str:
    made = read_record(features / "features.txt")
    lines = [f"MODEL={name}", f"WEIGHTS_SHA256={record['weights_sha256']}",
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
    p = argparse.ArgumentParser(description="Decode an EnCLAP checkpoint on the other dataset.")
    p.add_argument("--checkpoint", required=True, choices=DATASETS, help="the dataset the checkpoint was trained on")
    p.add_argument("--size", default="base", choices=SIZES)
    p.add_argument("--checkpoint_dir", required=True)
    p.add_argument("--checksums", default=None, help="sha256 lines of the downloads, for large "
                                                     "[<checkpoint_dir>/../../../checksums.txt]")
    p.add_argument("--enclap_dir", required=True, help="their repository")
    p.add_argument("--features", required=True, type=Path, help="made by style_prior.enclap_features")
    p.add_argument("--home_check", required=True, type=Path, help="the checkpoint's repro folder (gate.json, "
                                                                     "test_ours.csv, captions.csv)")
    p.add_argument("--dataset", required=True, choices=DATASETS, help="the dataset of --sets: the other one")
    p.add_argument("--sets", nargs="+", required=True, help="name:csv:split of each set to decode")
    p.add_argument("--train_csv", default=None, help="the checkpoint's training captions, for the copy rate "
                                                     "[<enclap_dir>/csv/<checkpoint>/train.csv]")
    p.add_argument("--output_dir", required=True, type=Path)
    p.add_argument("--target_lm", nargs="*", default=[], help="Style LM folders of style_prior.enclap_lm (the "
                                                               "style wanted: the other dataset's)")
    p.add_argument("--prior", nargs="*", default=["none"], choices=[x for x in PRIORS if x != "zero"],
                   help="Source prior: none, or lm (the LM given as --prior_lm)")
    p.add_argument("--prior_lm", default=None, help="The LM of the checkpoint's own training captions")
    p.add_argument("--a", type=float, nargs="*", default=[0.3], help="Weights of the source prior")
    p.add_argument("--b", type=float, nargs="*", default=[0.3, 0.6], help="Weights of the target LM")
    p.add_argument("--alpha", type=float, default=0.1,
                   help="A token can be chosen only when EnCLAP gives it at least this share of its top token's "
                        "probability")
    p.add_argument("--eos_bias", type=float, nargs="*", default=[], help="Length control: values added to the "
                                                                          "log-probability of ending the caption")
    p.add_argument("--push", type=float, nargs="*", default=[0.0],
                   help="Length push inside the fusion (0: none)")
    p.add_argument("--spice", action="store_true", help="Also compute SPICE (slow)")
    p.add_argument("--no_score", action="store_true", help="Write captions only")
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    priors = list(dict.fromkeys(args.prior))
    if any(x < 0 for x in args.a + args.b):
        raise SystemExit("--a and --b are 0 or more")
    if "lm" in priors and args.target_lm and not args.prior_lm:
        raise SystemExit("--prior lm needs --prior_lm")
    if args.target_lm and not (args.b and priors and args.push):
        raise SystemExit("--target_lm needs at least one --b, --prior and --push")
    if not 0.0 < args.alpha <= 1.0:
        raise SystemExit("--alpha is above 0 and at most 1")
    pushes = sorted(set(args.push), key=lambda x: (x != 0, -x))      # no push first, then the weakest
    names = [Path(d.rstrip("/")).name for d in args.target_lm]
    reserved = {"base", "length", "mask"}
    if len(set(names)) != len(names) or reserved & set(names):
        raise SystemExit(f"target LM folders need distinct names other than {sorted(reserved)} (got {names})")
    if args.dataset == args.checkpoint:
        raise SystemExit(f"--dataset is the other dataset; the {args.checkpoint} checkpoint on its own dataset is "
                         "what the gate and the home check decode")
    sets = parse_sets(args.sets)
    train_csv = args.train_csv or os.path.join(args.enclap_dir, "csv", args.checkpoint, "train.csv")
    weights = Path(args.checkpoint_dir, WEIGHTS)
    for f in [weights, args.features / "features.txt", train_csv, *(csv for _, csv, _ in sets)]:
        if not os.path.isfile(f):
            raise SystemExit(f"missing {f}")
    name = model_label(args.checkpoint, args.size)
    checksums = args.checksums or default_checksums(args.checkpoint_dir)
    weights_sha = sha256(weights)
    gate = read_gate(args.home_check, name, weights_sha, expected_sha256(args.checkpoint, args.size, checksums),
                     args.features)
    for _, csv, split in sets:
        require_features(args.features, args.dataset, split, clips_of(csv, args.dataset))
    print(f"checkpoint: {name} ({args.checkpoint_dir}); gate passed, CIDEr {gate['ours']}")
    print(f"features: {args.features}  dataset: {args.dataset}  results: {args.output_dir}")

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = EnClap(args.checkpoint_dir, args.enclap_dir, device)
    lm_dirs = [*args.target_lm, *([args.prior_lm] if "lm" in priors and args.target_lm else [])]
    for lm_dir in lm_dirs:       # every LM is checked before the first caption is decoded
        check_compatible(lm_dir, read_info(lm_dir), model.tokenizer)
    # The style wanted is the other dataset's; the prior is the LM of the checkpoint's own training captions.
    for lm_dir in args.target_lm:
        if read_info(lm_dir).get("set") != args.dataset:
            raise SystemExit(f"the target LM {lm_dir} learned the '{read_info(lm_dir).get('set')}' captions, not "
                             f"{args.dataset}'s")
    if "lm" in priors and args.target_lm and read_info(args.prior_lm).get("set") != args.checkpoint:
        raise SystemExit(f"the prior LM {args.prior_lm} learned the '{read_info(args.prior_lm).get('set')}' captions, "
                         f"not those of the {args.checkpoint} checkpoint")
    record = {"weights_sha256": weights_sha, "enclap_commit": model.commit}
    out = args.output_dir
    guard_folder(out, inputs_record(name, record, args.features, args.dataset, args.home_check, sets))

    home_check(model, args.home_check, args.checkpoint, args.features, out, name)

    def run_config(folder: Path, stem: str, label: str, make_processor=None) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for name, csv, split in sets:
            suffix = f"_{stem}" if stem else ""
            preds_path, metrics_path = folder / f"preds_{name}{suffix}.json", folder / f"metrics_{name}{suffix}.json"
            if (metrics_path if not args.no_score else preds_path).is_file():
                print(f"=== skip {label} / {name} (done)")
                continue
            if not preds_path.is_file():
                print(f"=== {label} / {name}  {time.strftime('%T')}", flush=True)
                began = time.time()
                preds = decode_set(model, args.features, args.dataset, csv, split, make_processor)
                took = time.time() - began
                print(f"    {len(preds)} clips in {took:.0f} s ({took / len(preds):.2f} s per clip)", flush=True)
                write_json(preds_path, preds)
            if not args.no_score:
                score(preds_path, metrics_path, train_csv, args.spice)

    # 2. Plain decoding.
    run_config(out / "base", "", "base")

    # 3. The length control.
    for bias in sorted(set(args.eos_bias)):
        if bias != 0:
            run_config(out / "length", f"eos{fmt(bias)}", f"length control, eos bias {fmt(bias)}",
                       lambda bias=bias: EosBiasLogitsProcessor(EOS, bias))
    if not args.target_lm:
        print(f"=== all done (no target LM given)  {time.strftime('%c')}")
        return

    # 4. The plausibility limit on its own.
    run_config(out / "mask", f"alpha{fmt(args.alpha)}", f"allowed tokens only, alpha {fmt(args.alpha)}",
               lambda: PlausibleOnlyLogitsProcessor(args.alpha, EOS))

    # 5. The fusion.
    from style_prior.lm_utils import load_style_lm
    prior_lm = prior_info = None
    if "lm" in priors:
        prior_lm, _, prior_info = load_style_lm(args.prior_lm, model.device)
    for lm_dir, lm_name in zip(args.target_lm, names):
        target_lm, _, target_info = load_style_lm(lm_dir, model.device)
        for prior in priors:
            folder = out / lm_name / prior
            record = {"target_lm": lm_record(lm_dir, target_info), "prior": prior, "alpha": args.alpha}
            if prior == "lm":
                record["prior_lm"] = lm_record(args.prior_lm, prior_info)
            pairs = fusion_grid(prior, args.a, args.b)
            if not pairs:
                print(f"note: nothing to decode for {lm_name} / {prior} with a={args.a} b={args.b}")
                continue
            guard_lms(folder, record)
            for push, (a, b) in ((push, pair) for push in pushes for pair in pairs):    # without a push first
                def make(a=a, b=b, push=push, prior=prior, target_lm=target_lm):
                    source = LMScorer(prior_lm, PREFIX, len(PREFIX)) if prior == "lm" else None
                    target = LMScorer(target_lm, PREFIX, len(PREFIX)) if b > 0 else None
                    return PriorSwapLogitsProcessor(EOS, target=target, prior=source, a=a, b=b, alpha=args.alpha,
                                                    eos_bias=push)
                run_config(folder, fusion_stem(a, b, push),
                           f"{lm_name} / prior {prior} / a={fmt(a)} b={fmt(b)}" + (f" push={fmt(push)}" if push else ""),
                           make)
        del target_lm
    print(f"=== all done  {time.strftime('%c')}")


if __name__ == "__main__":
    main()
