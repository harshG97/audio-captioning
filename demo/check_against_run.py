"""Does the demo's path from an audio file give what the runs were trained
and evaluated on?

    python -m demo.check_against_run --run <run> [<run> ...] \
        --audio_dir <AudioCaps wav folder> --beats_checkpoint <BEATs .pt>

For a sample of test clips, starting from the wav file and using only the
demo's code path, it compares three things with what is stored:

  features   against the run's feature file (audiocaps_test.hdf5)
  labels     against the run's labels_test.json
  captions   against the run's own captions: preds_test.json at length
             penalty 0, and decode/preds_test_lp<p>.json for other penalties

A small difference in how audio is read or pooled would still give plausible
captions, only worse ones. This check is what would catch it.

The run's folders come from its settings.txt (style_prior.run_settings), never
from FEAT_DIR in the shell. Exit status 0 only if every comparison passes.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from demo.audio import AudioError, load_audio, windows
from demo.models import Beats, Captioner
from model.device import best_device
from style_prior import run_settings

MIN_SAME = 0.95             # share of clips that must agree, as in the decode job
FEATURE_TOLERANCE = 1e-3    # relative difference of a clip's features that still counts as the same
PROBABILITY_TOLERANCE = 2e-3


def read_encoder(feat_dir: str) -> tuple[str, int]:
    """(checkpoint file name, pool) the features were made with, from encoder.txt."""
    path = Path(feat_dir, "encoder.txt")
    if not path.is_file():
        raise SystemExit(f"{feat_dir} has no encoder.txt: not a BEATs features folder made by the beats-features job")
    words = path.read_text().split()
    if len(words) < 3 or words[0] != "beats" or not words[2].startswith("pool="):
        raise SystemExit(f"cannot read {path}: {path.read_text().strip()!r}")
    if any(w.startswith("layers=") for w in words):
        raise SystemExit(f"{feat_dir} holds several BEATs layers; the demo makes single-layer features only")
    return words[1], int(words[2][5:])


def own_captions(run_dir: str, split: str, penalty: str) -> Path:
    """Where the run's captions at this length penalty are stored."""
    if float(penalty) == 0:
        return Path(run_dir, f"preds_{split}.json")
    return Path(run_dir, "decode", f"preds_{split}_lp{penalty}.json")


def relative_difference(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return float("inf")
    return float(np.linalg.norm(a.astype(np.float64) - b) / max(np.linalg.norm(b.astype(np.float64)), 1e-12))


def same_labels(got: list, stored: list) -> bool:
    """Same names in the same order, probabilities equal up to rounding."""
    n = min(len(got), len(stored))
    return n > 0 and all(g[0] == s[0] and abs(g[1] - s[1]) <= PROBABILITY_TOLERANCE
                         for g, s in zip(got[:n], stored[:n]))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Check the demo's audio-to-caption path against finished runs.")
    p.add_argument("--run", nargs="+", required=True, help="Finished run folders")
    p.add_argument("--audio_dir", required=True, help="Folder of the AudioCaps wav files (<clip id>.wav)")
    p.add_argument("--beats_checkpoint", required=True, help="The BEATs .pt the features were made with")
    p.add_argument("--split", default="test")
    p.add_argument("--n", type=int, default=50, help="Clips to sample (default 50)")
    p.add_argument("--clips", nargs="*", default=[], help="Clip ids to include whatever the sample is")
    p.add_argument("--penalties", nargs="*", default=["0", "1"],
                   help="Length penalties to compare captions at (default 0 1)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--scratch", default=os.environ.get("SCRATCH_RECAP"))
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    device = torch.device(args.device) if args.device else best_device()
    inputs = [run_settings.resolve(run, scratch=args.scratch) for run in args.run]
    feat_dirs = {i.feat_dir for i in inputs}
    if len(feat_dirs) != 1:
        raise SystemExit(f"the runs were trained on different features ({sorted(feat_dirs)}); check them one at a time")
    feat_dir = feat_dirs.pop()
    recorded, pool = read_encoder(feat_dir)
    if os.path.basename(args.beats_checkpoint) != recorded:
        raise SystemExit(f"{feat_dir} was made with {recorded}, not {os.path.basename(args.beats_checkpoint)}")
    for i in inputs:
        if i.k > 0:
            raise SystemExit(f"{i.run_dir} was trained with retrieval (K={i.k}); the demo handles K=0 runs only")

    # Which clips: a fixed random sample of those with audio, plus the ones asked for.
    own = {i.run_dir: json.loads(own_captions(i.run_dir, args.split, "0").read_text()) for i in inputs}
    ids = sorted(set.intersection(*(set(o) for o in own.values())))
    with_audio = [c for c in ids if os.path.isfile(os.path.join(args.audio_dir, f"{c}.wav"))]
    missing = [c for c in args.clips if c not in with_audio]
    if missing:
        raise SystemExit(f"no audio or no stored caption for: {', '.join(missing)}")
    if not with_audio:
        raise SystemExit(f"none of the {len(ids)} {args.split} clips has a wav file in {args.audio_dir}")
    rest = [c for c in with_audio if c not in args.clips]
    chosen = list(args.clips) + random.Random(args.seed).sample(rest, min(max(args.n - len(args.clips), 0), len(rest)))
    print(f"features: {feat_dir} ({recorded}, pool={pool})")
    print(f"clips: {len(chosen)} of the {len(with_audio)} {args.split} clips with audio in {args.audio_dir}")

    beats = Beats(args.beats_checkpoint, device, pool=pool)
    feats, labels = {}, {}
    for clip in chosen:
        try:
            waveform, _ = load_audio(os.path.join(args.audio_dir, f"{clip}.wav"))
            first = windows(waveform)[0]            # the batch job keeps the first 10 s
        except AudioError as error:
            raise SystemExit(f"{clip}: {error}")
        feats[clip] = beats.features([first.samples])[0]
        labels[clip] = beats.labels(feats[clip])

    failed = []
    def report(what: str, same: int, total: int, extra: str = "") -> None:
        ok = same >= MIN_SAME * total
        if not ok:
            failed.append(what)
        print(f"{'ok  ' if ok else 'FAIL'}  {what}: {same} of {total} clips the same{extra}")

    with h5py.File(inputs[0].features(args.split), "r") as h5f:
        diffs = {c: relative_difference(feats[c], h5f[c][()]) for c in chosen}
    report("features", sum(d <= FEATURE_TOLERANCE for d in diffs.values()), len(chosen),
           f" (largest relative difference {max(diffs.values()):.1e})")

    label_files = sorted({i.labels_file(args.split) for i in inputs if i.labels})
    if not label_files:
        print("note: none of the runs was trained with sound labels, so no stored labels to compare")
    for path in label_files:
        stored = json.loads(Path(path).read_text())
        report(f"labels ({path})", sum(same_labels(labels[c], stored.get(c, [])) for c in chosen), len(chosen))

    for i in inputs:
        captioner = Captioner(i.run_dir, device)
        name = Path(i.run_dir).name
        for penalty in args.penalties:
            path = own_captions(i.run_dir, args.split, penalty)
            if not path.is_file():
                print(f"note: {path} not found, so penalty {penalty} cannot be checked for {name}")
                continue
            stored = json.loads(path.read_text())
            began = time.time()
            got = {c: captioner.caption(feats[c], labels[c], float(penalty))["prediction"] for c in chosen}
            per_window = (time.time() - began) / len(chosen)
            differ = [c for c in chosen if got[c] != stored[c]["prediction"]]
            report(f"captions, {name}, penalty {penalty}", len(chosen) - len(differ), len(chosen),
                   f" ({per_window:.2f} s per window on {device.type})")
            for c in differ[:3]:
                print(f"        {c}\n          run:  {stored[c]['prediction']}\n          demo: {got[c]}")
        del captioner
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if failed:
        raise SystemExit("FAILED: " + "; ".join(failed) + ". The demo's path does not match the runs.")
    print("PASSED: from the audio file, the demo's path gives the runs' own features, labels and captions.")


if __name__ == "__main__":
    main()
