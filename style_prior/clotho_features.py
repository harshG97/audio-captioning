"""BEATs features for another dataset's clips, as a finished run would see them.

    python -m style_prior.clotho_features --checkpoint <BEATs .pt> --like <the runs' features folder> \
        --audio_dir <clotho>/evaluation --captions_csv ~/scratch/recap/clotho/test.csv --split test \
        --variant windows --output_dir ~/scratch/recap/features_beats_clotho_windows \
        --check_audio_dir <audiocaps audio> --check_csv data/paper_split/test.csv --check_split test

The captioners were trained on AudioCaps clips of exactly 10 s. Clotho clips
are 15 to 30 s long, so there are two ways to show one to the captioner:

    first10   its first 10 s, as data/extract_beats_features.py does
    windows   back-to-back 10 s windows, at most three, each encoded as the
              training clips were and laid end to end: 124 vectors per window
              (with pool 4). A last piece of 2 s or more is repeated to 10 s;
              a shorter one is dropped. The rule is demo/audio.py's.

A clip of up to 12 s gives the same features either way.

The encoder must be the one the runs were trained with. --like names the
features folder of those runs: its encoder.txt gives the pooling, and the
checkpoint must be the file it names. That is still only a name, so before
anything is written, --check N (default 50) clips of the runs' own dataset
are encoded again from their audio and compared with the features stored in
--like. If they differ, the job stops: features made here would not be what
the captioner was trained on.

Writes <output_dir>/<dataset>_<split>.hdf5, one (vectors, 768) float32 array
per clip, keyed by clip id, and features.txt, which records the encoder and
the variant. A folder holds one variant; another one is refused.
"""
from __future__ import annotations

import argparse
import os
import re
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import h5py
import librosa
import numpy as np
import pandas as pd

from data.access_id import DATASETS, build_access_id_column
from data.extract_beats_features import CLIP_SAMPLES, SAMPLE_RATE, BEATsEncoder, fit_to_clip, load_beats
from model.device import best_device

VARIANTS = ("first10", "windows")
MAX_WINDOWS = 3
MIN_TAIL_SAMPLES = 2 * SAMPLE_RATE
# Largest difference from the stored features, relative to their largest value.
# The same weights on another GPU type, or with another batch, differ in the
# last digits (more where convolutions run in TF32, as on A100s); other
# weights or other pooling differ by about as much as the features themselves.
SAME = 2e-2


def windows(waveform: np.ndarray, variant: str) -> list[np.ndarray]:
    """The 10 s pieces of a clip that are encoded, in order."""
    if variant not in VARIANTS:
        raise ValueError(f"variant is one of {VARIANTS} (got {variant!r})")
    if waveform.size == 0:
        raise ValueError("empty audio")
    if variant == "first10":
        return [fit_to_clip(waveform)]
    pieces = [waveform[i:i + CLIP_SAMPLES] for i in range(0, min(waveform.size, MAX_WINDOWS * CLIP_SAMPLES),
                                                          CLIP_SAMPLES)]
    if len(pieces) > 1 and pieces[-1].size < MIN_TAIL_SAMPLES:
        pieces.pop()
    return [fit_to_clip(piece) for piece in pieces]


def load_windows(file_path: str, variant: str) -> list[np.ndarray]:
    """16 kHz mono, loaded as the feature job loads a clip, then cut into windows."""
    waveform, _ = librosa.load(file_path, sr=SAMPLE_RATE, mono=True)
    return windows(waveform.astype(np.float32), variant)


def home_encoder(like: str, checkpoint: str) -> tuple[int, str]:
    """(pool, encoder line) of the features folder the runs were trained on."""
    path = Path(like, "encoder.txt")
    if not path.is_file():
        raise SystemExit(f"{like} has no encoder.txt: not a BEATs features folder made by the feature job")
    line = path.read_text().strip()
    match = re.fullmatch(r"beats (\S+) pool=(\d+)", line)
    if not match:
        raise SystemExit(f"{path} says '{line}'. This handles single-layer BEATs features only "
                         "('beats <checkpoint> pool=<n>').")
    if match.group(1) != os.path.basename(checkpoint):
        raise SystemExit(f"{like} was built with {match.group(1)}, not {os.path.basename(checkpoint)}")
    return int(match.group(2)), line


def clip_files(audio_dir: str, captions_csv: str, dataset: str) -> list[tuple[str, str]]:
    """(clip id, audio file) of every clip of the CSV, in its order. Stops if one has no audio."""
    df = pd.read_csv(captions_csv)
    if dataset == "clotho":
        if "file_name" not in df.columns:
            raise SystemExit(f"{captions_csv} has no file_name column")
        names = df["file_name"].astype(str).drop_duplicates()
        files = [(os.path.splitext(name)[0], os.path.join(audio_dir, name)) for name in names]
    else:
        ids = build_access_id_column(df, dataset)["access_id"].astype(str).drop_duplicates()
        files = [(clip, os.path.join(audio_dir, f"{clip}.wav")) for clip in ids]
    return files


def encode(files: list[tuple[str, str]], encoder, variant: str, batch_size: int = 32, num_workers: int = 0):
    """Yields (clip id, features): the windows of a clip encoded and laid end to end."""
    pool = ProcessPoolExecutor(max_workers=num_workers) if num_workers > 0 else None
    load = partial(load_windows, variant=variant)
    try:
        for start in range(0, len(files), batch_size):
            chunk = files[start:start + batch_size]
            paths = [path for _, path in chunk]
            per_clip = list(pool.map(load, paths)) if pool else [load(path) for path in paths]
            flat = [piece for pieces in per_clip for piece in pieces]
            encoded = np.concatenate([encoder(flat[i:i + batch_size])[0] for i in range(0, len(flat), batch_size)])
            at = 0
            for (clip, _), pieces in zip(chunk, per_clip):
                yield clip, np.concatenate(list(encoded[at:at + len(pieces)]), axis=0)
                at += len(pieces)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)


def check_against_home(encoder, like: str, check_audio_dir: str, check_csv: str, check_dataset: str,
                       check_split: str, n: int, batch_size: int = 32) -> None:
    """Encode n of the runs' own clips again and require the stored features."""
    stored_path = Path(like, f"{check_dataset}_{check_split}.hdf5")
    if not stored_path.is_file():
        raise SystemExit(f"no {stored_path} to check the encoder against")
    with h5py.File(stored_path, "r") as stored:
        files = [(clip, path) for clip, path in clip_files(check_audio_dir, check_csv, check_dataset)
                 if clip in stored and os.path.isfile(path)][:n]
        if len(files) < n:
            raise SystemExit(f"only {len(files)} clips of {check_csv} have both audio in {check_audio_dir} and "
                             f"features in {stored_path}; the check needs {n}")
        worst, differing = 0.0, []
        # first10: exactly what the feature job did to every clip, whatever its length.
        for clip, feats in encode(files, encoder, "first10", batch_size):
            before = stored[clip][()]
            if before.shape != feats.shape:
                raise SystemExit(f"encoder check failed: {clip} has features of shape {feats.shape} here and "
                                 f"{before.shape} in {stored_path}. This is not the runs' encoder or pooling.")
            off = float(np.abs(feats - before).max() / max(float(np.abs(before).max()), 1e-12))
            worst = max(worst, off)
            if off > SAME:
                differing.append(clip)
    if differing:
        raise SystemExit(f"encoder check failed: {len(differing)} of {len(files)} clips encoded again differ from "
                         f"{stored_path} (largest relative difference {worst:.3g}, e.g. {differing[0]}). "
                         "Features made here would not be what the captioner was trained on.")
    print(f"encoder check: {len(files)} of {len(files)} clips encoded again match {stored_path} "
          f"(largest relative difference {worst:.2g})")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="BEATs features of another dataset, as a finished run would see them.")
    p.add_argument("--checkpoint", required=True, help="The BEATs .pt checkpoint the runs' features were made with")
    p.add_argument("--like", required=True, help="The runs' features folder (encoder.txt and the features to check)")
    p.add_argument("--audio_dir", required=True)
    p.add_argument("--captions_csv", required=True)
    p.add_argument("--dataset", default="clotho", choices=DATASETS)
    p.add_argument("--split", required=True, choices=["train", "val", "test"])
    p.add_argument("--variant", required=True, choices=VARIANTS)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--check_audio_dir", required=True, help="Audio of the runs' own dataset")
    p.add_argument("--check_csv", required=True, help="A caption CSV of the runs' own dataset")
    p.add_argument("--check_dataset", default="audiocaps", choices=DATASETS)
    p.add_argument("--check_split", default="test", choices=["train", "val", "test"])
    p.add_argument("--check", type=int, default=50, metavar="N", help="Clips to encode again (at least 1)")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=0, help="Processes for audio loading")
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)
    if args.check < 1:
        raise SystemExit("--check must be 1 or more: the encoder is always checked against the runs' features")

    out = Path(args.output_dir)
    if out.resolve() == Path(args.like).resolve():
        raise SystemExit("--output_dir is the runs' own features folder; give this dataset its own")
    pool, home_line = home_encoder(args.like, args.checkpoint)
    record = f"{home_line} variant={args.variant} dataset={args.dataset}\n"
    record_path = out / "features.txt"
    if record_path.is_file() and record_path.read_text() != record:
        raise SystemExit(f"{out} was built with '{record_path.read_text().strip()}', not '{record.strip()}'; "
                         "use another --output_dir")
    files = clip_files(args.audio_dir, args.captions_csv, args.dataset)
    missing = [path for _, path in files if not os.path.isfile(path)]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(files)} clips of {args.captions_csv} have no audio in "
                         f"{args.audio_dir}, e.g. {missing[0]}")
    target = out / f"{args.dataset}_{args.split}.hdf5"
    if target.is_file():
        with h5py.File(target, "r") as f:
            have = set(f.keys())
        if have == {clip for clip, _ in files}:
            print(f"=== {target}: kept ({len(have)} clips)")
            return
        raise SystemExit(f"{target} holds {len(have)} clips, not the {len(files)} of {args.captions_csv}; remove it")

    device = args.device or best_device()
    model, _ = load_beats(args.checkpoint)
    encoder = BEATsEncoder(model, device, pool=pool)
    check_against_home(encoder, args.like, args.check_audio_dir, args.check_csv, args.check_dataset,
                       args.check_split, args.check, args.batch_size)

    out.mkdir(parents=True, exist_ok=True)
    if not record_path.is_file():
        record_path.write_text(record)
    tmp = target.with_name(target.name + ".tmp")      # a job cut off halfway leaves no file that looks complete
    lengths = []
    with h5py.File(tmp, "w") as f:
        for clip, feats in encode(files, encoder, args.variant, args.batch_size, args.num_workers):
            f.create_dataset(clip, data=feats.astype(np.float32))
            lengths.append(feats.shape[0])
    os.replace(tmp, target)
    counts = ", ".join(f"{n} clips with {length} vectors" for length, n in sorted(pd.Series(lengths).value_counts().items()))
    print(f"saved {len(lengths)} clips to {target} ({args.variant}): {counts}")


if __name__ == "__main__":
    main()
