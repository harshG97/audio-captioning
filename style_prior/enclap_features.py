"""EnCLAP's inputs for the clips the extension decodes, and its reproduction gate.

Runs in the `enclap` environment (python 3.9, EnCLAP's pinned versions), so it
imports only numpy, pandas and data.access_id at the top; torch, EnCodec, CLAP
and librosa are imported when the features are made. See README.md, "EnCLAP".

    python -m style_prior.enclap_features features --out <features> --clap_ckpt <.pt> \
        --enclap_dir <their repo> --set audiocaps:test:data/test.csv:<AudioCaps audio> ...
    python -m style_prior.enclap_features gate-csv --theirs <their test.csv> --dataset audiocaps \
        --features <features> --out <test_ours.csv>
    python -m style_prior.enclap_features gate --checkpoint audiocaps --size base --checkpoint_dir <ckpt> \
        --clap_ckpt <.pt> --test_csv <test_ours.csv> --captions <their captions> --log <their log> \
        --features <features> --enclap_dir <their repo> --out <gate.json>

features: for each set (dataset:split:csv:audio folder), one clip per access id
of the CSV, in its order, encoded with EnCLAP's own preprocessing calls:
EnCodec 24 kHz at 12 kbps, all 16 codebooks, audio read with torchaudio
(data/infer_encodec.py), and the fusion CLAP on librosa audio at 48 kHz
(data/infer_clap.py; their script passes an argument CLAP_Module does not take,
so the calls are made here). Written as

    <out>/<dataset>/encodec/<split>/<access id>.npy   frames x 16, int64
    <out>/<dataset>/clap/<split>/<access id>.npy      512, float32
    <out>/<dataset>/clips_<split>.csv                 access_id, audio, frames
    <out>/features.txt                                versions, CLAP checkpoint, EnCLAP commit

the layout their evaluate.py --from_preprocessed reads. Every frame is kept:
the model cuts at 1,021 when it reads them, as theirs does. For a clip longer
than 10 s the fusion CLAP picks random chunks, so the random generators are
seeded the same way before every clip and the features are the same each time
they are made. A file is written whole or not at all, and what is already made
is kept, so a job submitted again continues. Stops if a clip has no audio, if a
made file is not what EnCLAP reads, or if features.txt says the files there
were made with other versions or another CLAP.

gate-csv: their test CSV (file_path, caption_1..5) with file_path changed to the
features above, so their evaluate.py reads it unchanged. AudioCaps: their
`Y<youtube id>` is the clip of our CSV with that youtube id; Clotho: the file
name. Stops if a clip of theirs is not among ours, or matches two of ours.

gate: reads the score their evaluate.py printed (aac-metrics' CIDEr-D) and
writes gate.json: the published number, ours, and whether they are within
TOLERANCE. Checks first that the checkpoint and CLAP are the ones downloaded
(base: the sha256 pinned below; large: the line of checksums.txt, written when
they were downloaded),
and that their captions cover every clip of the CSV. Exit status 1 if the gate
fails: nothing after it may run for that checkpoint.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from data.access_id import build_access_id_column

DATASETS = ("audiocaps", "clotho")
SPLITS = ("val", "test")
CAPTIONS = [f"caption_{i}" for i in range(1, 6)]
NUM_CODEBOOKS = 16
CODEBOOK_SIZE = 1024
CLAP_DIM = 512
BANDWIDTH = 12.0          # kbps: all 16 codebooks of the 24 kHz model
CLAP_RATE = 48000
SEED = 0

# CIDEr of EnCLAP in its paper (arXiv 2401.17690): Table 1 (AudioCaps test) and
# Table 2 (Clotho evaluation, trained on Clotho only), for each size.
SIZES = ("base", "large")
PUBLISHED = {("audiocaps", "base"): 0.780, ("clotho", "base"): 0.461,
             ("audiocaps", "large"): 0.803, ("clotho", "large"): 0.426}
TOLERANCE = 0.03          # fixed in enclap-extension-plan.md before any decode
# sha256 of what was downloaded (enclap-extension-plan.md, checksums.txt on PACE); the base weights
SHA256 = {
    "audiocaps": "2b5d868f2b1595f563790518b112f51dcfb3a345fe07f2b9ff20e017e324b0af",
    "clotho": "e8de649a3ea8d2d70a35724b60ff7fac4be7ab34ecb4628ddc85b90365553722",
    "clap": "fb171dd9b608aebdac3d89286cd7615c5100af4cc7dc37797c7fb8d3cc15e3a5",
}
WEIGHTS = "pytorch_model.bin"


def label(checkpoint: str, size: str) -> str:
    return f"enclap-{size}-{checkpoint}"


def default_checksums(checkpoint_dir) -> Optional[Path]:
    """<root>/checksums.txt for a checkpoint folder <root>/checkpoints/<checkpoint>/<size>, as given (links not
    followed: the file sits beside the folders as the download made them)."""
    parents = Path(checkpoint_dir).absolute().parents
    return parents[2] / "checksums.txt" if len(parents) > 2 else None


def expected_sha256(checkpoint: str, size: str, checksums=None) -> str:
    """The sha256 the weights had when downloaded: pinned here for base, read from checksums.txt for large
    (its line for checkpoints/<checkpoint>/<size>/pytorch_model.bin)."""
    if size == "base":
        return SHA256[checkpoint]
    if size not in SIZES:
        raise SystemExit(f"size is one of {SIZES} (got {size!r})")
    if checksums is None or not Path(checksums).is_file():
        raise SystemExit(f"no checksums file ({checksums}): the sha256 of the {size} weights comes from it")
    tail = f"{checkpoint}/{size}/{WEIGHTS}"
    found = set()
    for line in Path(checksums).read_text().splitlines():
        parts = line.replace("*", " ").split()
        digests = [p for p in parts if len(p) == 64 and all(c in "0123456789abcdef" for c in p.lower())]
        paths = [p for p in parts if p not in digests]
        if len(digests) == 1 and paths and paths[-1].endswith(tail):
            found.add(digests[0].lower())
    if len(found) != 1:
        raise SystemExit(f"{checksums} has {len(found)} sha256 for {tail}; it needs exactly one")
    return found.pop()
Clip = Tuple[str, str]                                   # (access id, audio file)
Encoder = Callable[[str], Tuple[np.ndarray, np.ndarray]]  # audio file -> (codes, clap)


def sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def commit_of(repo) -> str:
    try:
        return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# ---------- the clips ----------

def parse_set(text: str) -> Tuple[str, str, str, str]:
    parts = text.split(":")
    if len(parts) != 4 or parts[0] not in DATASETS or parts[1] not in SPLITS:
        raise SystemExit(f"--set is dataset:split:csv:audio folder with dataset in {DATASETS} "
                         f"and split in {SPLITS} (got {text!r})")
    return parts[0], parts[1], parts[2], parts[3]


def clips(csv, dataset: str, audio_dir) -> List[Clip]:
    """One (access id, audio file) per clip of a caption CSV, in its order. Stops on a clip without audio."""
    df = pd.read_csv(csv)
    if dataset == "audiocaps":
        df = df.dropna(subset=["youtube_id", "start_time"])
    df = build_access_id_column(df, dataset).drop_duplicates(subset=["access_id"]).reset_index(drop=True)
    if dataset == "audiocaps":
        files = [f"{y}_{int(s)}.wav" for y, s in zip(df["youtube_id"], df["start_time"])]
    else:
        files = [str(name) for name in df["file_name"]]
    ids = df["access_id"].astype(str).tolist()
    for i in ids:
        if not i or "/" in i or i.startswith("."):
            raise SystemExit(f"{csv}: clip id {i!r} cannot be a file name")
    paths = [os.path.join(str(audio_dir), f) for f in files]
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(paths)} clips of {csv} have no audio in {audio_dir}, "
                         f"e.g. {missing[0]}")
    if not ids:
        raise SystemExit(f"{csv} lists no clips")
    return list(zip(ids, paths))


# ---------- the files ----------

def check_codes(codes, where: str) -> None:
    if (not isinstance(codes, np.ndarray) or codes.ndim != 2 or codes.shape[1] != NUM_CODEBOOKS
            or codes.shape[0] == 0 or codes.dtype != np.int64):
        raise SystemExit(f"{where}: EnCodec codes must be frames x {NUM_CODEBOOKS}, int64 (got "
                         f"{getattr(codes, 'shape', None)}, {getattr(codes, 'dtype', None)})")
    if codes.min() < 0 or codes.max() >= CODEBOOK_SIZE:
        raise SystemExit(f"{where}: EnCodec codes outside 0..{CODEBOOK_SIZE - 1}")


def check_clap(embedding, where: str) -> None:
    if (not isinstance(embedding, np.ndarray) or embedding.shape != (CLAP_DIM,)
            or embedding.dtype != np.float32 or not np.isfinite(embedding).all()):
        raise SystemExit(f"{where}: a CLAP embedding must be {CLAP_DIM} finite float32 values (got "
                         f"{getattr(embedding, 'shape', None)}, {getattr(embedding, 'dtype', None)})")


def save(path: Path, array: np.ndarray) -> None:
    """Whole or not at all: a job cut off mid-write leaves no file that looks finished."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as f:
        np.save(f, array)
    os.replace(tmp, path)


def make_set(out: Path, dataset: str, split: str, clip_list: List[Clip], encode: Encoder) -> Dict[str, int]:
    """Encode every clip not made yet; check every file, made now or before; write clips_<split>.csv."""
    rows, made = [], 0
    for clip_id, audio in clip_list:
        codes_path = out / dataset / "encodec" / split / f"{clip_id}.npy"
        clap_path = out / dataset / "clap" / split / f"{clip_id}.npy"
        if codes_path.is_file() and clap_path.is_file():
            codes, embedding = np.load(codes_path), np.load(clap_path)
        else:
            codes, embedding = encode(audio)
            made += 1
        check_codes(codes, f"{dataset} {split} {clip_id}")
        check_clap(embedding, f"{dataset} {split} {clip_id}")
        if not codes_path.is_file() or not clap_path.is_file():
            save(codes_path, codes)
            save(clap_path, embedding)
        rows.append({"access_id": clip_id, "audio": audio, "frames": int(codes.shape[0])})
    pd.DataFrame(rows).to_csv(out / dataset / f"clips_{split}.csv", index=False)
    return {"clips": len(rows), "made": made}


def record(clap_ckpt, enclap_dir) -> Dict[str, str]:
    """What made the files: versions, the CLAP checkpoint, EnCLAP's commit, the settings."""
    import encodec
    import laion_clap
    import librosa
    import torch
    import torchaudio
    def version(module) -> str:
        return str(getattr(module, "__version__", "unknown"))
    return {"torch": version(torch), "torchaudio": version(torchaudio), "encodec": version(encodec),
            "laion_clap": version(laion_clap), "librosa": version(librosa),
            "clap_sha256": sha256(clap_ckpt), "enclap_commit": commit_of(enclap_dir),
            "encodec_bandwidth": str(BANDWIDTH), "clap": "fusion HTSAT-tiny", "clap_rate": str(CLAP_RATE),
            "seed": str(SEED)}


def read_record(path: Path) -> Dict[str, str]:
    return dict(line.split("=", 1) for line in path.read_text().splitlines() if "=" in line)


def guard_record(out: Path, now: Dict[str, str]) -> None:
    """The files of one folder are made one way: stop if features.txt says otherwise."""
    path = out / "features.txt"
    if path.is_file():
        before = read_record(path)
        differ = {k: (before.get(k), v) for k, v in now.items() if before.get(k) != v}
        if differ:
            raise SystemExit(f"{out} holds features made another way ({differ}): use another --out")
    else:
        out.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(f"{k}={v}\n" for k, v in now.items()))


def make_encoder(clap_ckpt, device: str) -> Encoder:
    """EnCLAP's two preprocessing calls (data/infer_encodec.py, data/infer_clap.py)."""
    import librosa
    import torch
    import torchaudio
    from encodec import EncodecModel
    from encodec.utils import convert_audio
    from laion_clap import CLAP_Module

    codec = EncodecModel.encodec_model_24khz()
    codec.set_target_bandwidth(BANDWIDTH)
    codec = codec.to(device).eval()
    clap = CLAP_Module(enable_fusion=True, amodel="HTSAT-tiny", device=device)
    clap.load_ckpt(str(clap_ckpt))

    def encode(audio: str) -> Tuple[np.ndarray, np.ndarray]:
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        with torch.no_grad():
            wav, sr = torchaudio.load(audio)
            wav = convert_audio(wav, sr, codec.sample_rate, codec.channels).unsqueeze(0).to(device)
            frames = codec.encode(wav)
            codes = torch.cat([c for c, _ in frames], dim=-1).cpu().squeeze(0).transpose(-1, -2).numpy()
            wav48, _ = librosa.load(audio, sr=CLAP_RATE)
            embedding = clap.get_audio_embedding_from_data(x=wav48[np.newaxis], use_tensor=False).squeeze(0)
        return codes.astype(np.int64), np.asarray(embedding, dtype=np.float32)
    return encode


# ---------- the gate ----------

def gate_csv(theirs, dataset: str, features: Path, out) -> Dict[str, object]:
    """Their test CSV with file_path pointing at our features; their captions and order unchanged."""
    df = pd.read_csv(theirs)
    missing_columns = [c for c in ["file_path"] + CAPTIONS if c not in df.columns]
    if missing_columns:
        raise SystemExit(f"{theirs} has no {missing_columns}: not one of EnCLAP's test CSVs")
    splits = {str(p).split("/", 1)[0] for p in df["file_path"]}
    if len(splits) != 1 or not all("/" in str(p) for p in df["file_path"]):
        raise SystemExit(f"{theirs}: file paths should all be <split>/<name>.npy (got splits {sorted(splits)})")
    their_split = splits.pop()
    split = {"test": "test", "valid": "val", "val": "val"}.get(their_split)
    if split is None:
        raise SystemExit(f"{theirs}: split {their_split!r} is not a test or validation set")
    listed = features / dataset / f"clips_{split}.csv"
    if not listed.is_file():
        raise SystemExit(f"no {listed}: make the {dataset} {split} features first")
    ours = pd.read_csv(listed, dtype={"access_id": str})["access_id"].tolist()
    if dataset == "audiocaps":
        key_of_ours = [i.rsplit("_", 1)[0] for i in ours]                  # the youtube id
    else:
        key_of_ours = list(ours)
    by_key: Dict[str, List[str]] = {}
    for key, clip_id in zip(key_of_ours, ours):
        by_key.setdefault(key, []).append(clip_id)
    names, not_found, twice = [], [], []
    for path in df["file_path"]:
        stem = Path(str(path)).stem
        if dataset == "audiocaps":
            if not stem.startswith("Y"):
                raise SystemExit(f"{theirs}: {path} is not Y<youtube id>.npy")
            stem = stem[1:]
        found = by_key.get(stem, [])
        if not found:
            not_found.append(str(path))
        elif len(found) > 1:
            twice.append(str(path))
        else:
            names.append(found[0])
    if not_found or twice:
        raise SystemExit(f"{theirs}: {len(not_found)} of {len(df)} clips are not among ours ({not_found[:5]}), "
                         f"{len(twice)} match two of ours ({twice[:5]}); the gate needs all of theirs")
    if len(set(names)) != len(names):
        raise SystemExit(f"{theirs}: two of its rows are the same clip of ours")
    for clip_id in names:
        for kind in ("encodec", "clap"):
            if not (features / dataset / kind / split / f"{clip_id}.npy").is_file():
                raise SystemExit(f"no {kind} features for {clip_id}: make the {dataset} {split} features first")
    result = df.copy()
    result["file_path"] = [f"{split}/{name}.npy" for name in names]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)
    return {"clips": len(result), "split": split}


def read_scores(log) -> Dict[str, float]:
    """The scores their evaluate.py printed: the last line that is a dict with cider_d."""
    found = None
    for line in Path(log).read_text(errors="replace").splitlines():
        line = line.strip()
        if line.startswith("{") and "cider_d" in line:
            try:
                value = ast.literal_eval(line)
            except (ValueError, SyntaxError):
                continue
            if isinstance(value, dict) and isinstance(value.get("cider_d"), (int, float)):
                found = {str(k): float(v) for k, v in value.items()}
    if found is None:
        raise SystemExit(f"{log} holds no scores from EnCLAP's evaluate.py")
    return found


def verdict(checkpoint: str, ours: float, size: str = "base") -> Dict[str, object]:
    published = PUBLISHED[(checkpoint, size)]
    difference = ours - published
    return {"published": published, "ours": round(ours, 4), "difference": round(difference, 4),
            "tolerance": TOLERANCE, "passed": bool(abs(difference) <= TOLERANCE + 1e-9)}


def check_captions(test_csv, captions) -> int:
    """Their saved captions must be one per clip of the CSV, in its order, none empty."""
    rows = pd.read_csv(test_csv)
    saved = pd.read_csv(captions, keep_default_na=False)
    if list(saved.columns[:2]) != ["file_path", "prediction"]:
        raise SystemExit(f"{captions} is not what EnCLAP's evaluate.py --save_path writes")
    if saved["file_path"].astype(str).tolist() != rows["file_path"].astype(str).tolist():
        raise SystemExit(f"{captions} does not hold one caption per clip of {test_csv}, in its order")
    if (saved["prediction"].astype(str).str.strip() == "").any():
        raise SystemExit(f"{captions} has empty captions")
    return len(saved)


def run_gate(args) -> int:
    weights = Path(args.checkpoint_dir) / WEIGHTS
    want = expected_sha256(args.checkpoint, args.size, args.checksums)
    for name, path, digest in ((label(args.checkpoint, args.size), weights, want),
                               ("clap", Path(args.clap_ckpt), SHA256["clap"])):
        if not path.is_file():
            raise SystemExit(f"no {path}")
        if sha256(path) != digest:
            raise SystemExit(f"{path} is not the {name} checkpoint downloaded (sha256 differs)")
    clips_scored = check_captions(args.test_csv, args.captions)
    scores = read_scores(args.log)
    gate = {"checkpoint": label(args.checkpoint, args.size), "metric": "CIDEr-D (aac-metrics, their evaluate.py)",
            **verdict(args.checkpoint, scores["cider_d"], args.size), "clips": clips_scored, "scores": scores,
            "test_csv": str(args.test_csv), "captions": str(args.captions), "weights_sha256": want,
            "clap_sha256": SHA256["clap"], "enclap_commit": commit_of(args.enclap_dir),
            "features": str(args.features), "features_made_with": read_record(Path(args.features) / "features.txt")}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(gate, indent=1) + "\n")
    word = "PASSED" if gate["passed"] else "FAILED"
    print(f"gate {word}: {gate['checkpoint']} CIDEr {gate['ours']:.4f} on {clips_scored} clips, published "
          f"{gate['published']:.3f}, difference {gate['difference']:+.4f} (allowed {TOLERANCE})")
    print(f"written: {args.out}")
    return 0 if gate["passed"] else 1


# ---------- command line ----------

def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("features", help="EnCodec codes and CLAP embeddings of the listed clips")
    f.add_argument("--out", required=True, type=Path)
    f.add_argument("--clap_ckpt", required=True)
    f.add_argument("--enclap_dir", required=True)
    f.add_argument("--set", dest="sets", action="append", required=True, help="dataset:split:csv:audio folder")
    f.add_argument("--device", default=None, help="default: cuda if there is one")
    g = sub.add_parser("gate-csv", help="their test CSV, pointing at our features")
    g.add_argument("--theirs", required=True)
    g.add_argument("--dataset", required=True, choices=DATASETS)
    g.add_argument("--features", required=True, type=Path)
    g.add_argument("--out", required=True)
    r = sub.add_parser("gate", help="their score against the published one")
    r.add_argument("--checkpoint", required=True, choices=DATASETS)
    r.add_argument("--size", default="base", choices=SIZES)
    r.add_argument("--checkpoint_dir", required=True)
    r.add_argument("--checksums", default=None, help="sha256 lines of the downloads [<checkpoint_dir>/../../../"
                                                     "checksums.txt]; used for large")
    r.add_argument("--clap_ckpt", required=True)
    r.add_argument("--test_csv", required=True)
    r.add_argument("--captions", required=True)
    r.add_argument("--log", required=True)
    r.add_argument("--features", required=True)
    r.add_argument("--enclap_dir", required=True)
    r.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    if args.command == "features":
        sets = [parse_set(s) for s in args.sets]
        if len({(d, s) for d, s, _, _ in sets}) != len(sets):
            raise SystemExit("each dataset and split once")
        if sha256(args.clap_ckpt) != SHA256["clap"]:
            raise SystemExit(f"{args.clap_ckpt} is not the CLAP checkpoint downloaded (sha256 differs)")
        listed = [(d, s, clips(csv, d, audio)) for d, s, csv, audio in sets]      # all audio there before any work
        guard_record(args.out, record(args.clap_ckpt, args.enclap_dir))
        if args.device is None:
            import torch
            args.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"device: {args.device}")
        encode = make_encoder(args.clap_ckpt, args.device)
        for dataset, split, clip_list in listed:
            counts = make_set(args.out, dataset, split, clip_list, encode)
            print(f"{dataset} {split}: {counts['clips']} clips, {counts['made']} made now")
        return 0
    if args.command == "gate-csv":
        counts = gate_csv(args.theirs, args.dataset, args.features, args.out)
        print(f"{args.out}: {counts['clips']} clips of {args.theirs}, features of {args.dataset} {counts['split']}")
        return 0
    if args.checksums is None:
        args.checksums = default_checksums(args.checkpoint_dir)
    return run_gate(args)


if __name__ == "__main__":
    sys.exit(main())
