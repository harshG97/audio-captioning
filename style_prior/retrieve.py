"""Retrieval caches for stage 3: the captioners with retrieved captions, on Clotho.

Two retrievers, each a family of captioners trained with it (see the project
doc clotho-stage3-retrieval-plan.md):

    laion   laion/clap-htsat-unfused, the encoder RECAP's released code
            retrieves with and the one the runs a_paper_k3_beats-medium-
            official_* were trained with (caches in features_unfused).
    drcap   DRCap's CLAP (style_prior/drcap_clap), trained without AudioCaps
            or Clotho clips.

Four commands. Each writes into one folder, records the retriever there
(retriever.txt) and refuses a folder that holds another one's.

  laion-check   the LAION encoder as this code runs it must give the caches
                the runs were trained with. AudioCaps test clips are encoded
                again, retrieved from the paper-split training captions, and
                compared with features_unfused/retrieved_top4_test.json: the
                same top caption for at least 97% of clips and the same four
                captions for at least 90%, with at least 95% of the stored
                clips compared, or it stops.
  drcap-check   DRCap's checkpoint, loaded here, must retrieve on Clotho's
                evaluation set as its own training log says it did after its
                last epoch: recall at 10 within 5 points, both ways, or it
                stops. This reads Clotho's evaluation audio and captions to
                check the retriever only; no captioner is involved.
  audiocaps     (drcap) the training caches for the new captioners: top-4
                paper-split training captions for every paper-split clip, a
                training clip's own caption excluded, as the main project's
                preprocessing builds them for LAION. The clips must be exactly
                those of the LAION caches (--like_cache_dir), or it stops: the
                training job keeps only clips that have a cache entry, so
                fewer would mean training on fewer clips.
  clotho        the caches a retrieval captioner is decoded with on Clotho:
                top-4 for each validation and evaluation clip, from two
                datastores. ds-clotho is the Clotho development captions
                (never validation or evaluation ones); ds-ac is the
                paper-split AudioCaps training captions. File names:
                retrieved_top4_ds-<datastore>_<split>.json.

Two more for stage 4, captioners trained on Clotho and decoded on AudioCaps
(see the project doc clotho-stage4-reverse-plan.md). Both need the passed
check of the retriever (--check_dir: where laion-check or drcap-check wrote it).
  clotho-train  the training caches of a captioner trained on Clotho: top-4
                Clotho development captions for every development clip (its
                own captions excluded), and for every validation and
                evaluation clip. File names retrieved_top4_<split>.json, as
                the training job reads them, for the clips of
                CLOTHO_DATA/<split>.csv, every one of which must have audio.
  audiocaps-eval  the caches such a captioner is decoded with on AudioCaps:
                top-4 for every clip of the full validation and test sets
                (data/val.csv, data/test.csv), from ds-ac (the paper-split
                AudioCaps training captions) and ds-clotho (the Clotho
                development captions). File names as for clotho.

How audio is read: each retriever as its own reference code reads it, with
one change for LAION. laion: 48 kHz mono (librosa), as
retrieval/precompute_audio_embeddings.py, but cut to the first 10 s first.
Unfused CLAP crops a longer clip at random, and Clotho clips are 15 to 30 s;
the captioner's `first10` features see the first 10 s, so retrieval does too.
AudioCaps clips are 10 s, so for them nothing changes. drcap: the first 10 s
at 32 kHz, first channel, as DRCap's data_preprocess.py.

Embeddings are kept under <out_dir>/emb with what they were made from, so a
job cut off and submitted again does not encode twice.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd

K = 4
LAION_MODEL = "laion/clap-htsat-unfused"
LAION_SR = 48000
LAION_CLIP = 10 * LAION_SR
DATASTORES = {"clotho": "clotho", "ac": "audiocaps"}     # ds-<name> -> the dataset of its CSV
# laion-check: shares of AudioCaps test clips whose recomputed cache agrees with the stored one
SAME_TOP1 = 0.97
SAME_SET = 0.90
# drcap-check: recall at 10, in points, against the training log's last epoch
LOG_TOLERANCE = 5.0


# ---------- small helpers ----------

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_text(path: Path, text: str) -> None:
    """Written under another name first, so a job cut off halfway leaves no file that looks complete."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def write_json(path: Path, data) -> None:
    write_text(path, json.dumps(data, ensure_ascii=False, indent=2))


def claim_folder(out: Path, identity: str) -> None:
    """A folder holds one retriever's files. Stop on another's, or on a features folder."""
    out.mkdir(parents=True, exist_ok=True)
    mine = out / "retriever.txt"
    if mine.is_file():
        if mine.read_text().strip() != identity:
            raise SystemExit(f"{out} holds caches of another retriever ({mine.read_text().strip()}), "
                             f"not {identity}; use another folder")
        return
    for other in ("clap.txt", "encoder.txt", "features.txt"):
        if (out / other).is_file():
            raise SystemExit(f"{out} is a features folder ({other}); give the caches a folder of their own")
    if any(out.glob("retrieved_*.json")):
        raise SystemExit(f"{out} holds caches but no retriever.txt, so what made them is unknown; use another folder")
    write_text(mine, identity + "\n")


def retriever_of(cache_dir: str) -> Optional[str]:
    """Which retriever a folder of caches was made with: retriever.txt (written
    here) or clap.txt (the main project's preprocessing)."""
    for name in ("retriever.txt", "clap.txt"):
        path = Path(cache_dir, name)
        if path.is_file():
            return path.read_text().strip()
    return None


# ---------- what is encoded ----------

def queries(csv: str, dataset: str, audio_dir: str, require_all: bool) -> tuple[list[str], list[str]]:
    """(clip ids, audio files) of a caption CSV, one per clip, in its order, as
    precompute_audio_embeddings.py lists them. require_all: stop on a clip
    without audio; otherwise leave it out and say how many."""
    from data.access_id import build_access_id_column
    df = pd.read_csv(csv)
    if dataset == "audiocaps":
        df = df.dropna(subset=["youtube_id", "start_time"])
        df["start_time"] = df["start_time"].astype(int)
    df = build_access_id_column(df, dataset).drop_duplicates(subset=["access_id"]).reset_index(drop=True)
    if dataset == "audiocaps":
        paths = [os.path.join(audio_dir, f"{y}_{int(s)}.wav") for y, s in zip(df["youtube_id"], df["start_time"])]
    else:
        paths = [os.path.join(audio_dir, str(name)) for name in df["file_name"]]
    ids = df["access_id"].astype(str).tolist()
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        if require_all:
            raise SystemExit(f"{len(missing)} of {len(paths)} clips of {csv} have no audio in {audio_dir}, "
                             f"e.g. {missing[0]}")
        print(f"note: {len(missing)} of {len(paths)} clips of {csv} have no audio in {audio_dir} and are left out")
    kept = [(i, p) for i, p in zip(ids, paths) if os.path.isfile(p)]
    return [i for i, _ in kept], [p for _, p in kept]


def datastore(csv: str, dataset: str) -> tuple[np.ndarray, list[str]]:
    """(clip ids, captions) of a datastore CSV, filtered as build_retrieval_cache.py filters it."""
    from data.access_id import build_access_id_column
    from data.caption_filter import drop_placeholder_captions
    df = build_access_id_column(pd.read_csv(csv), dataset)
    if "caption" not in df.columns:
        raise SystemExit(f"{csv} has no 'caption' column")
    df = drop_placeholder_captions(df, source=csv)
    return df["access_id"].astype(str).to_numpy(), df["caption"].astype(str).tolist()


# ---------- the two retrievers ----------

def load_laion_audio(path: str) -> np.ndarray:
    """As precompute_audio_embeddings._load_audio, then the first 10 s."""
    import librosa
    wave, _ = librosa.load(path, sr=LAION_SR, mono=True)
    return wave.astype(np.float32)[:LAION_CLIP]


class LaionRetriever:
    rule = "librosa 48 kHz mono, first 10 s; one clip per feature-extractor call; get_audio_features"

    def __init__(self, model_name: str, device, workers: int):
        from transformers import AutoProcessor, ClapModel
        self.identity = model_name
        self.model = ClapModel.from_pretrained(model_name).to(device).eval()
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.device, self.workers = device, workers

    def audio(self, paths: Sequence[str]) -> np.ndarray:
        import torch
        from retrieval.precompute_audio_embeddings import _encode_batch
        chunks = []
        with ProcessPoolExecutor(max_workers=max(1, self.workers)) as pool, torch.no_grad():
            for start in range(0, len(paths), 16):
                waves = list(pool.map(load_laion_audio, paths[start:start + 16]))
                chunks.append(_encode_batch(self.model, self.processor, waves, self.device))
        return np.concatenate(chunks, axis=0)

    def text(self, captions: Sequence[str]) -> np.ndarray:
        """As precompute_text_embeddings.py."""
        import torch
        chunks = []
        with torch.no_grad():
            for start in range(0, len(captions), 64):
                inputs = self.processor(text=list(captions[start:start + 64]), return_tensors="pt",
                                        padding=True, truncation=True)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                chunks.append(self.model.get_text_features(**inputs).cpu().numpy().astype(np.float32))
        return np.concatenate(chunks, axis=0)


class DRCapRetriever:
    rule = "first 10 s, first channel, 32 kHz (scipy resample_poly), one clip per call; WavCaps text_preprocess"

    def __init__(self, checkpoint: str, text_dir: str, device, workers: int, preprocess_text: bool = True):
        from style_prior import drcap_clap
        self.identity = drcap_clap.identity(checkpoint)
        self.model = drcap_clap.load_model(checkpoint, text_dir, device)
        self.device, self.workers, self.preprocess_text = device, workers, preprocess_text

    def audio(self, paths: Sequence[str]) -> np.ndarray:
        """Clips of the same length go through together (the model is in eval
        mode and nothing is padded, so a batch gives what single clips give)."""
        import torch
        from style_prior import drcap_clap
        out: list[np.ndarray] = [None] * len(paths)
        with ProcessPoolExecutor(max_workers=max(1, self.workers)) as pool:
            for start in range(0, len(paths), 64):
                waves = list(pool.map(drcap_clap.load_audio, paths[start:start + 64]))
                by_length: dict[int, list[int]] = {}
                for i, w in enumerate(waves):
                    by_length.setdefault(w.size, []).append(i)
                for idx in by_length.values():
                    x = torch.from_numpy(np.stack([waves[i] for i in idx])).to(self.device)
                    emb = self.model.encode_audio(x).cpu().numpy().astype(np.float32)
                    for row, i in zip(emb, idx):
                        out[start + i] = row
        return np.stack(out)

    def text(self, captions: Sequence[str]) -> np.ndarray:
        from style_prior import drcap_clap
        captions = drcap_clap.text_preprocess(captions) if self.preprocess_text else list(captions)
        chunks = [self.model.encode_text(captions[i:i + 256]).cpu().numpy().astype(np.float32)
                  for i in range(0, len(captions), 256)]
        return np.concatenate(chunks, axis=0)


# ---------- embeddings, kept on disk ----------

def embedded(out: Path, name: str, record: dict, make: Callable[[], np.ndarray]) -> np.ndarray:
    """<out>/emb/<name>.npy, made once for what `record` describes."""
    folder = out / "emb"
    folder.mkdir(parents=True, exist_ok=True)
    npy, meta = folder / f"{name}.npy", folder / f"{name}.json"
    text = json.dumps(record, indent=2, sort_keys=True) + "\n"
    if npy.is_file() and meta.is_file():
        if meta.read_text() == text:
            print(f"=== {name}: kept")
            return np.load(npy)
        print(f"=== {name}: made from other inputs before; made again")
    print(f"=== {name} ({record.get('n')} items)", flush=True)
    emb = make()
    if emb.shape[0] != record["n"]:
        raise SystemExit(f"{name}: {emb.shape[0]} embeddings for {record['n']} items")
    tmp = folder / f"{name}.tmp.npy"
    np.save(tmp, emb)
    os.replace(tmp, npy)
    write_text(meta, text)
    return emb


def audio_embeddings(out: Path, name: str, retriever, csv: str, ids: list[str], paths: list[str]) -> np.ndarray:
    record = {"retriever": retriever.identity, "rule": retriever.rule, "csv": os.path.abspath(csv),
              "csv_sha256": sha256_file(csv), "n": len(ids), "ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest()}
    return embedded(out, name, record, lambda: retriever.audio(paths))


def text_embeddings(out: Path, name: str, retriever, csv: str, captions: list[str], extra: str = "") -> np.ndarray:
    record = {"retriever": retriever.identity, "rule": retriever.rule + extra, "csv": os.path.abspath(csv),
              "csv_sha256": sha256_file(csv), "n": len(captions)}
    return embedded(out, name, record, lambda: retriever.text(captions))


def make_cache(query_ids: list[str], query_emb: np.ndarray, ds_ids: np.ndarray, ds_captions: list[str],
               ds_emb: np.ndarray, role: str) -> dict[str, list[str]]:
    """Top-K by cosine, with the main project's build_cache and its leakage guard."""
    from retrieval.build_retrieval_cache import _l2_normalize, build_cache
    if query_emb.shape[1] != ds_emb.shape[1]:
        raise SystemExit(f"query embeddings are {query_emb.shape[1]} wide, datastore {ds_emb.shape[1]}")
    overlap = len(set(query_ids) & set(ds_ids.tolist()))
    if role == "eval" and overlap:
        raise SystemExit(f"{overlap} query clips are also in the datastore: the datastore must hold no "
                         "evaluation-side captions")
    if role == "train" and not overlap:
        raise SystemExit("training caches: the queries should be the datastore's own clips, and none is")
    return build_cache(query_ids, _l2_normalize(query_emb), _l2_normalize(ds_emb), ds_ids, ds_captions,
                       k=K, strategy="topk")


def save_cache(out: Path, name: str, cache: dict, manifest: dict, entry: dict) -> None:
    write_text(out / name, json.dumps(cache, ensure_ascii=False, indent=2))
    manifest[name] = {**entry, "clips": len(cache), "k": K, "strategy": "topk"}
    write_json(out / "manifest.json", manifest)
    print(f"saved {name}: {len(cache)} clips")


def read_manifest(out: Path) -> dict:
    path = out / "manifest.json"
    return json.loads(path.read_text()) if path.is_file() else {}


# ---------- the checks ----------

def compare_caches(ours: dict, stored: dict) -> dict:
    """How far two caches of the same clips agree."""
    common = sorted(set(ours) & set(stored))
    if not common:
        raise SystemExit("the recomputed and the stored cache share no clip")
    top1 = sum(ours[c][0] == stored[c][0] for c in common) / len(common)
    same_set = sum(set(ours[c][:K]) == set(stored[c][:K]) for c in common) / len(common)
    same_list = sum(ours[c][:K] == stored[c][:K] for c in common) / len(common)
    return {"clips_compared": len(common), "stored_only": len(set(stored) - set(ours)),
            "recomputed_only": len(set(ours) - set(stored)), "same_top1": top1, "same_set": same_set,
            "same_list": same_list}


def recall(audio: np.ndarray, text: np.ndarray, owner: np.ndarray, ks=(1, 5, 10)) -> dict:
    """Audio-to-caption (any of a clip's captions in the top k) and caption-to-audio
    (its clip in the top k), in percent, as WavCaps' evaluation counts them."""
    a = audio / np.linalg.norm(audio, axis=1, keepdims=True)
    t = text / np.linalg.norm(text, axis=1, keepdims=True)
    sims = a @ t.T                                              # clips x captions
    order = np.argsort(-sims, axis=1)
    hit = owner[order] == np.arange(len(a))[:, None]          # where a clip's own captions are
    first = hit.argmax(axis=1)
    order_t = np.argsort(-sims.T, axis=1)
    rank_t = (order_t == owner[:, None]).argmax(axis=1)
    return {"audio_to_caption": {f"r{k}": float(100 * np.mean(first < k)) for k in ks},
            "caption_to_audio": {f"r{k}": float(100 * np.mean(rank_t < k)) for k in ks}}


LOG_LINE = re.compile(r"Clotho: (Audio to caption|Caption to audio): r1: ([\d.]+), r5: ([\d.]+), r10: ([\d.]+)")


def log_recall(log: str) -> dict:
    """The last Clotho retrieval numbers in DRCap's CLAP training log (logging/output.txt)."""
    found: dict[str, dict] = {}
    for line in Path(log).read_text().splitlines():
        m = LOG_LINE.search(line)
        if m:
            key = "audio_to_caption" if m.group(1) == "Audio to caption" else "caption_to_audio"
            found[key] = {"r1": float(m.group(2)), "r5": float(m.group(3)), "r10": float(m.group(4))}
    if set(found) != {"audio_to_caption", "caption_to_audio"}:
        raise SystemExit(f"{log} has no Clotho retrieval lines")
    return found


# ---------- commands ----------

def device_of(name: Optional[str]):
    from model.device import best_device
    import torch
    return torch.device(name) if name else best_device()


def cmd_laion_check(args) -> None:
    out = Path(args.out_dir)
    claim_folder(out, args.clap_model)
    if retriever_of(args.like_cache_dir) != args.clap_model:
        raise SystemExit(f"{args.like_cache_dir} was made with {retriever_of(args.like_cache_dir)}, not {args.clap_model}")
    stored_path = Path(args.like_cache_dir, f"retrieved_top{K}_test.json")
    stored = json.loads(stored_path.read_text())
    retriever = LaionRetriever(args.clap_model, device_of(args.device), args.workers)
    ids, paths = queries(args.test_csv, "audiocaps", args.audio_dir, require_all=False)
    q = audio_embeddings(out, "check_audiocaps_test", retriever, args.test_csv, ids, paths)
    ds_ids, ds_captions = datastore(args.train_csv, "audiocaps")
    d = text_embeddings(out, "ds-ac", retriever, args.train_csv, ds_captions)
    result = compare_caches(make_cache(ids, q, ds_ids, ds_captions, d, "eval"), stored)
    # Clips without audio here are only counted: the check is about the encoder, and the decode
    # jobs never use these caches.
    enough = result["clips_compared"] >= 0.95 * len(stored)
    result.update(stored=str(stored_path), passed=bool(result["same_top1"] >= SAME_TOP1 and result["same_set"] >= SAME_SET
                                                       and enough))
    write_json(out / "check_laion.json", result)
    print(f"LAION check on {result['clips_compared']} AudioCaps test clips against {stored_path}: same top caption "
          f"{100 * result['same_top1']:.1f}%, same four {100 * result['same_set']:.1f}% (same order "
          f"{100 * result['same_list']:.1f}%); stored only {result['stored_only']}, recomputed only {result['recomputed_only']}")
    if not result["passed"]:
        raise SystemExit(f"STOPPED: the LAION encoder as run here does not reproduce the caches the runs were trained "
                         f"with (need {100 * SAME_TOP1:.0f}% same top caption, {100 * SAME_SET:.0f}% same four, 95% of "
                         "the stored clips compared). Caches made here would not be what the captioners saw.")


def cmd_drcap_check(args) -> None:
    out = Path(args.out_dir)
    retriever = DRCapRetriever(args.checkpoint, args.text_dir, device_of(args.device), args.workers)
    claim_folder(out, retriever.identity)
    ids, paths = queries(args.clotho_csv, "clotho", args.clotho_audio_dir, require_all=True)
    a = audio_embeddings(out, "audio_clotho_test", retriever, args.clotho_csv, ids, paths)
    df = pd.read_csv(args.clotho_csv)
    position = {clip: i for i, clip in enumerate(ids)}
    clips = [os.path.splitext(str(f))[0] for f in df["file_name"]]
    owner = np.array([position[c] for c in clips])
    captions = df["caption"].astype(str).tolist()
    logged = log_recall(args.log)
    result = {"clips": len(ids), "captions": len(captions), "log": os.path.abspath(args.log), "logged": logged}
    for label, pre in (("preprocessed", True), ("as_written", False)):
        retriever.preprocess_text = pre
        t = text_embeddings(out, f"check_text_clotho_test_{label}", retriever, args.clotho_csv, captions,
                            extra="" if pre else " (text as written)")
        result[label] = recall(a, t, owner)
    retriever.preprocess_text = True
    ours = result["preprocessed"]
    gaps = {d: abs(ours[d]["r10"] - logged[d]["r10"]) for d in logged}
    result["gap_r10"] = gaps
    result["passed"] = bool(max(gaps.values()) <= LOG_TOLERANCE)
    write_json(out / "check_drcap.json", result)
    for d in ("audio_to_caption", "caption_to_audio"):
        print(f"{d.replace('_', ' ')}: here r1 {ours[d]['r1']:.1f} r10 {ours[d]['r10']:.1f} "
              f"(text as written: r10 {result['as_written'][d]['r10']:.1f}); log r1 {logged[d]['r1']:.1f} "
              f"r10 {logged[d]['r10']:.1f}")
    if not result["passed"]:
        raise SystemExit(f"STOPPED: DRCap's CLAP as loaded here does not retrieve as its training log says (recall at "
                         f"10 off by {max(gaps.values()):.1f} points, more than {LOG_TOLERANCE}). Nothing was built with it.")
    print(f"DRCap check passed: recall at 10 within {max(gaps.values()):.1f} points of the log, both ways")


def require_check(out: Path, name: str) -> None:
    path = out / name
    if not path.is_file() or not json.loads(path.read_text()).get("passed"):
        raise SystemExit(f"no passed {path}: run the check first")


def check_of(retriever: str) -> str:
    return {"laion": "check_laion.json", "drcap": "check_drcap.json"}[retriever]


def cmd_clotho_train(args) -> None:
    require_check(Path(args.check_dir), check_of(args.retriever))
    out = Path(args.out_dir)
    retriever = make_retriever(args)
    claim_folder(out, retriever.identity)
    manifest = read_manifest(out)
    ds_csv = os.path.join(args.clotho_data, "train.csv")
    ds_ids, ds_captions = datastore(ds_csv, "clotho")
    d = text_embeddings(out, "ds-clotho", retriever, ds_csv, ds_captions)
    for split, audio_dir in (("train", args.audio_train), ("val", args.audio_val), ("test", args.audio_test)):
        name = f"retrieved_top{K}_{split}.json"
        if (out / name).is_file() and name in manifest:
            print(f"=== {name}: kept")
            continue
        csv = os.path.join(args.clotho_data, f"{split}.csv")
        ids, paths = queries(csv, "clotho", audio_dir, require_all=True)
        q = audio_embeddings(out, f"audio_clotho_{split}", retriever, csv, ids, paths)
        cache = make_cache(ids, q, ds_ids, ds_captions, d, "train" if split == "train" else "eval")
        save_cache(out, name, cache, manifest, {"queries": os.path.abspath(csv), "datastore": os.path.abspath(ds_csv),
                                                "retriever": retriever.identity, "rule": retriever.rule})


def cmd_audiocaps_eval(args) -> None:
    require_check(Path(args.check_dir), check_of(args.retriever))
    out = Path(args.out_dir)
    retriever = make_retriever(args)
    claim_folder(out, retriever.identity)
    manifest = read_manifest(out)
    stores = {"ac": args.ac_train_csv, "clotho": os.path.join(args.clotho_data, "train.csv")}
    built = {}
    for ds, csv in stores.items():
        ds_ids, ds_captions = datastore(csv, DATASTORES[ds])
        built[ds] = (ds_ids, ds_captions, text_embeddings(out, f"ds-{ds}", retriever, csv, ds_captions))
    for split in ("val", "test"):
        csv = os.path.join(args.ac_data, f"{split}.csv")
        ids, paths = queries(csv, "audiocaps", args.audio_dir, require_all=True)
        q = audio_embeddings(out, f"audio_audiocaps_{split}", retriever, csv, ids, paths)
        for ds, (ds_ids, ds_captions, d) in built.items():
            name = f"retrieved_top{K}_ds-{ds}_{split}.json"
            if (out / name).is_file() and name in manifest:
                print(f"=== {name}: kept")
                continue
            cache = make_cache(ids, q, ds_ids, ds_captions, d, "eval")
            save_cache(out, name, cache, manifest, {"queries": os.path.abspath(csv), "datastore": os.path.abspath(stores[ds]),
                                                    "retriever": retriever.identity, "rule": retriever.rule})


def make_retriever(args):
    device = device_of(args.device)
    if args.retriever == "laion":
        return LaionRetriever(args.clap_model, device, args.workers)
    return DRCapRetriever(args.checkpoint, args.text_dir, device, args.workers)


def cmd_audiocaps(args) -> None:
    if args.retriever != "drcap":
        raise SystemExit("the LAION training caches exist already (features_unfused); this builds DRCap's")
    require_check(Path(args.check_dir), "check_drcap.json")
    out = Path(args.out_dir)
    if out.resolve() == Path(args.like_cache_dir).resolve():
        raise SystemExit("--out_dir is the LAION caches' folder")
    retriever = make_retriever(args)
    claim_folder(out, retriever.identity)
    manifest = read_manifest(out)
    train_csv = os.path.join(args.data_dir, "train.csv")
    ds_ids, ds_captions = datastore(train_csv, "audiocaps")
    d = text_embeddings(out, "ds-ac", retriever, train_csv, ds_captions)
    for split in ("train", "val", "test"):
        name = f"retrieved_top{K}_{split}.json"
        like = json.loads(Path(args.like_cache_dir, name).read_text())
        if (out / name).is_file() and name in manifest:
            print(f"=== {name}: kept")
            continue
        csv = os.path.join(args.data_dir, f"{split}.csv")
        ids, paths = queries(csv, "audiocaps", args.audio_dir, require_all=False)
        if set(ids) != set(like):
            raise SystemExit(f"{split}: {len(set(like) - set(ids))} clips of the LAION caches have no audio here and "
                             f"{len(set(ids) - set(like))} are not in them. The new captioners must train on the same "
                             f"clips as the LAION ones; nothing was written for {split}.")
        q = audio_embeddings(out, f"audio_audiocaps_{split}", retriever, csv, ids, paths)
        cache = make_cache(ids, q, ds_ids, ds_captions, d, "train" if split == "train" else "eval")
        save_cache(out, name, cache, manifest, {"queries": os.path.abspath(csv), "datastore": os.path.abspath(train_csv),
                                                "retriever": retriever.identity, "rule": retriever.rule})


def cmd_clotho(args) -> None:
    out = Path(args.out_dir)
    if args.retriever == "laion":
        require_check(out, "check_laion.json")
    else:
        require_check(out, "check_drcap.json")
    retriever = make_retriever(args)
    claim_folder(out, retriever.identity)
    manifest = read_manifest(out)
    stores = {"clotho": os.path.join(args.clotho_data, "train.csv"), "ac": args.ac_train_csv}
    built = {}
    for ds, csv in stores.items():
        ds_ids, ds_captions = datastore(csv, DATASTORES[ds])
        built[ds] = (ds_ids, ds_captions, text_embeddings(out, f"ds-{ds}", retriever, csv, ds_captions))
    for split, audio_dir in (("val", args.audio_val), ("test", args.audio_test)):
        csv = os.path.join(args.clotho_data, f"{split}.csv")
        ids, paths = queries(csv, "clotho", audio_dir, require_all=True)
        q = audio_embeddings(out, f"audio_clotho_{split}", retriever, csv, ids, paths)
        for ds, (ds_ids, ds_captions, d) in built.items():
            name = f"retrieved_top{K}_ds-{ds}_{split}.json"
            if (out / name).is_file() and name in manifest:
                print(f"=== {name}: kept")
                continue
            cache = make_cache(ids, q, ds_ids, ds_captions, d, "eval")
            save_cache(out, name, cache, manifest, {"queries": os.path.abspath(csv), "datastore": os.path.abspath(stores[ds]),
                                                    "retriever": retriever.identity, "rule": retriever.rule})


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Retrieval caches for the stage 3 captioners on Clotho.")
    sub = p.add_subparsers(dest="command", required=True)

    def common(q, retriever_choice=True):
        if retriever_choice:
            q.add_argument("--retriever", required=True, choices=["laion", "drcap"])
        q.add_argument("--clap_model", default=LAION_MODEL)
        q.add_argument("--checkpoint", default=None, help="DRCap's best_model.pt")
        q.add_argument("--text_dir", default=None, help="roberta-base tokenizer and config (drcap_clap --download)")
        q.add_argument("--out_dir", required=True)
        q.add_argument("--workers", type=int, default=8)
        q.add_argument("--device", default=None)

    q = sub.add_parser("laion-check")
    common(q, retriever_choice=False)
    q.add_argument("--like_cache_dir", required=True, help="The LAION caches the runs trained with (features_unfused)")
    q.add_argument("--audio_dir", required=True, help="AudioCaps audio")
    q.add_argument("--test_csv", default="data/paper_split/test.csv")
    q.add_argument("--train_csv", default="data/paper_split/train.csv")

    q = sub.add_parser("drcap-check")
    common(q, retriever_choice=False)
    q.add_argument("--log", required=True, help="logging/output.txt next to the checkpoint")
    q.add_argument("--clotho_csv", required=True, help="Clotho evaluation captions (CLOTHO_DATA/test.csv)")
    q.add_argument("--clotho_audio_dir", required=True)

    q = sub.add_parser("audiocaps")
    common(q)
    q.add_argument("--check_dir", required=True, help="Where drcap-check wrote check_drcap.json")
    q.add_argument("--like_cache_dir", required=True, help="The LAION caches: the clips must be the same")
    q.add_argument("--audio_dir", required=True)
    q.add_argument("--data_dir", default="data/paper_split")

    q = sub.add_parser("clotho")
    common(q)
    q.add_argument("--clotho_data", required=True, help="The caption files of clotho-prepare (train/val/test.csv)")
    q.add_argument("--audio_val", required=True)
    q.add_argument("--audio_test", required=True)
    q.add_argument("--ac_train_csv", default="data/paper_split/train.csv")

    q = sub.add_parser("clotho-train")
    common(q)
    q.add_argument("--check_dir", required=True, help="Where the retriever's check was written (check_<retriever>.json)")
    q.add_argument("--clotho_data", required=True, help="The caption files of clotho-prepare (train/val/test.csv)")
    q.add_argument("--audio_train", required=True, help="Clotho development audio")
    q.add_argument("--audio_val", required=True)
    q.add_argument("--audio_test", required=True)

    q = sub.add_parser("audiocaps-eval")
    common(q)
    q.add_argument("--check_dir", required=True, help="Where the retriever's check was written (check_<retriever>.json)")
    q.add_argument("--clotho_data", required=True, help="The caption files of clotho-prepare (train.csv: ds-clotho)")
    q.add_argument("--audio_dir", required=True, help="AudioCaps audio")
    q.add_argument("--ac_data", default="data", help="The full AudioCaps sets: val.csv (495 clips), test.csv (975)")
    q.add_argument("--ac_train_csv", default="data/paper_split/train.csv")

    args = p.parse_args(argv)
    if getattr(args, "retriever", None) == "drcap" or args.command == "drcap-check":
        for option in ("checkpoint", "text_dir"):
            if not getattr(args, option):
                raise SystemExit(f"DRCap's CLAP needs --{option}")
    {"laion-check": cmd_laion_check, "drcap-check": cmd_drcap_check, "audiocaps": cmd_audiocaps,
     "clotho": cmd_clotho, "clotho-train": cmd_clotho_train, "audiocaps-eval": cmd_audiocaps_eval}[args.command](args)


if __name__ == "__main__":
    main()
