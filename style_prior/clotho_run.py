"""The folder a captioner trained on Clotho reads, and the recipe it is trained with.

    python -m style_prior.clotho_run inputs --clotho_data ~/scratch/recap/clotho \
        --features ~/scratch/recap/features_beats_clotho_first10 --like ~/scratch/recap/features_beats \
        --output_dir ~/scratch/recap/clotho_run_first10

    python -m style_prior.clotho_run recipe --from ~/scratch/recap/runs/c_paper_k0_beats-medium_s2 \
        --inputs ~/scratch/recap/clotho_run_first10 --seed 42

Stage 4 trains the K0 recipe on Clotho and decodes it on AudioCaps. The
captioner is trained by the main project's own training job
(scripts/phoenix_train.sbatch), unchanged, so nothing about training is
written again here. That job reads one folder in a fixed layout, made for
AudioCaps; `inputs` lays Clotho out in it:

    train.csv, val.csv, test.csv   Clotho development, validation and evaluation
                                   (style_prior.clotho_captions), with an access_id
                                   column: the clip id, so no AudioCaps column is needed
    audiocaps_<split>.hdf5         links to the Clotho features of that split
                                   (style_prior.clotho_features): the names the job reads
    empty_<split>.json             the no-retrieval caches, one empty entry per clip
    encoder.txt (and clap.txt)     copied from the features folder of the AudioCaps runs
                                   (--like), which the Clotho features were checked against
    dataset.txt                    "clotho variant=<v> ...": the files are Clotho clips
                                   (style_prior.run_settings reads it)

Checks, each a stop: the Clotho features were made with the encoder of --like
(features.txt against encoder.txt); every clip of each CSV has features and
no feature file holds other clips; the access ids read back from the written
CSV as they were written (pandas reads some names as numbers or as missing);
no training clip is in validation or evaluation (a name in both of those two
is kept: they are separate files, and Clotho has two such names). What is there already must be what would be
written now; otherwise it stops rather than change the inputs of a run that
may already be trained on them.

`recipe` prints the settings to train with, as shell lines for submit.sh:
those of a finished AudioCaps run on the paper split (--from), with the
folders and the seed replaced. Everything else that shapes training is set
to the training job's default, so nothing left in the shell can change it.
It stops if --from has settings beyond the K0 or KR recipe. For a run with
retrieved captions (K>0, such as a_paper_k3_beats-medium-drcap_s42), --caches
is the folder of Clotho training caches (style_prior.retrieve clotho-train):
it must be made with the reference run's retriever, and give every clip of
the three splits at least K captions, or it stops. The run is named after
--from with _paper_ replaced by _clotho_ (c_clotho_k0_beats-medium_s<seed>,
a_clotho_k3_beats-medium-drcap_s<seed>).
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path

from style_prior.run_settings import read_settings

SPLITS = ("train", "val", "test")
DATASET_FILE = "dataset.txt"
# What scripts/phoenix_train.sbatch writes to settings.txt for a run with default extras, in its order.
RECIPE_KEYS = ("K", "CACHE_K", "CACHE_VARIANT", "DATA_DIR", "FEAT_DIR", "CACHE_DIR", "EPOCHS", "BATCH", "LR",
               "PROMPT_DROPOUT", "PATIENCE", "SEED", "ENCODER_NAME", "DECODER_NAME", "XATTN", "TRAIN_DECODER")
REPLACED = ("DATA_DIR", "FEAT_DIR", "CACHE_DIR", "SEED")
# The training job's defaults for everything it records only when it is not the default.
DEFAULTS = {"ARCH": "xattn", "KEEP": "best", "SNAPSHOT_EVERY": "0", "CHECKPOINT_EVERY": "0", "RESUME_FROM": "",
            "LABELS": "0", "ZERO_AUDIO": "0", "LAYER_MERGE": "mix", "AUDIO_POOL": "4", "AUDIO_MERGE": "mean",
            "LORA_R": "16", "LORA_TARGETS": "all", "LORA_DROPOUT": "0.05", "PROJ_LR": "", "LORA_WARMUP": "0"}


# ---------- inputs ----------

def features_record(features: Path) -> dict:
    """features.txt of style_prior.clotho_features: 'beats <ckpt> pool=<n> variant=<v> dataset=clotho'."""
    path = features / "features.txt"
    if not path.is_file():
        raise SystemExit(f"{features} has no features.txt: not a folder made by style_prior.clotho_features")
    line = path.read_text().strip()
    head, sep, rest = line.partition(" variant=")
    fields = dict(item.partition("=")[::2] for item in rest.split())
    if not sep or "dataset" not in fields:
        raise SystemExit(f"{path} says '{line}', not '<encoder> variant=<v> dataset=<d>'")
    if fields["dataset"] != "clotho":
        raise SystemExit(f"{path}: these are {fields['dataset']} clips, not Clotho's")
    return {"encoder": head, "variant": rest.split()[0], "line": line}


def clip_ids(csv: Path) -> list[str]:
    """Clip ids of a Clotho caption file, in its order (one per clip)."""
    import pandas as pd
    from data.access_id import build_access_id_column
    df = pd.read_csv(csv)
    if "access_id" in df.columns:
        raise SystemExit(f"{csv} already has an access_id column: give the files of style_prior.clotho_captions")
    if not {"file_name", "caption"} <= set(df.columns):
        raise SystemExit(f"{csv} needs the columns file_name and caption")
    return list(dict.fromkeys(build_access_id_column(df[["file_name"]], "clotho")["access_id"].astype(str)))


def csv_text(csv: Path) -> tuple[str, list[str]]:
    """The caption file with the clip id as its first column, and the id of each row."""
    import pandas as pd
    from data.access_id import build_access_id_column
    df = build_access_id_column(pd.read_csv(csv), "clotho")
    df["access_id"] = df["access_id"].astype(str)
    return df[["access_id", "file_name", "caption"]].to_csv(index=False), df["access_id"].tolist()


def read_back(text: str) -> list:
    """The access ids as the training job's pandas will read them (None where it sees a missing value)."""
    import io
    import pandas as pd
    df = pd.read_csv(io.StringIO(text))
    return [None if pd.isna(x) else str(x) for x in df["access_id"]]


def hdf5_keys(path: Path) -> set[str]:
    import h5py
    with h5py.File(path, "r") as f:
        return set(f.keys())


def put(path: Path, text: str) -> str:
    """Write a file, or require that it already holds this text. Returns 'written' or 'kept'."""
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise SystemExit(f"{path} is not a plain file; remove it")
    if path.is_file():
        if path.read_text() != text:
            raise SystemExit(f"{path} differs from what would be written now. A run may already be trained on it: "
                             "build the inputs in another --output_dir, or remove this one if nothing was")
        return "kept"
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)
    return "written"


def link(path: Path, target: Path) -> str:
    """A symbolic link to target, or require that one is there already."""
    target = target.resolve()
    if path.is_symlink():
        if Path(os.readlink(path)) != target:
            raise SystemExit(f"{path} points to {os.readlink(path)}, not {target}; remove it")
        return "kept"
    if path.exists():
        raise SystemExit(f"{path} is a file, not a link to {target}; remove it")
    path.symlink_to(target)
    return "written"


def build_inputs(clotho_data: str, features: str, like: str, output_dir: str) -> dict:
    data, feats, home, out = Path(clotho_data), Path(features), Path(like), Path(output_dir)
    if out.resolve() in (feats.resolve(), home.resolve(), data.resolve()):
        raise SystemExit("--output_dir must be a folder of its own")
    record = features_record(feats)
    encoder_path = home / "encoder.txt"
    if not encoder_path.is_file():
        raise SystemExit(f"{home} has no encoder.txt: not the features folder of the AudioCaps runs")
    if record["encoder"] != encoder_path.read_text().strip():
        raise SystemExit(f"{feats} was made with '{record['encoder']}', but {home} with "
                         f"'{encoder_path.read_text().strip()}'")

    ids, texts = {}, {}
    for split in SPLITS:
        csv, h5 = data / f"{split}.csv", feats / f"clotho_{split}.hdf5"
        for f in (csv, h5):
            if not f.is_file():
                raise SystemExit(f"no {f} (style_prior/submit.sh clotho-trainset makes it)")
        ids[split] = clip_ids(csv)
        have = hdf5_keys(h5)
        if have != set(ids[split]):
            lost, extra = sorted(set(ids[split]) - have), sorted(have - set(ids[split]))
            raise SystemExit(f"{h5} does not hold the clips of {csv}: {len(lost)} without features"
                             + (f" (e.g. {lost[0]})" if lost else "") + f", {len(extra)} others"
                             + (f" (e.g. {extra[0]})" if extra else ""))
        texts[split], expected = csv_text(csv)
        back = read_back(texts[split])
        bad = [(w, g) for w, g in zip(expected, back) if w != g]
        if len(back) != len(expected):
            raise SystemExit(f"{csv}: {len(expected)} rows written, {len(back)} read back")
        if bad:
            raise SystemExit(f"{csv}: the clip id {bad[0][0]!r} reads back as {bad[0][1]!r}; the training job "
                             "would not find its features")
    # A name in training and in a set the run is evaluated on would mix the two. Validation and evaluation are
    # read from separate files, so a name in both (Clotho has two: different recordings under one name) is no harm.
    for a, b in (("train", "val"), ("train", "test")):
        shared = set(ids[a]) & set(ids[b])
        if shared:
            raise SystemExit(f"{len(shared)} clips are in both {a} and {b}, e.g. {sorted(shared)[0]}")
    shared = set(ids["val"]) & set(ids["test"])
    if shared:
        print(f"note: {len(shared)} names are in both val and test (separate files, so kept), e.g. {sorted(shared)[0]}")

    out.mkdir(parents=True, exist_ok=True)
    done = {}
    for split in SPLITS:
        done[f"{split}.csv"] = put(out / f"{split}.csv", texts[split])
        done[f"audiocaps_{split}.hdf5"] = link(out / f"audiocaps_{split}.hdf5", feats / f"clotho_{split}.hdf5")
        done[f"empty_{split}.json"] = put(out / f"empty_{split}.json",
                                          json.dumps({clip: [] for clip in ids[split]}, ensure_ascii=False, indent=2))
    for name in ("encoder.txt", "clap.txt"):
        if (home / name).is_file():
            done[name] = put(out / name, (home / name).read_text())
    done[DATASET_FILE] = put(out / DATASET_FILE,
                             f"clotho variant={record['variant']} features={feats.resolve()} captions={data.resolve()}\n"
                             "The audiocaps_<split>.hdf5 files are links to Clotho's features: the training job "
                             "reads those names. See style_prior/clotho_run.py.\n")
    return {"output_dir": str(out), "variant": record["variant"], "clips": {s: len(ids[s]) for s in SPLITS},
            "files": done}


# ---------- recipe ----------

def retriever_of(cache_dir: Path) -> str | None:
    """As style_prior.retrieve.retriever_of (kept here so this module needs no numpy)."""
    for name in ("retriever.txt", "clap.txt"):
        if (cache_dir / name).is_file():
            return (cache_dir / name).read_text().strip()
    return None


def check_caches(caches: Path, inputs: Path, k: int, cache_k: str, variant: str, retriever: str) -> None:
    """Every clip of the run's three splits has at least K retrieved captions, from the reference run's retriever.
    The training job keeps only clips with a cache entry, so a missing one would mean training on fewer clips."""
    if retriever_of(caches) != retriever:
        raise SystemExit(f"{caches} was made with retriever '{retriever_of(caches)}', but the reference run was "
                         f"trained on caches made with '{retriever}'")
    for split in ("train", "val", "test"):
        path = caches / f"retrieved_top{cache_k}{variant}_{split}.json"
        if not path.is_file():
            raise SystemExit(f"no {path}: style_prior/submit.sh retrieval-reverse-<retriever> makes it")
        cache = json.loads(path.read_text())
        clips = json.loads((inputs / f"empty_{split}.json").read_text())
        missing = [c for c in clips if c not in cache]
        short = [c for c in clips if c in cache and len(cache[c]) < k]
        if missing or short:
            raise SystemExit(f"{path}: {len(missing)} of the {len(clips)} clips of {split} have no entry"
                             + (f" (e.g. {missing[0]})" if missing else "") + f", {len(short)} fewer than {k} captions")


def recipe(reference: str, inputs: str, seed: int, runs_dir: str | None = None, caches: str | None = None) -> dict:
    """The settings to train a Clotho captioner with: the reference run's, with its folders and seed replaced.
    A reference with retrieved captions (K>0) needs caches of the same retriever for the Clotho clips."""
    ref = reference.rstrip("/")
    s = read_settings(ref)
    lines = [line for line in Path(ref, "settings.txt").read_text().splitlines() if line.strip()]
    keys = [line.partition("=")[0] for line in lines]
    if tuple(keys) != RECIPE_KEYS:
        extra = [k for k in keys if k not in RECIPE_KEYS]
        raise SystemExit(f"{ref}/settings.txt is not the K0 or KR recipe with default extras"
                         + (f": it also sets {', '.join(extra)}" if extra else f": its keys are {', '.join(keys)}"))
    folder = Path(inputs).resolve()
    if not (folder / DATASET_FILE).is_file() or (folder / DATASET_FILE).read_text().split()[:1] != ["clotho"]:
        raise SystemExit(f"{folder} is not a folder made by style_prior.clotho_run inputs (no {DATASET_FILE} "
                         "saying clotho)")
    k = int(s["K"])
    if k == 0 and caches:
        raise SystemExit(f"{ref} was trained without retrieval: --caches does not apply")
    if k > 0:
        if not caches:
            raise SystemExit(f"{ref} was trained with K={k} retrieved captions: give --caches, the training caches "
                             "of the Clotho clips made with its retriever")
        if s["CACHE_VARIANT"]:
            raise SystemExit(f"{ref} was trained on the caches variant '{s['CACHE_VARIANT']}'; stage 4 makes plain top-k ones")
        home = Path(s["CACHE_DIR"])
        if retriever_of(home) is None:
            raise SystemExit(f"{home} (the reference run's caches) has no retriever.txt or clap.txt")
        cache_dir = Path(caches).resolve()
        check_caches(cache_dir, folder, k, s["CACHE_K"], s["CACHE_VARIANT"], retriever_of(home))
    else:
        cache_dir = folder
    variant = next((w.partition("=")[2] for w in (folder / DATASET_FILE).read_text().split()
                    if w.startswith("variant=")), "")
    base = os.path.basename(ref).rsplit("_s", 1)[0]          # c_paper_k0_beats-medium_s2 -> c_paper_k0_beats-medium
    if "_paper_" not in base:
        raise SystemExit(f"{ref}: expected a run trained on the paper split (a name with _paper_)")
    name = base.replace("_paper_", "_clotho_", 1) + ("" if variant == "first10" else f"-{variant}") + f"_s{seed}"
    env = {key: s[key] for key in RECIPE_KEYS if key not in REPLACED}
    env.update(DATA_DIR=str(folder), FEAT_DIR=str(folder), CACHE_DIR=str(cache_dir), SEED=str(seed), RUN_NAME=name,
               LABELS_DIR=str(folder), **DEFAULTS,
               EVAL_SETS=f"val:{folder}/val.csv:val test:{folder}/test.csv:test")
    if runs_dir:
        env["RUNS_DIR"] = runs_dir
    expected = "\n".join(f"{key}={env[key]}" for key in RECIPE_KEYS)
    return {"env": env, "settings": expected, "run_name": name}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Inputs and recipe for a captioner trained on Clotho.")
    sub = p.add_subparsers(dest="what", required=True)
    i = sub.add_parser("inputs", help="Lay Clotho out in the folder the training job reads")
    i.add_argument("--clotho_data", required=True, help="Caption files of style_prior.clotho_captions")
    i.add_argument("--features", required=True, help="Clotho features of style_prior.clotho_features (one variant)")
    i.add_argument("--like", required=True, help="The features folder of the AudioCaps runs (encoder.txt)")
    i.add_argument("--output_dir", required=True)
    r = sub.add_parser("recipe", help="Print the settings to train with, as shell lines")
    r.add_argument("--from", dest="reference", required=True,
                   help="A finished AudioCaps run on the paper split: K0, or with retrieved captions (then --caches)")
    r.add_argument("--inputs", required=True, help="The folder made by 'inputs'")
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--runs_dir", default=None)
    r.add_argument("--caches", default=None, help="For a reference with retrieval: the Clotho training caches")
    r.add_argument("--settings", action="store_true", help="Print the settings.txt the run should get instead")
    args = p.parse_args(argv)
    if args.what == "inputs":
        made = build_inputs(args.clotho_data, args.features, args.like, args.output_dir)
        for name, how in made["files"].items():
            print(f"{how:8s} {Path(made['output_dir'], name)}")
        print(f"clips: " + ", ".join(f"{s} {n}" for s, n in made["clips"].items()) + f"  (variant {made['variant']})")
        return
    made = recipe(args.reference, args.inputs, args.seed, args.runs_dir, args.caches)
    if args.settings:
        print(made["settings"])
        return
    for key, value in made["env"].items():
        print(f"export {key}={shlex.quote(value)}")


if __name__ == "__main__":
    main(sys.argv[1:])
