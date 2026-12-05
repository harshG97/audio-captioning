"""Which features, caches and sound labels a finished run was trained and
evaluated with, read from the run's own settings.txt.

Same rules as scripts/phoenix_decode.sbatch. FEAT_DIR, CACHE_DIR and
LABELS_DIR in the environment are deliberately not read: they are set for
training jobs all the time, and one left over in the shell would silently
feed this model another run's inputs. Other folders are used only when
passed in explicitly.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

RUN_FILES = ("model.safetensors", "config.json", "settings.txt")
DATASETS = ("audiocaps", "clotho")     # as data.access_id.DATASETS; this module imports nothing from the project
DATASET_FILE = "dataset.txt"           # in a run's features folder: the dataset its clips are from (default audiocaps)


def read_settings(run_dir: str) -> dict[str, str]:
    """settings.txt holds KEY=VALUE pairs, one or several to a line; a key
    given twice keeps its last value."""
    path = Path(run_dir, "settings.txt")
    if not path.is_file():
        raise SystemExit(f"{run_dir} has no settings.txt: not a finished run")
    settings: dict[str, str] = {}
    for item in path.read_text().split():
        key, sep, value = item.partition("=")
        if sep and key:
            settings[key] = value
    return settings


@dataclass
class RunInputs:
    run_dir: str
    k: int
    cache_k: int
    cache_variant: str
    labels: int
    feat_dir: str
    cache_dir: str
    labels_dir: Optional[str]
    train_csv: str
    notes: list[str] = field(default_factory=list)
    dataset: str = "audiocaps"      # the dataset the run was trained and evaluated on


    def features(self, split: str) -> str:
        return f"{self.feat_dir}/audiocaps_{split}.hdf5"

    def cache(self, split: str) -> str:
        """As in the training job: no retrieval reads the empty cache."""
        if self.k > 0:
            return f"{self.cache_dir}/retrieved_top{self.cache_k}{self.cache_variant}_{split}.json"
        return f"{self.feat_dir}/empty_{split}.json"

    def labels_file(self, split: str) -> Optional[str]:
        return f"{self.labels_dir}/labels_{split}.json" if self.labels else None

    def needed(self, split: str) -> list[str]:
        files = [self.features(split), self.cache(split)]
        if self.labels:
            files.append(self.labels_file(split))
        return files

    def record(self) -> dict[str, str]:
        return {"FEAT_DIR": self.feat_dir, "CACHE_DIR": self.cache_dir,
                "LABELS_DIR": self.labels_dir or "", "TRAIN_CSV": self.train_csv}


def dataset_of(feat_dir: str) -> str:
    """The dataset a run's clips are from. A features folder made for Clotho
    captioners (style_prior.clotho_run) says so in dataset.txt, whose first
    word is the dataset; its files keep the names the training job reads
    (audiocaps_<split>.hdf5). Every other folder holds AudioCaps clips."""
    path = Path(feat_dir, DATASET_FILE)
    if not path.is_file():
        return "audiocaps"
    words = path.read_text().split()
    if not words or words[0] not in DATASETS:
        raise SystemExit(f"{path} says {path.read_text().strip()!r}; its first word must be one of {DATASETS}")
    return words[0]


def _folder(what: str, given: Optional[str], recorded: str, run_dir: str, scratch: str, notes: list[str]) -> str:
    """A folder the run recorded, or the one given now. A run made on another
    machine recorded that machine's paths: then the folder of the same name
    under `scratch` is used, and a note says so."""
    if given:
        return given.rstrip("/")
    if not recorded:
        raise SystemExit(f"{run_dir}/settings.txt does not record {what}; pass --{what.lower()}")
    if os.path.isdir(recorded):
        return recorded.rstrip("/")
    here = os.path.join(scratch, os.path.basename(recorded.rstrip("/")))
    if not os.path.isdir(here):
        raise SystemExit(f"{what}: neither {recorded} (recorded by the run) nor {here} exists; "
                         f"pass --{what.lower()}")
    notes.append(f"{what} {recorded} (recorded by the run) is not on this machine; using {here}")
    return here


def train_csv_of(run_dir: str, given: Optional[str] = None) -> str:
    """The run's training captions: <DATA_DIR>/train.csv, or the file given."""
    if not given:
        data_dir = read_settings(run_dir).get("DATA_DIR")
        if not data_dir:
            raise SystemExit(f"{run_dir}/settings.txt does not record DATA_DIR; pass --train_csv")
        given = data_dir.rstrip("/") + "/train.csv"
    if not os.path.isfile(given):
        raise SystemExit(f"no {given} (the run's training captions); pass --train_csv")
    return given


def resolve(run_dir: str, scratch: Optional[str] = None, feat_dir: Optional[str] = None,
            cache_dir: Optional[str] = None, labels_dir: Optional[str] = None,
            train_csv: Optional[str] = None) -> RunInputs:
    """The inputs of a finished run. `scratch` is where to look for a folder
    the run recorded on another machine (default ~/scratch/recap)."""
    run_dir = run_dir.rstrip("/")
    for f in RUN_FILES:
        if not os.path.isfile(os.path.join(run_dir, f)):
            raise SystemExit(f"{run_dir} has no {f}: not a finished run")
    scratch = scratch or os.path.expanduser("~/scratch/recap")
    s = read_settings(run_dir)
    if not (s.get("K", "").isdigit() and s.get("CACHE_K", "").isdigit()):
        raise SystemExit(f"cannot read K and CACHE_K from {run_dir}/settings.txt")
    labels = s.get("LABELS") or "0"
    if not labels.isdigit():
        raise SystemExit(f"cannot read LABELS from {run_dir}/settings.txt (got {labels!r})")
    notes: list[str] = []
    feat = _folder("FEAT_DIR", feat_dir, s.get("FEAT_DIR", ""), run_dir, scratch, notes)
    cache = _folder("CACHE_DIR", cache_dir, s.get("CACHE_DIR", ""), run_dir, scratch, notes)
    lab_dir = None
    if int(labels) > 0:
        lab_dir = _folder("LABELS_DIR", labels_dir, s.get("LABELS_DIR") or s.get("FEAT_DIR", ""),
                          run_dir, scratch, notes)
    train_csv = train_csv_of(run_dir, train_csv)
    return RunInputs(run_dir=run_dir, k=int(s["K"]), cache_k=int(s["CACHE_K"]),
                     cache_variant=s.get("CACHE_VARIANT", ""), labels=int(labels), feat_dir=feat,
                     cache_dir=cache, labels_dir=lab_dir, train_csv=train_csv, notes=notes,
                     dataset=dataset_of(feat))


def main(argv=None) -> None:
    """Print a run's training CSV (the Slurm job builds the caption sets from
    it), or its features folder (the other-dataset features are checked
    against it)."""
    import argparse
    p = argparse.ArgumentParser(description="Print the training CSV or the features folder of a finished run.")
    p.add_argument("--run", required=True)
    p.add_argument("--train_csv", default=None, help="Use this file instead of the run's own")
    p.add_argument("--show", default="train_csv", choices=["train_csv", "feat_dir"])
    p.add_argument("--scratch", default=os.environ.get("SCRATCH_RECAP"),
                   help="Where to look for folders the run recorded on another machine")
    args = p.parse_args(argv)
    if args.show == "feat_dir":
        print(resolve(args.run, scratch=args.scratch, train_csv=args.train_csv).feat_dir)
    else:
        print(train_csv_of(args.run.rstrip("/"), args.train_csv))


if __name__ == "__main__":
    main()
