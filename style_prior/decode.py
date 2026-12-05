"""Decode a finished run with the style-prior swap, over a grid of settings.

    python -m style_prior.decode --run ~/scratch/recap/runs/<run> \
        --target_lm <lms>/short <lms>/long --prior none zero lm --prior_lm <lms>/all \
        --a 0.3 --b 0.3 0.6 --eos_bias -2 -1 1 2

The captioner is not retrained. Everything else about decoding is as in the
training job's own evaluation (3 beams, length penalty 0, up to 60 new
tokens), and the features, caches and labels are the run's own (see
run_settings.py).

Order of work, each step skipped when its result is already there:
  1. base      plain decoding. Its captions must be the ones the run's own
               evaluation wrote (preds_<set>.json). If they are not, the model
               is not seeing the run's inputs, and nothing else is decoded.
  2. length    the pure length control (--eos_bias), no language model.
  3. mask      the fusion's limit on which tokens can be chosen (--alpha), on
               its own, no language model. Decoded whenever a fusion is.
  4. fusion    every target LM x prior x a x b x length push (--push; 0 is
               no push, and the only value unless others are given).

Another dataset (--dataset clotho for a run trained on AudioCaps, --dataset
audiocaps for one trained on Clotho): the run's captioner on clips of a
dataset it was not trained on. There are no captions of the run's own to compare
with, so the inputs are checked in two other ways. The features come from
style_prior.clotho_features, which proves its encoder against the features
the run was trained on (style_prior.clotho_run checks the Clotho features a
Clotho captioner is trained on in the same way). And before anything is
decoded here, one of the run's
own evaluation sets (--home_check) is decoded plain and must give the run's
own captions, as in step 1. Runs with sound labels are not taken, and the
results need a folder of their own (--output_dir).

A run trained with retrieved captions also needs that dataset's caches
(--dataset_cache_dir, made by style_prior.retrieve) and which datastore to
retrieve from (--datastore: clotho, the Clotho development captions, or ac,
the AudioCaps training captions). The caches must come from the retriever the
run was trained with (retriever.txt there against retriever.txt or clap.txt
in the run's own cache folder), and every clip must have its entry. The
prompt is then built as in training: the first K captions of the entry.

Writes only into <run>/style_prior/ (or --output_dir):
    inputs.txt                                    what the results were made with
    base/preds_<set>.json, metrics_<set>.json
    length/preds_<set>_eos<bias>.json, metrics_...
    mask/preds_<set>_alpha<alpha>.json, metrics_...
    <target LM>/<prior>/lms.json, preds_<set>_a<a>_b<b>[_eos<push>].json, metrics_...
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Callable, Optional

import h5py
import numpy as np
import pandas as pd
import torch

from data.access_id import DATASETS, build_access_id_column
from evaluate import _build_prompt_ids, clean_prediction, generate_caption
from model.device import best_device
from model.prefix_lm import AudioPrefixConfig, load_captioner
from retrieval.prompt_builder import (GENERATION_STOP_STRINGS, build_prompt, checkpoint_retrieval_k,
                                      checkpoint_sound_labels, first_k, select_sound_labels)
from style_prior import retrieve, run_settings
from style_prior.fusion import (EosBiasLogitsProcessor, LMScorer, PlausibleOnlyLogitsProcessor,
                                PriorSwapLogitsProcessor, WithProcessor, ZeroAudioScorer)
from style_prior.lm_format import check_compatible, lm_prefix_ids, load_tokenizer, read_info, run_start_id
from style_prior.lm_utils import load_style_lm
from style_prior.summarize import fmt, fusion_stem

REPO = Path(__file__).resolve().parent.parent

# As in the training job's evaluation (evaluate.py defaults).
NUM_BEAMS = 3
MAX_NEW_TOKENS = 60
LENGTH_PENALTY = 0.0
MAX_PROMPT_LENGTH = 126
DATASET = "audiocaps"       # the dataset a run was trained and evaluated on, unless its features folder says otherwise
DEFAULT_SETS = ["val:data/paper_split/val.csv:val", "test:data/paper_split/test.csv:test"]
MAX_DIFFERENT = 0.05        # share of clips whose base caption may differ from the run's own
PRIORS = ("none", "zero", "lm")

# make_processor(feature shape, position of the first generated token) -> a logits processor
ProcessorFactory = Callable[[tuple, int], object]


def evaluation_start_id(model, tokenizer) -> int:
    """The decoder start token, exactly as evaluate.py picks it."""
    if model.config.decoder_start_token_id is not None:
        return model.config.decoder_start_token_id
    return tokenizer.bos_token_id or tokenizer.eos_token_id


def parse_sets(specs: list[str]) -> list[tuple[str, str, str]]:
    sets = []
    for spec in specs:
        parts = spec.split(":")
        if len(parts) != 3 or not all(parts):
            raise SystemExit(f"--sets takes name:csv:split (got {spec!r})")
        sets.append(tuple(parts))
    if len({name for name, _, _ in sets}) != len(sets):
        raise SystemExit("two evaluation sets share a name")
    return sets


@dataclass
class OtherDataset:
    """Clips of a dataset the run was not trained on, with features made for
    them by style_prior.clotho_features (Clotho clips) or by the feature job
    (AudioCaps clips, for a Clotho captioner), and, for a run with retrieval,
    caches made for them by style_prior.retrieve."""
    name: str
    feat_dir: str
    cache_dir: Optional[str] = None
    datastore: Optional[str] = None
    cache_k: int = 0

    def features(self, split: str) -> str:
        return f"{self.feat_dir}/{self.name}_{split}.hdf5"

    @property
    def retrieves(self) -> bool:
        return self.cache_dir is not None

    def cache(self, split: str) -> str:
        return f"{self.cache_dir}/retrieved_top{self.cache_k}_ds-{self.datastore}_{split}.json"

    def encoder(self) -> str:
        """What the features folder says it was made with: features.txt (style_prior.clotho_features,
        with the variant), or encoder.txt (the feature job, whole 10 s clips)."""
        for name in ("features.txt", "encoder.txt"):
            path = Path(self.feat_dir, name)
            if path.is_file():
                return path.read_text().strip()
        raise SystemExit(f"{self.feat_dir} has no features.txt (style_prior.clotho_features) and no encoder.txt "
                         "(the feature job), so what made its features is unknown")

    def require_encoder_of(self, home_feat_dir: str) -> None:
        """These features were checked against one features folder when they
        were made. Stop unless the run was trained on features made the same way."""
        path = Path(home_feat_dir, "encoder.txt")
        if not path.is_file():
            raise SystemExit(f"{home_feat_dir} (the run's features) has no encoder.txt, so it cannot be told "
                             f"whether {self.feat_dir} was made with the same encoder")
        home = path.read_text().strip()
        if self.encoder() != home and not self.encoder().startswith(home + " variant="):
            raise SystemExit(f"{self.feat_dir} was made with '{self.encoder()}', but the run was trained on "
                             f"features made with '{home}'")


class Captioner:
    """A finished run, loaded once, and its inputs."""

    def __init__(self, inputs: run_settings.RunInputs, device: torch.device):
        self.inputs, self.device = inputs, device
        model_type = json.loads(Path(inputs.run_dir, "config.json").read_text()).get("model_type")
        if model_type == AudioPrefixConfig.model_type:
            raise SystemExit(f"{inputs.run_dir} is a prefix model (ARCH=prefix). This version handles the "
                             "cross-attention captioner only.")
        self.tokenizer = load_tokenizer(inputs.run_dir)
        self.model = load_captioner(inputs.run_dir).to(device)
        self.model.eval()
        self.start_id = evaluation_start_id(self.model, self.tokenizer)
        trained_with = run_start_id(inputs.run_dir, self.tokenizer)
        if trained_with != self.start_id:
            # Only when the tokenizer's bos token has id 0, which evaluate.py reads as "no bos token".
            raise SystemExit(f"{inputs.run_dir}: the decoder was trained with start token {trained_with} but "
                             f"evaluate.py decodes with {self.start_id}; a style LM cannot match both")
        self.eos_id = self.tokenizer.eos_token_id
        self.k = checkpoint_retrieval_k(self.model.config)
        self.labels_k, self.labels_min_prob = checkpoint_sound_labels(self.model.config)
        if (self.labels_k > 0) != (inputs.labels > 0):
            raise SystemExit(f"{inputs.run_dir}: settings.txt says LABELS={inputs.labels} but the checkpoint "
                             f"was trained with {self.labels_k} sound labels in the prompt")
        self.zero_audio = bool(getattr(self.model.config, "zero_audio", False))

    @property
    def prompt_has_more_than_base(self) -> bool:
        return self.labels_k > 0 or self.inputs.k > 0

    def decode_set(self, csv_path: str, split: str, make_processor: Optional[ProcessorFactory],
                   other: Optional[OtherDataset] = None) -> dict:
        """Captions for one evaluation set, in the format evaluate.py writes.

        The loop is evaluate.main's. The one difference is the logits
        processor that make_processor returns for each clip (None: plain
        decoding). With `other`, the clips are another dataset's: their
        features come from its folder, and nothing is retrieved for them.
        """
        df = build_access_id_column(pd.read_csv(csv_path), other.name if other else self.inputs.dataset)
        if "caption" not in df.columns:
            raise SystemExit(f"{csv_path} has no 'caption' column")
        references: dict[str, list[str]] = {}
        for access_id, caption in zip(df["access_id"].astype(str), df["caption"].astype(str)):
            references.setdefault(access_id, []).append(caption)
        if other:
            if self.labels_k > 0 or (self.inputs.k > 0) != other.retrieves:
                raise SystemExit(f"{self.inputs.run_dir}: its prompt and the inputs given for {other.name} do not "
                                 "match (sound labels are not supported there; retrieved captions need caches)")
            features_path, sound_labels = other.features(split), None
            if other.retrieves:
                cache_path = other.cache(split)
                cache = json.loads(Path(cache_path).read_text())
                lost = sorted(set(references) - set(cache))
                if lost:
                    raise SystemExit(f"{len(lost)} clips of {csv_path} have no entry in {cache_path}, e.g. {lost[0]}")
            else:
                cache_path = "(no retrieval)"
                cache = {access_id: [] for access_id in references}
        else:
            features_path, cache_path = self.inputs.features(split), self.inputs.cache(split)
            cache = json.loads(Path(cache_path).read_text())
            labels_path = self.inputs.labels_file(split)
            sound_labels = json.loads(Path(labels_path).read_text()) if self.labels_k > 0 else None

        predictions: dict[str, dict] = {}
        with h5py.File(features_path, "r") as h5f:
            available = set(h5f.keys())
            if other and set(references) - available:
                lost = sorted(set(references) - available)
                raise SystemExit(f"{len(lost)} clips of {csv_path} have no features in {features_path}, "
                                 f"e.g. {lost[0]}")
            for access_id in (a for a in references if a in available and a in cache):
                labels_for_prompt = None
                if sound_labels is not None:
                    if access_id not in sound_labels:
                        raise SystemExit(f"{access_id} has no sound labels in {labels_path}")
                    labels_for_prompt = select_sound_labels(sound_labels[access_id], self.labels_k,
                                                            self.labels_min_prob)
                prompt = build_prompt(first_k(cache[access_id], self.k), labels_for_prompt)
                prompt_ids = _build_prompt_ids(self.tokenizer, prompt, MAX_PROMPT_LENGTH)
                feats = np.asarray(h5f[access_id][()], dtype=np.float32)
                if self.zero_audio:
                    feats = np.zeros_like(feats)

                model = self.model
                if make_processor is not None:
                    model = WithProcessor(self.model, make_processor(feats.shape, 1 + len(prompt_ids)))
                raw, stop_reason = generate_caption(
                    model=model, tokenizer=self.tokenizer,
                    encoder_hidden=torch.from_numpy(feats).unsqueeze(0),
                    decoder_start_id=self.start_id, prompt_ids=prompt_ids, eos_id=self.eos_id,
                    max_new_tokens=MAX_NEW_TOKENS, num_beams=NUM_BEAMS, device=self.device,
                    length_penalty=LENGTH_PENALTY, return_stop_reason=True)
                raw = raw.strip().lower()
                cut = clean_prediction(raw, GENERATION_STOP_STRINGS)
                predictions[access_id] = {
                    "references": references[access_id], "prediction": cut, "raw_prediction": raw,
                    "stop_reason": stop_reason, "cut_by_postprocessing": cut != raw,
                }
        if not predictions:
            raise SystemExit(f"no clip of {csv_path} is in both {features_path} and {cache_path}")
        return predictions


# ---------- results folder ----------

def inputs_record(inputs: run_settings.RunInputs, sets: list[tuple[str, str, str]],
                  other: Optional[OtherDataset] = None, home_check: Optional[tuple[str, str, str]] = None) -> str:
    lines = [f"{key}={value}" for key, value in inputs.record().items()]
    if other:       # only then, so the record of a run's own dataset stays what it always was
        lines += [f"DATASET={other.name}", f"DATASET_FEAT_DIR={other.feat_dir}", f"DATASET_FEATURES={other.encoder()}",
                  "HOME_CHECK=" + ":".join(home_check)]
        if other.retrieves:     # likewise: folders of runs without retrieval keep their record
            lines += [f"DATASET_CACHE_DIR={other.cache_dir}", f"DATASTORE=ds-{other.datastore}",
                      f"RETRIEVER={retrieve.retriever_of(other.cache_dir)}"]
    lines += [f"SET_{name}={csv}:{split}" for name, csv, split in sets]
    lines.append(f"DECODING=beams {NUM_BEAMS}, length penalty {fmt(LENGTH_PENALTY)}, "
                 f"up to {MAX_NEW_TOKENS} new tokens")
    return "\n".join(lines) + "\n"


def guard_folder(out: Path, record: str) -> None:
    """Results in `out` belong to one set of inputs. Stop rather than add to
    results made with other inputs, or with inputs nobody recorded."""
    path = out / "inputs.txt"
    if path.is_file():
        if path.read_text() != record:
            raise SystemExit(f"{out} holds results made with other inputs.\n--- before\n{path.read_text()}"
                             f"--- now\n{record}Remove {out} (or pass --output_dir) to decode with the "
                             "inputs given now.")
    elif out.is_dir() and any(out.rglob("*.json")):
        raise SystemExit(f"{out} holds results but no inputs.txt, so what they were made with is unknown. "
                         f"Remove {out} and run again.")
    out.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        path.write_text(record)


def guard_lms(folder: Path, record: dict) -> None:
    """The same for one target LM and prior: results made with a retrained or
    different LM are not mixed with the ones made now."""
    path = folder / "lms.json"
    text = json.dumps(record, indent=2, sort_keys=True) + "\n"
    if path.is_file():
        if path.read_text() != text:
            raise SystemExit(f"{folder} holds results made with other language models or settings.\n"
                             f"--- before\n{path.read_text()}--- now\n{text}Remove {folder} to decode "
                             "with the ones given now.")
    elif folder.is_dir() and any(folder.glob("*.json")):
        raise SystemExit(f"{folder} holds results but no lms.json. Remove {folder} and run again.")
    folder.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        path.write_text(text)


def write_json(path: Path, data) -> None:
    """Written under another name first, so a job cut off halfway leaves no
    file that looks complete."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    os.replace(tmp, path)


def score(preds: Path, metrics: Path, train_csv: str, spice: bool) -> None:
    """The project's scorer, as the Slurm jobs call it."""
    tmp = metrics.with_name(metrics.name + ".tmp")
    cmd = [sys.executable, str(REPO / "score_predictions.py"), "--predictions", str(preds),
           "--output", str(tmp), "--train_csv", train_csv]
    if not spice:
        cmd.append("--skip_spice")
    subprocess.run(cmd, check=True)
    os.replace(tmp, metrics)


def differing(own: dict, new: dict) -> int:
    """Clips whose caption is not the same in both (as in the decode job)."""
    return sum(own[k]["prediction"] != new.get(k, {}).get("prediction") for k in own) + len(set(new) - set(own))


def verify_base(run_dir: str, name: str, preds: dict) -> bool:
    """True when plain decoding reproduces the run's own captions. A few clips
    may differ between GPU types (a near-tie between beams); more than 5%
    means the model was given other inputs than the run's."""
    own_path = Path(run_dir, f"preds_{name}.json")
    if not own_path.is_file():
        print(f"note: {own_path} not found, so the inputs cannot be verified for {name}")
        return True
    own = json.loads(own_path.read_text())
    differ = differing(own, preds)
    print(f"{name}: plain decoding reproduces the run's own captions for {len(own) - differ} of {len(own)} clips")
    return differ <= MAX_DIFFERENT * len(own)


# ---------- the grid ----------

def lm_record(lm_dir: str, info: dict) -> dict:
    keys = ("set", "n_captions", "base_model", "epochs", "best_epoch", "seed", "heldout_loss")
    return {"path": os.path.abspath(lm_dir), **{k: info.get(k) for k in keys}}


def fusion_grid(prior: str, a_values: list[float], b_values: list[float]) -> list[tuple[float, float]]:
    """(a, b) pairs for one prior. Without a prior a is 0; a = b = 0 is plain
    decoding, which the base step covers."""
    a_list = [0.0] if prior == "none" else sorted(set(a_values))
    pairs = [(a, b) for a in a_list for b in sorted(set(b_values)) if a > 0 or b > 0]
    if prior != "none":
        pairs = [(a, b) for a, b in pairs if a > 0]     # a = 0 with a prior is the 'none' prior
    return pairs


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Decode a finished run with the style-prior swap.")
    p.add_argument("--run", required=True, help="A finished run folder")
    p.add_argument("--sets", nargs="+", default=DEFAULT_SETS, help="name:csv:split of each evaluation set")
    p.add_argument("--target_lm", nargs="*", default=[], help="Style LM folders (the style wanted)")
    p.add_argument("--prior", nargs="*", default=["none"], choices=PRIORS,
                   help="Source prior: none, zero (the captioner with its audio set to zero), "
                        "lm (the LM given as --prior_lm)")
    p.add_argument("--prior_lm", default=None, help="Style LM folder trained on the captioner's training captions")
    p.add_argument("--a", type=float, nargs="*", default=[0.3], help="Weights of the source prior")
    p.add_argument("--b", type=float, nargs="*", default=[0.3, 0.6], help="Weights of the target LM")
    p.add_argument("--alpha", type=float, default=0.1,
                   help="A token can be chosen only when the captioner gives it at least this share "
                        "of its top token's probability")
    p.add_argument("--eos_bias", type=float, nargs="*", default=[],
                   help="Length control: values added to the log-probability of ending the caption")
    p.add_argument("--push", type=float, nargs="*", default=[0.0],
                   help="Length push inside the fusion: values added to the fused score of ending the "
                        "caption, together with the language models (0: none)")
    p.add_argument("--output_dir", default=None, help="Default: <run>/style_prior")
    p.add_argument("--dataset", default=None, choices=DATASETS,
                   help="The dataset of --sets [the run's own]. Another one than the run's own needs "
                        "--dataset_feat_dir, --home_check and --output_dir.")
    p.add_argument("--dataset_feat_dir", default=None,
                   help="Features of that other dataset, made by style_prior.clotho_features")
    p.add_argument("--dataset_cache_dir", default=None,
                   help="For a run with retrieval: that dataset's caches, made by style_prior.retrieve")
    p.add_argument("--datastore", default=None, choices=sorted(retrieve.DATASTORES),
                   help="Which of those caches: clotho (Clotho development captions) or ac (AudioCaps training captions)")
    p.add_argument("--home_check", default=None, metavar="NAME:CSV:SPLIT",
                   help="One of the run's own evaluation sets, decoded plain first: it must give the run's "
                        "own captions (preds_<name>.json)")
    p.add_argument("--scratch", default=os.environ.get("SCRATCH_RECAP"),
                   help="Where to look for folders the run recorded on another machine")
    p.add_argument("--feat_dir", default=None, help="Use these features instead of the run's own (on purpose)")
    p.add_argument("--cache_dir", default=None)
    p.add_argument("--labels_dir", default=None)
    p.add_argument("--train_csv", default=None)
    p.add_argument("--spice", action="store_true", help="Also compute SPICE (slow)")
    p.add_argument("--no_score", action="store_true", help="Write captions only")
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    priors = list(dict.fromkeys(args.prior))
    if any(x < 0 for x in args.a + args.b):
        raise SystemExit("--a and --b are 0 or more")
    if "lm" in priors and not args.prior_lm:
        raise SystemExit("--prior lm needs --prior_lm")
    if args.target_lm and not args.b:
        raise SystemExit("--target_lm needs at least one --b")
    pushes = sorted(set(args.push), key=lambda x: (x != 0, -x))      # no push first, then the weakest
    if args.target_lm and not pushes:
        raise SystemExit("--push needs at least one value (0 for no push)")
    names = [Path(d.rstrip("/")).name for d in args.target_lm]
    if args.target_lm and not priors:
        raise SystemExit("--prior needs at least one of: " + ", ".join(PRIORS))
    if not 0.0 < args.alpha <= 1.0:
        raise SystemExit("--alpha is above 0 and at most 1")
    reserved = {"base", "length", "mask"}
    if len(set(names)) != len(names) or reserved & set(names):
        raise SystemExit(f"target LM folders need distinct names other than {sorted(reserved)} (got {names})")

    sets = parse_sets(args.sets)
    inputs = run_settings.resolve(args.run, scratch=args.scratch, feat_dir=args.feat_dir,
                                  cache_dir=args.cache_dir, labels_dir=args.labels_dir,
                                  train_csv=args.train_csv)
    for note in inputs.notes:
        print("note:", note)
    other = home = None
    dataset = args.dataset or inputs.dataset
    if args.dataset_feat_dir and dataset == inputs.dataset:
        raise SystemExit(f"--dataset_feat_dir is for another dataset than the run's own, but {inputs.run_dir} was "
                         f"trained on {inputs.dataset} and --dataset is {dataset}")
    if dataset != inputs.dataset:
        for option in ("dataset_feat_dir", "home_check", "output_dir"):
            if not getattr(args, option):
                raise SystemExit(f"--dataset {dataset} is not the run's own dataset: it needs --{option}")
        other = OtherDataset(dataset, args.dataset_feat_dir.rstrip("/"))
        other.require_encoder_of(inputs.feat_dir)
        if inputs.k > 0:
            if not (args.dataset_cache_dir and args.datastore):
                raise SystemExit(f"{inputs.run_dir} was trained with {inputs.k} retrieved captions in its prompt: "
                                 f"decoding {dataset} needs --dataset_cache_dir and --datastore")
            if inputs.cache_variant:
                raise SystemExit(f"{inputs.run_dir} was trained on '{inputs.cache_variant}' caches; style_prior.retrieve "
                                 "makes plain top-k caches only")
            home_retriever = retrieve.retriever_of(inputs.cache_dir)
            their_retriever = retrieve.retriever_of(args.dataset_cache_dir)
            if home_retriever is None or home_retriever != their_retriever:
                raise SystemExit(f"{args.dataset_cache_dir} was made with retriever '{their_retriever}', but the run was "
                                 f"trained on caches made with '{home_retriever}' ({inputs.cache_dir}). A captioner is "
                                 "decoded only with its own retriever.")
            other = OtherDataset(dataset, args.dataset_feat_dir.rstrip("/"),
                                 args.dataset_cache_dir.rstrip("/"), args.datastore, inputs.cache_k)
        elif args.dataset_cache_dir or args.datastore:
            raise SystemExit(f"{inputs.run_dir} was trained without retrieval: --dataset_cache_dir and --datastore "
                             "do not apply")
        home, = parse_sets([args.home_check])
        if not Path(inputs.run_dir, f"preds_{home[0]}.json").is_file():
            raise SystemExit(f"{inputs.run_dir} has no preds_{home[0]}.json to check plain decoding against")
        if Path(args.output_dir).resolve() == Path(inputs.run_dir, "style_prior").resolve():
            raise SystemExit(f"{args.output_dir} holds the results on the run's own dataset; give "
                             f"{dataset} its own --output_dir")
    elif args.dataset_feat_dir or args.home_check or args.dataset_cache_dir or args.datastore:
        raise SystemExit("--dataset_feat_dir, --home_check, --dataset_cache_dir and --datastore go with a --dataset "
                         "other than the run's own")
    needed = [f for _, csv, split in sets for f in ([csv, other.features(split)] + ([other.cache(split)]
                                                                                    if other.retrieves else [])
                                                    if other else [csv, *inputs.needed(split)])]
    if home:
        needed += [home[1], *inputs.needed(home[2])]
    for f in needed:
        if not os.path.isfile(f):
            raise SystemExit(f"missing {f}")
    out = Path(args.output_dir) if args.output_dir else Path(inputs.run_dir, "style_prior")
    print(f"run: {inputs.run_dir}")
    print(f"K={inputs.k} features: {inputs.feat_dir}  caches: {inputs.cache_dir}  "
          f"labels: {f'{inputs.labels} from {inputs.labels_dir}' if inputs.labels else 'none'}")
    if other:
        print(f"dataset: {other.name}  features: {other.feat_dir} ({other.encoder()})")
        if other.retrieves:
            print(f"retrieval: {other.cache_dir}, datastore ds-{other.datastore} "
                  f"({retrieve.retriever_of(other.cache_dir)})")
    print(f"results: {out}")

    device = torch.device(args.device) if args.device else best_device()
    captioner = Captioner(inputs, device)
    if other and captioner.labels_k > 0:
        raise SystemExit(f"{inputs.run_dir} was trained with sound labels in its prompt. This version decodes "
                         f"{other.name} with runs that have none.")
    trained_rag = bool(getattr(captioner.model.config, "rag", False))
    if other and trained_rag != other.retrieves:
        raise SystemExit(f"{inputs.run_dir}: settings.txt says K={inputs.k}, but the checkpoint was trained "
                         f"{'with' if trained_rag else 'without'} retrieved captions")
    tokenizer = captioner.tokenizer
    prefix = lm_prefix_ids(tokenizer, captioner.start_id)
    # Every language model is checked now, before the first caption is decoded.
    for lm_dir in [*args.target_lm, *([args.prior_lm] if "lm" in priors and args.target_lm else [])]:
        check_compatible(lm_dir, read_info(lm_dir), tokenizer, captioner.start_id)
    if args.target_lm and "zero" in priors and captioner.zero_audio:
        raise SystemExit(f"{inputs.run_dir} is a no-audio control: its audio is zero already, so the 'zero' "
                         "prior would subtract the captioner from itself")
    guard_folder(out, inputs_record(inputs, sets, other, home))

    if other:
        # 0. The model and its inputs are the run's own: one of its evaluation sets, decoded plain.
        name, csv, split = home
        marker = out / "home_check.json"
        if marker.is_file():
            print(f"=== skip the home check on {name} (done)")
        else:
            print(f"=== home check: plain decoding of the run's own {name} set  {time.strftime('%T')}", flush=True)
            preds = captioner.decode_set(csv, split, None)
            if not verify_base(inputs.run_dir, name, preds):
                raise SystemExit(
                    f"STOPPED: plain decoding does not give the run's own captions for {name}, so the model is "
                    f"not seeing the inputs it was trained and evaluated with. Used: features {inputs.feat_dir}, "
                    f"caches {inputs.cache_dir}. Nothing of {other.name} was decoded.")
            write_json(marker, {"set": name, "csv": csv, "split": split, "clips": len(preds)})

    def run_config(folder: Path, stem: str, label: str, make_processor: Optional[ProcessorFactory]) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for name, csv, split in sets:
            suffix = f"_{stem}" if stem else ""
            preds_path, metrics_path = folder / f"preds_{name}{suffix}.json", folder / f"metrics_{name}{suffix}.json"
            done = metrics_path if not args.no_score else preds_path
            if done.is_file():
                print(f"=== skip {label} / {name} (done)")
                continue
            if preds_path.is_file():
                preds = json.loads(preds_path.read_text())
            else:
                print(f"=== {label} / {name}  {time.strftime('%T')}", flush=True)
                began = time.time()
                preds = captioner.decode_set(csv, split, make_processor, other)
                took = time.time() - began
                print(f"    {len(preds)} clips in {took:.0f} s ({took / len(preds):.2f} s per clip)", flush=True)
            if make_processor is None and not other and not verify_base(inputs.run_dir, name, preds):
                # Leave nothing a later job could take for valid results.
                preds_path.unlink(missing_ok=True)
                if not any(out.rglob("*.json")):
                    (out / "inputs.txt").unlink(missing_ok=True)
                raise SystemExit(
                    f"STOPPED: plain decoding does not give the run's own captions for {name}, so the model "
                    f"is not seeing the inputs it was trained and evaluated with. Used: features "
                    f"{inputs.feat_dir}, caches {inputs.cache_dir}, labels {inputs.labels_dir or 'none'}. "
                    "Nothing was scored for these captions.")
            if not preds_path.is_file():
                write_json(preds_path, preds)
            if not args.no_score:
                score(preds_path, metrics_path, inputs.train_csv, args.spice)

    # 1. Plain decoding, and the check that the inputs are the run's own.
    run_config(out / "base", "", "base", None)

    # 2. The length control.
    for bias in sorted(set(args.eos_bias)):
        if bias == 0:
            continue
        run_config(out / "length", f"eos{fmt(bias)}", f"length control, eos bias {fmt(bias)}",
                   lambda shape, start, bias=bias: EosBiasLogitsProcessor(captioner.eos_id, bias))

    if not args.target_lm:
        print("=== all done (no target LM given)")
        return

    # 3. The limit on which tokens can be chosen, on its own.
    run_config(out / "mask", f"alpha{fmt(args.alpha)}", f"allowed tokens only, alpha {fmt(args.alpha)}",
               lambda shape, start: PlausibleOnlyLogitsProcessor(args.alpha, captioner.eos_id))

    # 4. Fusion.
    prior_lm = prior_info = None
    if "lm" in priors:
        prior_lm, _, prior_info = load_style_lm(args.prior_lm, device)
    if "zero" in priors and captioner.prompt_has_more_than_base:
        print("note: this run's prompt holds retrieved captions or sound labels. The 'zero' prior keeps that "
              "prompt and drops only the audio, so what it removes is the habit of prompt and decoder together.")

    for lm_dir, lm_name in zip(args.target_lm, names):
        target_lm, _, target_info = load_style_lm(lm_dir, device)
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
                def make(shape, start, a=a, b=b, push=push, prior=prior, target_lm=target_lm):
                    source = None
                    if prior == "zero":
                        source = ZeroAudioScorer(captioner.model, shape)
                    elif prior == "lm":
                        source = LMScorer(prior_lm, prefix, start)
                    target = LMScorer(target_lm, prefix, start) if b > 0 else None
                    return PriorSwapLogitsProcessor(captioner.eos_id, target=target, prior=source, a=a, b=b,
                                                    alpha=args.alpha, eos_bias=push)
                run_config(folder, fusion_stem(a, b, push),
                           f"{lm_name} / prior {prior} / a={fmt(a)} b={fmt(b)}" + (f" push={fmt(push)}" if push else ""),
                           make)
        del target_lm
    print(f"=== all done  {time.strftime('%c')}")


if __name__ == "__main__":
    main()
