"""Build the assets folder of the demo (see demo/assets.py) from finished runs.

    python -m demo.prepare_assets --audio_dir <AudioCaps wav folder> \
        --beats_checkpoint <BEATs .pt> --out <new folder>

It copies what the page loads (the two runs' weights, config and tokenizer,
and the BEATs checkpoint), then loads the models from the copy and captions
the example clips with them. Each example caption must be the one the run
itself wrote for that clip at the page's length penalty
(<run>/decode/preds_<split>_lp<p>.json); otherwise nothing is finished.
assets.json is written last.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import subprocess
from pathlib import Path

import torch

from demo.assets import NEEDED, RUN_FILES, load_models
from demo.audio import AudioError, load_audio
from demo.caption import describe
from demo.check_against_run import own_captions
from demo.models import read_encoder
from demo.settings import EXAMPLE_CLIPS, LENGTH_PENALTY, MODELS, RUNS
from model.device import best_device
from style_prior import run_settings


def code_version() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parent, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def base_model(folder: Path) -> dict:
    """{"base", "base_revision"} of a prefix run, whose checkpoint holds only the
    trained parts: the page downloads the rest by this name. {} for other runs."""
    config = json.loads((folder / "config.json").read_text())
    if "llm_name" not in config:
        return {}
    return {"base": config["llm_name"], "base_revision": config.get("llm_revision")}


def megabytes(folder: Path) -> float:
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()) / 1e6


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Build the demo's assets folder from finished runs.")
    p.add_argument("--runs", nargs="*", default=[], metavar="FOLDER=RUN",
                   help="Which run goes in which model folder (default: the runs in demo/settings.py, "
                        "under <scratch>/runs)")
    p.add_argument("--audio_dir", required=True, help="Folder of the AudioCaps wav files (<clip id>.wav)")
    p.add_argument("--beats_checkpoint", required=True, help="The BEATs .pt the features were made with")
    p.add_argument("--out", required=True, help="The assets folder to make (must not exist, or be empty)")
    p.add_argument("--clips", nargs="*", default=list(EXAMPLE_CLIPS), help="Example clips, in page order")
    p.add_argument("--length_penalty", type=float, default=LENGTH_PENALTY)
    p.add_argument("--split", default="test", help="The split the example clips are from")
    p.add_argument("--scratch", default=os.environ.get("SCRATCH_RECAP"))
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    folders = [folder for _, folder in MODELS]
    runs = dict(RUNS)
    for item in args.runs:
        folder, _, run = item.partition("=")
        if folder not in folders or not run:
            raise SystemExit(f"--runs takes FOLDER=RUN with FOLDER one of {folders} (got {item!r})")
        runs[folder] = run
    scratch = args.scratch or os.path.expanduser("~/scratch/recap")
    run_dirs = {f: (r.rstrip("/") if "/" in r else os.path.join(scratch, "runs", r)) for f, r in runs.items()}

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; remove it or give another --out")
    inputs = {f: run_settings.resolve(d, scratch=args.scratch) for f, d in run_dirs.items()}
    feat_dirs = {i.feat_dir for i in inputs.values()}
    if len(feat_dirs) != 1:
        raise SystemExit(f"the runs were trained on different features: {sorted(feat_dirs)}")
    recorded, pool = read_encoder(feat_dirs.pop())
    if os.path.basename(args.beats_checkpoint) != recorded:
        raise SystemExit(f"the runs' features were made with {recorded}, not "
                         f"{os.path.basename(args.beats_checkpoint)}")
    penalty = f"{args.length_penalty:g}"
    stored = {}
    for folder, i in inputs.items():
        if i.k > 0:
            raise SystemExit(f"{i.run_dir} was trained with retrieval (K={i.k}); the demo handles K=0 runs only")
        for f in NEEDED:
            if not os.path.isfile(os.path.join(i.run_dir, f)):
                raise SystemExit(f"{i.run_dir} has no {f}: not a finished run")
        path = own_captions(i.run_dir, args.split, penalty)
        if not path.is_file():
            raise SystemExit(f"{path} not found: the run has no captions at length penalty {penalty} to "
                             "hold the examples against")
        stored[folder] = json.loads(path.read_text())
    for clip in args.clips:
        if not os.path.isfile(os.path.join(args.audio_dir, f"{clip}.wav")):
            raise SystemExit(f"no {clip}.wav in {args.audio_dir}")
        for folder in folders:
            if clip not in stored[folder]:
                raise SystemExit(f"{clip} is not among the {args.split} captions of {run_dirs[folder]}")

    # Copy what the page loads.
    for folder in folders:
        (out / folder).mkdir(parents=True)
        for f in RUN_FILES:
            source = os.path.join(run_dirs[folder], f)
            if os.path.isfile(source):
                shutil.copy2(source, out / folder / f)
    bases = {folder: base_model(out / folder) for folder in folders}
    (out / "beats").mkdir()
    shutil.copy2(args.beats_checkpoint, out / "beats" / recorded)
    (out / "beats" / "encoder.txt").write_text(f"beats {recorded} pool={pool}\n")

    # Caption the examples with the copy, and hold them against the runs' own captions.
    device = torch.device(args.device) if args.device else best_device()
    beats, captioners = load_models(out, device)
    (out / "examples").mkdir()
    examples, differ = [], []
    for clip in args.clips:
        source = os.path.join(args.audio_dir, f"{clip}.wav")
        try:
            waveform, cut = load_audio(source)
            rows = describe(waveform, beats, captioners, args.length_penalty)
        except AudioError as error:
            raise SystemExit(f"{clip}: {error}")
        for name, folder in MODELS:
            got, own = rows[0]["captions"].get(name), stored[folder][clip]["prediction"]
            print(f"{clip}  {name}: {got}")
            if got != own:
                differ.append(f"{clip}, {name}\n    run:  {own}\n    here: {got}")
        shutil.copy2(source, out / "examples" / f"{clip}.wav")
        examples.append({"clip": clip, "file": f"{clip}.wav", "rows": rows})
    if differ:
        raise SystemExit("FAILED, the examples are not captioned as the runs captioned them (assets.json "
                         "not written):\n" + "\n".join(differ))
    (out / "examples" / "examples.json").write_text(json.dumps(examples, indent=1))

    info = {"made": datetime.date.today().isoformat(), "code": code_version(),
            "length_penalty": args.length_penalty, "split": args.split,
            "models": {folder: {"name": name, "run": os.path.basename(run_dirs[folder]), **bases[folder]}
                       for name, folder in MODELS},
            "beats": {"checkpoint": recorded, "pool": pool}, "examples": list(args.clips)}
    (out / "assets.json").write_text(json.dumps(info, indent=1) + "\n")
    for folder, base in bases.items():
        if base and os.path.isdir(base["base"]):
            print(f"note: {folder} was trained on a base model in a local folder ({base['base']}); the page "
                  "can load it only where that folder exists")
    for sub in sorted(d for d in out.iterdir() if d.is_dir()):
        print(f"{megabytes(sub):9.1f} MB  {sub.name}/")
    print(f"DONE: {out} ({megabytes(out):.0f} MB), {len(examples)} examples captioned as in the runs, "
          f"length penalty {penalty}.")


if __name__ == "__main__":
    main()
