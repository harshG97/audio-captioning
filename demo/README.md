# Demo

A web page where a visitor records or uploads a short clip and gets captions
from two trained models side by side. This folder is kept apart from the rest
of the project: it imports from the main code and nothing in the main code
imports it. Run everything from the repo root.

**Status: phase 2.** The audio-to-caption path, the check against the finished
runs and the assets folder have passed on PACE, and the page and the script
that assembles the Hugging Face Space are here. Tests use tiny models. The
Space itself (ZeroGPU) is the first place the page runs with the real models.

## What the visitor sees

* A place to record or upload a clip, and a Caption button.
* For each 10-second part: the time, and one caption per model, side by side.
* For a clip of more than one part: one line per model for the whole clip,
  the parts joined in order ("a, followed by b, then c"; a caption that only
  repeats the one before it is said once).
* The sound tags both models were given, and a note when the clip was cut,
  repeated, or partly silent.
* Three selected AudioCaps test clips with both models' captions.

## What a clip goes through

1. Read the file as 16 kHz mono. Only the first 30 seconds are used.
2. Cut into back-to-back 10-second windows. A clip shorter than 10 seconds is
   repeated to fill them, as in training. A last piece of 2 seconds or more
   becomes a window of its own; a shorter one is dropped. Under 1 second the
   clip is refused.
3. For each window: BEATs features, the sound labels from the BEATs
   classifier, the prompt, then each captioner with the training job's
   decoding (3 beams, up to 60 new tokens).
4. A near-silent window is flagged and not captioned.

Every step calls the project's own functions (`data/extract_beats_features.py`,
`data/build_sound_labels.py`, `retrieval/prompt_builder.py`, `evaluate.py`).
How many labels a model is shown, and above which probability, is read from
its checkpoint.

## Checking it against the runs

A small difference in how audio is read or pooled would still give plausible
captions, only worse ones. `check_against_run.py` starts from the AudioCaps wav
files and compares, for a sample of test clips, the demo's features, labels
and captions with what the runs stored. On PACE, from the repo root:

```bash
BEATS_CKPT=<the BEATs .pt the features were made with> \
sbatch -A "$RECAP_ACCOUNT" -q "${RECAP_QOS:-inferno}" --gres="gpu:${RECAP_GPU:-a100}:1" demo/phoenix_check.sbatch
```

The name of the checkpoint is in the features folder: `cat ~/scratch/recap/features_beats/encoder.txt`.
The log ends in `PASSED` or in `FAILED` with what differs. Defaults: the two
demo runs, 50 test clips including the three example clips, length penalties
0 and 1. The top of `phoenix_check.sbatch` lists the settings.

The run's folders are read from its `settings.txt`, never from `FEAT_DIR` in
the shell (it uses `style_prior/run_settings.py` for that).

## The assets folder

Everything the page needs besides the code: the two runs' weights, config and
tokenizer, the BEATs checkpoint, and the three example clips with their
captions. Build it on PACE, from the repo root:

```bash
BEATS_CKPT=<the BEATs .pt the features were made with> \
sbatch -A "$RECAP_ACCOUNT" -q "${RECAP_QOS:-inferno}" --gres="gpu:${RECAP_GPU:-a100}:1" demo/phoenix_assets.sbatch
```

It writes `~/scratch/recap/demo_assets` (set `OUT` for another place; the
folder must be new or empty). After copying, it loads the models from the copy
and captions the example clips. Each caption must be the one the run itself
wrote for that clip at the page's length penalty, or the job fails and the
folder stays unfinished (no `assets.json`). The log ends in `DONE` with the
size of each part.

The Qwen folder holds only the trained parts (projector and LoRA). The base
model is downloaded from the Hugging Face Hub by the name and revision in its
config.

## Running the page

The page needs Gradio, which the training environment does not have. In an
environment with the project's requirements:

```bash
pip install -r demo/requirements.txt
DEMO_ASSETS=<assets folder> python -m demo.app            # add --share for a public link
```

`DEMO_ASSETS_REPO=<user>/<model repo>` (with `HF_TOKEN` for a private one)
downloads the folder from the Hub instead. The length penalty comes from the
folder's `assets.json`, the one its examples were captioned with.

A clip is read and checked before the models are asked for, so a clip that is
too short, unreadable or silent costs no GPU time.

## Putting it on a Hugging Face Space

Two repos on Hugging Face: a private model repo with the assets folder
(`settings.py` names it), and a Gradio Space on ZeroGPU with the code.

1. Upload the assets folder (on PACE, after `huggingface-cli login` with a
   token that may write):

   ```bash
   huggingface-cli upload harshg97/audio-captioning-weights ~/scratch/recap/demo_assets . --repo-type model --private
   ```

2. Create the Space on the website: SDK Gradio, hardware ZeroGPU. It has to
   exist before the upload: a Space the upload command creates gets basic CPU
   hardware, which a free account may not use for a Gradio Space. In its
   settings add a secret `HF_TOKEN` holding a token that may read the model
   repo.

3. Assemble the Space folder and upload it:

   ```bash
   python -m demo.build_space --out ~/scratch/recap/demo_space --assets ~/scratch/recap/demo_assets
   python -c "import os; from huggingface_hub import upload_folder; print(upload_folder(repo_id='harshg97/hearsay', repo_type='space', folder_path=os.path.expanduser('~/scratch/recap/demo_space')))"
   ```

   The upload goes through `upload_folder` because `hf upload` first asks to
   create the Space, and for a free account that request is refused with a
   payment error even when the Space exists.

`build_space.py` copies `demo/app.py` and every project file it imports
(found from the import statements), the AudioSet class names, and the licence
texts of the code taken from BEATs and torchaudio. It writes the Space's
`app.py`, `README.md` (Gradio and Python version), `requirements.txt` and
`packages.txt`. No weights, audio, tests or training code go into the folder.
With `--assets` it checks the folder first and lists the Qwen base model to be
downloaded when the Space is built, not each time it wakes.

Versions on the Space: PyTorch 2.13.0 and Python 3.12 (ZeroGPU supports a
fixed list; the runs were trained and evaluated with 2.15), Gradio 6.17.3,
transformers and peft pinned as in the project. After the first build, load
each example with "Use this clip", caption it, and compare with the stored
captions beside it: they should be the same.

## Limits

* Runs without retrieval and with single-layer BEATs features only. Others are
  refused when loaded.
* The three example clips and the page's length penalty (`settings.py`) are
  choices for the demo. Reported results use length penalty 0.
* The one line for a whole clip joins the parts' captions with fixed words. It
  is not a caption a model wrote for the whole clip.
* Uploads are deleted by the page within 40 minutes. What a hosting service
  logs is outside the page's hands.

## Files

| file | what it does |
|---|---|
| `settings.py` | the two models, their runs, the page's length penalty, the example clips |
| `audio.py` | read a file, cut it into 10-second windows, flag silence |
| `models.py` | BEATs with its label classifier; a captioner loaded from a run folder |
| `caption.py` | a clip in, one row per window out |
| `summary.py` | rows in, what the page shows out (table, one line, sounds, notes) |
| `assets.py` | find, check and load the assets folder |
| `prepare_assets.py`, `phoenix_assets.sbatch` | build the assets folder from the runs, and its Slurm job |
| `app.py`, `requirements.txt` | the page (Gradio) and what it needs installed |
| `build_space.py` | assemble the folder of the Hugging Face Space |
| `check_against_run.py`, `phoenix_check.sbatch` | the check above and its Slurm job |
| `tests/` | `python -m pytest demo/tests -q`; the page's tests are skipped where Gradio is missing |
