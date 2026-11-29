# Demo

A web page where a visitor records or uploads a short clip and gets captions
from two trained models side by side. This folder is kept apart from the rest
of the project: it imports from the main code and nothing in the main code
imports it. Run everything from the repo root.

**Status: phase 0.** The audio-to-caption path and the check against the
finished runs are here. The page itself, the examples and the Hugging Face
Space come next.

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

## Limits

* Runs without retrieval and with single-layer BEATs features only. Others are
  refused when loaded.
* The three example clips and the page's length penalty are choices for the
  demo. Reported results use length penalty 0.

## Files

| file | what it does |
|---|---|
| `audio.py` | read a file, cut it into 10-second windows, flag silence |
| `models.py` | BEATs with its label classifier; a captioner loaded from a run folder |
| `caption.py` | a clip in, one row per window out |
| `check_against_run.py`, `phoenix_check.sbatch` | the check above and its Slurm job |
| `tests/` | `python -m pytest demo/tests -q` |
