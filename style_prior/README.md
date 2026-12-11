# Style-prior swap

An experiment kept apart from the rest of the project. It imports from the
main code (model loading, prompt text, scoring) and nothing in the main code
imports it. Run everything from the repo root.

The results so far, stages 1 to 4, are in [`RESULTS.md`](RESULTS.md).

## The idea

A trained captioner writes in the style of its training captions. AudioCaps
shows why that matters: the test references are longer than the validation
references and say "followed by" three times as often, so one fixed style
cannot suit both. Here the captioner is left as it is, and its phrasing is
moved at decoding time with a small language model trained on captions only.
At every step, for every beam:

    score = log p_captioner - a * log p_source_prior + b * log p_target_LM

* **captioner**: a finished run, not retrained.
* **source prior**: the captioner's own writing habit. Either the captioner
  with its audio set to zero (`zero`), or a language model trained on all of
  its training captions (`lm`), or nothing (`none`).
* **target LM**: GPT-2 small fine-tuned on captions in the style wanted. Text
  only, no audio.

The same recipe is used in speech recognition to move a model to a new domain
(internal language model estimation, density ratio). The pilot below asks
whether it does anything for audio captions.

## The pilot

Two style LMs are trained on parts of the run's own training captions
(`data/paper_split/train.csv`, 42,789 captions after the placeholder filter):

| set | rule | captions | mean words |
|---|---|---|---|
| `short` | 7 words or fewer and none of: followed by, then, before, after | 17,836 | 5.2 |
| `long` | 11 words or more, or contains "followed by" | 14,477 | 12.9 |
| `all` | every caption (the `lm` source prior) | 42,789 | 8.7 |

Two checks, in this order:

1. **Perplexity** (no decoding). The `short` LM should fit the validation
   references better than the `long` LM does, relative to how they compare on
   the test references. If the two LMs cannot tell the sets apart, stop here.
2. **Decoding.** The `short` LM should raise validation CIDEr and lower test
   CIDEr, and the `long` LM the reverse, by 0.03 or more on both seeds, and by
   more than the length control gives at the same caption length. Seeds differ
   by about 0.04 CIDEr on this test set, so a smaller change means nothing.

Two controls with no language model are decoded next to the fusion:

* **Length control.** A style LM also changes caption length, and length alone
  moves CIDEr. The control adds a constant to the log-probability of ending
  the caption at every step, so captions get shorter or longer.
* **Allowed tokens only.** The fusion lets a token be chosen only if the
  captioner finds it plausible (see below). That limit alone changes what beam
  search returns, for example it forbids ending a caption where the captioner
  would rather go on. The control applies the limit and nothing else.

## Running it on PACE

```bash
# once: caption sets, three language models, the perplexity table (short)
RUN=c_paper_k0_beats-medium_s42 style_prior/submit.sh lms

# per run: plain decoding, the two controls, 12 fusion settings (not timed yet; the log prints seconds per clip)
RUN=c_paper_k0_beats-medium_s42 style_prior/submit.sh decode
RUN=c_paper_k0_beats-medium_s1  style_prior/submit.sh decode
```

`AFTER=<job id>` makes a decode job wait for the `lms` job. `DRY_RUN=1` prints
what would be submitted. `style_prior/submit.sh list` lists the jobs, and the
top of `submit.sh` lists every setting.

Where things go:

| what | where |
|---|---|
| caption sets, `sets.json` | `~/scratch/recap/style_prior/sets/` |
| language models | `~/scratch/recap/style_prior/lms/<set>/` |
| perplexity table | `~/scratch/recap/style_prior/perplexity.txt` |
| captions and scores of a run | `<run>/style_prior/` |
| the table for a run | `<run>/style_prior/summary.txt` |

A decode job that is submitted again continues where it stopped. To print the
tables of both runs: `python -m style_prior.summarize <run 1> <run 2>`.

## Reading the table

One row per setting, one block per evaluation set: CIDEr, its change against
plain decoding, mean words, the share of captions with "followed by", and
`vs length`. `vs length` is the setting's CIDEr minus the CIDEr of the length
control at the same mean caption length (on a straight line between the two
nearest control points). Above zero means the style LM did something that
length alone does not. It is empty where the setting's captions are shorter or
longer than anything the control produced.

Read a fusion row against the "allowed tokens only" row as well: what that row
already gains or loses is not the language model's doing.

## By reference style

An evaluation set is a mixture: some clips have long references, some short
ones. A style LM that helps the clips of its own style and hurts the others
can come out flat on the whole set. To see that, score the captions already
decoded clip by clip (no GPU, about a minute per run, needs Java):

```bash
python -m style_prior.by_style <run 1> <run 2>
```

It prints one table per evaluation set and group of clips, and writes them to
`<run>/style_prior/by_style.txt` and `by_style.json`. The groups: clips where
more than half of the references are long, clips where more than half are
short (the rules the style LMs were trained with), and the rest. `change` and
`vs length` mean what they mean in the summary table, measured on the group's
clips, and over all clips they are the summary table's numbers. Each comes
with a 95% interval from a paired bootstrap over clips. An interval that
excludes zero says the difference does not come from which clips happen to be
in the set; it says nothing about another training seed. A `*` in place of an
interval means the captions are too close to the end of the length control's
range for one.

## Another dataset (Clotho)

The same captioner, trained on AudioCaps, on Clotho's clips, steered by a
language model trained on Clotho's captions. Plan and stop rule:
`claude/clotho-stage1-plan.md` in the project docs.

What is needed on disk: Clotho's three caption CSVs, and the unpacked
`validation/` and `evaluation/` audio, in one folder (`CLOTHO_DIR`, default
`$PROJ/clotho`). The development audio is not used. If the audio is unpacked
somewhere else, `CLOTHO_AUDIO_VAL` and `CLOTHO_AUDIO_TEST` name the two folders.

```bash
# once: caption files in the project's form, and features of the validation and evaluation clips
RUN=c_paper_k0_beats-medium_s42 BEATS_CKPT=<the .pt the run's features were made with> style_prior/submit.sh clotho-prepare
# once: the language model trained on the development captions, and how well it fits
RUN=c_paper_k0_beats-medium_s42 style_prior/submit.sh clotho-lm

# per run: plain decoding on validation with each kind of features, to pick one
RUN=<run> VARIANT=first10 SPLIT=val style_prior/submit.sh clotho-decode
RUN=<run> VARIANT=windows SPLIT=val style_prior/submit.sh clotho-decode
# per run: the grid on the evaluation clips
RUN=<run> VARIANT=windows style_prior/submit.sh clotho-decode
```

Clotho clips are 15 to 30 s long and the captioner was trained on 10 s, so
there are two kinds of features. `first10` is the first 10 seconds. `windows`
is up to three back-to-back 10 s windows, each encoded as a training clip is
and laid end to end; a last piece shorter than 2 s is dropped.

Captions are put in the form of the AudioCaps training captions: lower case
and one full stop at the end, which is the captioner's end-of-caption token.
The language model sees the development captions only. A development clip
whose file name is also in validation or evaluation is left out of it and
listed in the job's log, whether or not it is the same recording.

Results go to `<run>/style_prior_clotho_<variant>/` (evaluation) and
`..._<variant>_val/` (validation, plain decoding only), with `summary.txt`
and, for evaluation, `by_style.txt`. Its "all clips" block has the change
against plain decoding and against the length control with intervals. The
grid on Clotho: plain decoding, a length control that only lengthens
(`EOS_BIAS="-1 -2 -3 -4"`), allowed tokens only, and the `clotho` and `long`
language models with the `lm` prior. `long` is there as a contrast: it has
the long style without Clotho's wording.

There are no captions of the run's own to compare with on Clotho, so two
other checks stand in for the "plain decoding first" rule below:

* **The encoder is the run's.** Before `clotho-prepare` writes features, it
  encodes 50 AudioCaps clips again from their audio and stops unless they
  match the features the run was trained on.
* **The features are for this run.** `clotho-decode` stops unless the Clotho
  features were made with the encoder and pooling that the run's own features
  folder records (`encoder.txt`).
* **The model and its inputs are the run's.** Before `clotho-decode` decodes
  Clotho, it decodes the run's own validation set plain and stops unless the
  captions are the run's own.

Only runs without retrieval and without sound labels are taken.

## Tuning and confirming

Stage 1 on Clotho used weights fixed beforehand. This part tunes them, and
tunes the baseline the same way, without letting the evaluation clips choose
anything.

```bash
# once, where there is internet (the login node): the two FENSE models, about 0.7 GB
python -m style_prior.fense --download --models_dir ~/scratch/recap/style_prior/fense

# per run: the tuning grid on the validation clips
RUN=<run> VARIANT=first10 style_prior/submit.sh clotho-tune

# once, when every run has finished: the pick (no job; it reads the score files)
python -m style_prior.tune <run 1>/style_prior_clotho_first10_val <run 2>/style_prior_clotho_first10_val \
    --output ~/scratch/recap/style_prior/clotho_tuned_first10.json

# per run: the picks on the evaluation clips, and the tables
RUN=<run> VARIANT=first10 style_prior/submit.sh clotho-confirm

# any time: FENSE of what a results folder already holds (SPLIT=val for the validation results)
RUN=<run> VARIANT=first10 style_prior/submit.sh clotho-fense
```

**The grid** (`clotho-tune`): the Clotho LM as target; nothing subtracted
(prior `none`) or the `all` LM subtracted with a = 0.3 or 0.6; b = 0.3, 0.6,
0.9, 1.2; and each of those with a length push of 0, -1 or -2. The length
push (`PUSH`, `decode --push`) is the length control's knob inside the fusion:
a constant added to the fused score of ending the caption. The length control
itself is decoded from -1 to -4. The job writes into the folder that already
holds plain decoding of validation and decodes only what is missing, so a
grid can be widened later (`B="1.5 1.8"`).

**The pick** (`tune.py`): the setting with the highest validation CIDEr,
averaged over the runs. It also names the best setting without a push, the
best without a prior, the setting stage 1 fixed, and the best point of the
length control, plain decoding included. It says so when a pick sits on the
edge of the grid. The picks go to one file, and that file is not replaced by
other picks unless `--force` is given: once evaluation has been decoded with
a pick, choosing again is not choosing on validation.

**The confirming job** decodes only the picked settings on evaluation, then
prints the summary, the by-style table, FENSE, and `confirm.txt`: every pick
against plain decoding and the length control at the same caption length, and
the tuned fusion against each thing it has to beat, clip by clip:

| against | what it answers |
|---|---|
| the tuned length control | the rule: is this more than a well-chosen caption length? |
| the pick without a prior | is anything gained by subtracting the prior? Without it this is plain LM fusion |
| the pick without a length push | does the push add to the language models? |
| the setting fixed before tuning | did tuning change anything? |

It ends with the rule applied to that run. The rule asks for the same on
every seed.

**FENSE** (`fense.py`) is the sentence-embedding similarity of a caption to
its references, cut to a tenth where a classifier finds the caption broken.
CIDEr rewards the target dataset's wording as such; FENSE does not, so it
says whether a CIDEr gain is also a gain in what the captions say. The script
is a port of the reference code to plain `transformers`: installing
`aac-metrics` would downgrade numpy and add a second CLAP to the environment
the captioner was trained in. The models are the reference ones (the error
detector's checkpoint is checked by its SHA-256, and every weight has to
load), the sentence model's own files decide the pooling, captions and
references go through the PTB tokenizer first as `aac-metrics` does, and a
self-check runs before anything is scored. The numbers have not been compared
with the reference package on the same captions; do that before quoting FENSE
against other papers.

## Reference metrics

The standard audio-captioning metrics (METEOR, SPICE, SPIDEr, SPIDEr-FL) and
the reference FENSE come from `aac-metrics`, the package the DCASE challenge
scores with. It lives in its own conda environment, because installing it next
to the captioner would change numpy there. Nothing is decoded: it scores the
caption files a results folder already holds, on CPU.

Once, on a login node (it downloads Java tools and models, about 1.5 GB):

```bash
module load anaconda3
conda create -y -n aacm -c conda-forge python=3.11 openjdk=11     # aac-metrics wants Java 8 to 13
conda activate aacm
pip install torch --index-url https://download.pytorch.org/whl/cpu  # the CPU build is enough, and small
pip install aac-metrics
aac-metrics-download
cd ~/projects/audio-captioning
python -m style_prior.aac_scores ~/scratch/recap/runs/<run>/style_prior_clotho_first10_a100 --limit 20   # a try; writes nothing
conda deactivate
```

Then, per results folder, from the captioner's environment:

```bash
RUN=<run> VARIANT=first10 OUT_TAG=a100 style_prior/submit.sh clotho-aac
```

The job (no GPU, 8 CPUs) runs three things:

1. `aac_scores.py`, in the `aacm` environment: every caption file not scored
   yet goes through `aac_metrics.evaluate` with its PTB tokenization, and the
   corpus value and the per-clip values land in `aac_<set>[_<setting>].json`
   next to the captions. SPICE parses every caption again for each setting,
   which is most of the time: a few minutes per setting.
2. `aac_check.py`, back in the captioner's environment, writes `aac.txt`:
   - **agreement**: the project's CIDEr against the package's CIDEr-D, and the
     project's FENSE (the port in `fense.py`) against the package's, for every
     setting; with the largest difference on one clip and how many clips the
     two disagree about a fluency error. If they agree, the project's numbers
     are the standard ones;
   - **tables** for SPICE, METEOR, SPIDEr and SPIDEr-FL, with the change
     against plain decoding and against the length control at the same
     caption length, as for CIDEr and FENSE.
3. On the evaluation set, `confirm.py` again: `confirm.txt` then has the same
   two tables for each new metric. The rule's lines do not change.

Download the models in the same kind of shell the job is submitted from: the
job inherits its Hugging Face cache location (`HF_HOME`) from it.

## Retrieval on Clotho (stage 3)

The plan and its rule are in the project doc `clotho-stage3-retrieval-plan.md`.
Two families of captioners with K=3 retrieved captions in the prompt, each
trained and decoded with its own retriever:

* **laion**: `laion/clap-htsat-unfused`, RECAP's retriever. The runs exist:
  `a_paper_k3_beats-medium-official_s42` and `_s1` (caches `features_unfused`).
* **drcap**: DRCap's CLAP (`drcap_clap/`), trained without AudioCaps or
  Clotho clips. Its captioners are trained here, on caches built by the
  `retrieval-drcap` job.

On Clotho each is decoded from one of two datastores: `clotho` (the Clotho
development captions) or `ac` (the paper-split AudioCaps training captions).

Once, on a login node (downloads, a few MB plus LAION-CLAP's 600 MB):

```bash
conda activate audio
pip install --no-deps torchlibrosa==0.1.0                            # DRCap's CLAP computes its spectrogram with it
python -m style_prior.drcap_clap --download --text_dir ~/models/drcap_clap/roberta-base   # roberta-base tokenizer, config
HF_HOME=/storage/project/r-amadabhushi9-ext_em/hgupta312/.cache/huggingface \
  python -c "from transformers import ClapModel, AutoProcessor as P; m='laion/clap-htsat-unfused'; ClapModel.from_pretrained(m); P.from_pretrained(m)"
```

DRCap's checkpoint goes to `~/models/drcap_clap/DRCap/clap/best_model.pt`, with
its training log in `logging/output.txt` (the Google Drive folder in SLAM-LLM's
`examples/drcap_zeroshot_aac/README.md`).

Then:

```bash
# once each, no RUN: the checks, then the caches
style_prior/submit.sh retrieval-laion
style_prior/submit.sh retrieval-drcap
# the new captioners (main project), on DRCap's training caches
K=3 DECODER_NAME=gpt2-medium FEAT_DIR=$HOME/scratch/recap/features_beats \
  CACHE_DIR=$HOME/scratch/recap/features_drcap TAG=beats-medium-drcap SEED=42 scripts/submit.sh run-a
# per run: as stage 2, with RETRIEVER and DATASTORE
RUN=<run> RETRIEVER=laion DATASTORE=clotho VARIANT=first10 style_prior/submit.sh clotho-tune
RUN=<run> RETRIEVER=laion DATASTORE=ac VARIANT=first10 style_prior/submit.sh clotho-decode   # arm C, plain only
```

What the jobs check before they write anything:

* **retrieval-laion**: the LAION encoder as run here must reproduce the
  AudioCaps test caches the runs were trained with (same top caption for at
  least 97% of clips, same four for at least 90%). Unfused CLAP crops clips
  longer than 10 s at random, so the code cuts every clip to its first 10 s
  first: the window the captioner's `first10` features see. AudioCaps clips
  are 10 s, so for them nothing changes.
* **retrieval-drcap**: the checkpoint loads strictly (every weight named as
  the rebuilt model names it) and must retrieve on Clotho's evaluation set as
  its own training log says after its last epoch, recall at 10 within 5
  points both ways. This reads Clotho evaluation audio and captions to check
  the retriever only. The training caches must cover exactly the clips of the
  LAION caches, since the training job keeps only clips with a cache entry.
* **decoding**: a run with retrieved captions needs `--dataset_cache_dir` and
  `--datastore`; the caches' `retriever.txt` must equal its own cache folder's
  `retriever.txt` or `clap.txt`; every clip needs its entry; one datastore per
  results folder (`..._ds-clotho`, `..._ds-ac`). The prompt is built as in
  training, from the first K captions of the entry. The home check decodes the
  run's own AudioCaps validation set with its own caches first, as for any run.

The tuning grid for these runs is the plan's 64 settings (A 0.3 0.6 0.9, B 0.3
to 1.2, push 0 to -3; 16 hours), the picks go to
`clotho_tuned_<VARIANT>_kr-<RETRIEVER>.json`, and confirm (3 hours: nothing is
decoded on evaluation before it) reads stage 3's rule (`--go 0.02 --stop 0.01
--fense_against length`). `tune.py` refuses folders of different retrievers or
datastores, records the family in the picks, and `confirm.py` applies picks only
to folders of that family.

**The report** (login node or any CPU job, after every confirm; decodes nothing):

    python -m style_prior.stage3_report --k0_tag a100     # or h200: the card K0's folders were decoded on

It finds the arms by name (K0 `c_paper_k0_beats-medium_s<seed>`, KR-laion
`a_paper_k3_beats-medium-official_s<seed>`, KR-drcap
`a_paper_k3_beats-medium-drcap_s<seed>`, seeds 42 and 1), reads each family's
rule from the runs' `confirm.json` (refusing one made with other picks or other
bars, or whose gain the captions no longer give), and writes `report.txt` and
`report.json` to `$STYLE_DIR/stage3_report_<VARIANT>`: the family verdicts
(stacks, redundant, more seeds) and their reading together, B minus D' with the
plan's bands, D minus C, C minus A, E and D against copying the top caption (F),
KR-drcap minus KR-laion, the copy rates, how often a clip's own reference is
retrieved, and the published numbers. What is not there yet is listed, not
guessed. No caption goes into either file.

## The other direction (stage 4)

The plan and its rule are in the project doc `clotho-stage4-reverse-plan.md`.
A captioner trained on Clotho with the K0 recipe, decoded on AudioCaps, with
the two language models swapped: the target is `all` (AudioCaps training
captions) and the prior is `clotho` (the captioner's own training captions).

```bash
# once: features of the development clips (first10), and the folder the training job reads
RUN=c_paper_k0_beats-medium_s2 BEATS_CKPT=<the .pt of features_beats> style_prior/submit.sh clotho-trainset
# per seed: the main project's training job, with the K0 recipe of RECIPE_FROM (default c_paper_k0_beats-medium_s2)
RECAP_GPU=h200 SEED=42 style_prior/submit.sh clotho-train
# per run: the grid on AudioCaps validation (495 clips), the pick, the picks on test (975 clips)
RECAP_GPU=h200 RUN=c_clotho_k0_beats-medium_s42 style_prior/submit.sh ac-tune
python -m style_prior.tune <run 1>/style_prior_audiocaps_val <run 2>/style_prior_audiocaps_val \
    --output ~/scratch/recap/style_prior/audiocaps_tuned_first10.json
RECAP_GPU=h200 RUN=c_clotho_k0_beats-medium_s42 style_prior/submit.sh ac-confirm
RUN=c_clotho_k0_beats-medium_s42 style_prior/submit.sh ac-aac
```

**The training job is the main project's own** (`scripts/phoenix_train.sbatch`,
unchanged). It reads one folder in AudioCaps' layout, and `clotho_run.py inputs`
lays Clotho out in it (`~/scratch/recap/clotho_run_first10`): the three caption
files with an `access_id` column (the clip id, so no AudioCaps column is
needed), links named `audiocaps_<split>.hdf5` to the Clotho features, empty
retrieval caches, the encoder records of `features_beats`, and `dataset.txt`,
which says these are Clotho clips. It stops if a clip has no features, if a
feature file holds other clips, if pandas would read an id back otherwise than
it was written (a split of numbers only, or a name like `NA`), if a clip is in
two splits, or if what is there already differs from what it would write.

**The recipe is copied, not retyped.** `clotho-train` takes every setting that
shapes training from `RECIPE_FROM`'s `settings.txt` (which must be the K0
recipe with nothing extra), replaces the three folders and the seed, and sets
the job's remaining options to their defaults, so nothing left in the shell
reaches the run. Its dry run prints the `settings.txt` the run will get. The
run is named `c_clotho_k0_beats-medium_s<seed>`, and the training job decodes
Clotho validation and evaluation with it (`preds_val.json`, `preds_test.json`).

**Decoding.** `run_settings.py` reads the run's dataset from `dataset.txt`, so
`decode.py` takes AudioCaps as the other dataset (`--dataset audiocaps`, with
`features_beats_full`, `AC_FEAT_DIR`). The AudioCaps features must have been made
with the encoder that the Clotho features were checked against. The home check
decodes the run's own Clotho validation set first. Results go to
`<run>/style_prior_audiocaps_val/` and `<run>/style_prior_audiocaps/`. The grid
(`ac-tune`, 10 hours) is the plan's: A 0.3 0.6 0.9, B 0.3 to 1.2, the push from +2
to -3 and the length control from +2 to -4 (a positive value shortens). The
rule `ac-confirm` reads is stage 2's. `tune.py` records the dataset a pick was
made on, and `confirm.py` applies it only to folders of that dataset.

**With retrieval** (stage 4's arms C to F, DRCap's CLAP for now):

```bash
# once, after the development audio is unpacked: the Clotho training caches and the AudioCaps caches
RECAP_GPU=h200 style_prior/submit.sh retrieval-reverse-drcap
# per seed: KR-drcap's recipe on Clotho
RECAP_GPU=h200 SEED=42 RECIPE_FROM=a_paper_k3_beats-medium-drcap_s42 \
    CLOTHO_CACHES=~/scratch/recap/clotho_run_drcap style_prior/submit.sh clotho-train
# per run: the grid with the target datastore, the pick, the picks on test, and arm C
RECAP_GPU=h200 RUN=a_clotho_k3_beats-medium-drcap_s42 RETRIEVER=drcap DATASTORE=ac style_prior/submit.sh ac-tune
python -m style_prior.tune <run 1>/style_prior_audiocaps_ds-ac_val <run 2>/style_prior_audiocaps_ds-ac_val \
    --output ~/scratch/recap/style_prior/audiocaps_tuned_first10_kr-drcap.json
RECAP_GPU=h200 RUN=a_clotho_k3_beats-medium-drcap_s42 RETRIEVER=drcap DATASTORE=ac style_prior/submit.sh ac-confirm
RECAP_GPU=h200 RUN=a_clotho_k3_beats-medium-drcap_s42 RETRIEVER=drcap DATASTORE=clotho style_prior/submit.sh ac-decode
```

`retrieve.py clotho-train` makes the training caches (`clotho_run_drcap/`): top-4
Clotho development captions for every development clip, its own captions
excluded, and for every validation and evaluation clip. `retrieve.py
audiocaps-eval` makes the caches for all 495 AudioCaps validation and 975 test
clips from ds-ac (the paper-split training captions) and ds-clotho
(`audiocaps_retrieval_drcap/`). Both need the retriever's passed check from
stage 3. `clotho-train` with a K>0 `RECIPE_FROM` needs `CLOTHO_CACHES`, made
with that run's retriever and holding every clip. Results go to
`<run>/style_prior_audiocaps_ds-<datastore>[_val]/`; the rule is stage 3's.

## EnCLAP (a published captioner)

The plan is in the project docs `enclap-extension-plan.md` and
`enclap-code-plan.md`: the fusion on EnCLAP-base (Kim et al., ICASSP 2024,
MIT), its `audiocaps` checkpoint from AudioCaps to Clotho and its `clotho`
checkpoint the other way. Their code, checkpoints and CLAP are kept outside
the repo, in `$SCRATCH_RECAP/enclap/` (`code/`, `checkpoints/`, `clap/`).

**Two environments.** Their preprocessing and evaluation run unchanged in
`enclap`, with their pinned versions (python 3.9, torch 1.13.1+cu117,
transformers 4.29.0, laion-clap 1.1.4, encodec 0.1.1, aac-metrics 0.4.2).
Torch 1.13 has no kernels for H100 or H200 cards, so its jobs run on A100s.
Our decoding will run in `audio`: their model loads there with one shim
(`_expand_mask`, which transformers 4.45 renamed), and gave their caption on a
test clip. Their scoring needs Java in `enclap`. Installing conda-forge's
openjdk there replaces the env's Python with one whose SQLite needs a newer
C++ runtime than PACE's gcc module provides, and `aac-metrics` then fails to
import. So `enclap` borrows the `aacm` env's Java instead, once, on a login node:

```bash
conda activate enclap
ln -s ~/.conda/envs/aacm/bin/java "$CONDA_PREFIX/bin/java"     # OpenJDK 11 (aac-metrics wants 8 to 13)
java -version
pip install "huggingface_hub==0.25.2"   # their sentence-transformers 2.2.2 needs cached_download, gone from 0.26
aac-metrics-download
```

Anything in `enclap` that loads CLAP needs more memory than a login node
allows: use a job or an `salloc` with 32 GB.

**Inputs** (`enclap_features.py`, job `enclap-features`, once): EnCodec codes
(24 kHz, 12 kbps, 16 codebooks) and CLAP embeddings, made with their own
preprocessing calls, for AudioCaps validation and test (`data/val.csv`,
`data/test.csv`) and Clotho validation and evaluation (`$CLOTHO_DATA`). They
go to `$SCRATCH_RECAP/enclap/features/<dataset>/{encodec,clap}/<split>/<clip
id>.npy`, the layout their `evaluate.py --from_preprocessed` reads, with
`features.txt` saying what made them. For clips over 10 s their CLAP picks
random chunks, so every clip is encoded with the same seed.

**The gate** (job `enclap-repro`, once per checkpoint): their test CSV is
pointed at those files (AudioCaps: their `Y<youtube id>` is our clip with that
id; all 957 must be found), their `evaluate.py` scores it unchanged, and
`gate.json` says whether its CIDEr is within 0.03 of the published number
(paper, Tables 1 and 2: AudioCaps 0.780, Clotho 0.461). Fixed in the plan
before anything ran. The job fails if the gate does, and nothing else is run
for that checkpoint until the cause is found.

```bash
style_prior/submit.sh enclap-features
CHECKPOINT=audiocaps AFTER=<features job> style_prior/submit.sh enclap-repro
CHECKPOINT=clotho AFTER=<features job> style_prior/submit.sh enclap-repro
```

Results: `$SCRATCH_RECAP/enclap/<checkpoint>/repro/` (`test_ours.csv`,
`captions.csv`, `evaluate.log`, `gate.json`). Their captions there are what
our own decoding must give again (the home check) before any fusion runs.

**Decoding** (`enclap_model.py`, `enclap_decode.py`, job `enclap-decode`, in
`audio`, any card): their model class from their repository (`ENCLAP_DIR`),
the shim, eager attention, their generation settings (read out of their
`inference.py` and checked), one clip at a time as their `_infer` does. First
the home check: their test set decoded here must give the captions their
`evaluate.py` wrote in `repro/`, on all but at most 1% of the clips, or
nothing else is decoded. Then plain decoding of the other dataset, into the
folders and files `decode.py` writes, so `tune.py`, `confirm.py`, `fense.py`,
`aac` and `summarize.py` read them unchanged. Captions keep their casing and
full stop; scoring tokenizes them as it does the references.

```bash
CHECKPOINT=audiocaps style_prior/submit.sh enclap-decode      # Clotho evaluation, plain
CHECKPOINT=clotho style_prior/submit.sh enclap-decode         # AudioCaps test, plain
CHECKPOINT=clotho SPLIT=val style_prior/submit.sh enclap-decode
```

Results: `$SCRATCH_RECAP/enclap/<checkpoint>/style_prior_<other dataset>[_val]/`.
The tests of this part use their classes with a tiny random model: run them
with `ENCLAP_DIR=$SCRATCH_RECAP/enclap/code` (they are skipped without it).

**Style LMs** (`enclap_lm.py`, job `enclap-lms`, once): our GPT-2 LMs cannot
be fused with BART's decoder, so two new ones, in EnCLAP's own layout: the
decoder sees `[2, 0]` (start token, forced bos) and then the caption as
their training wrote it (`tokenizer(caption)`, casing and punctuation kept,
eos last). BART-base's decoder trained as a causal LM on each checkpoint's
own training captions, from their CSVs: `audiocaps` (49,274) and `clotho`
(19,175, without development clips whose name is also in a scored Clotho
set). Each records the layout and vocabulary; `enclap_decode.py` refuses an
LM of another layout, and `decode.py` refuses these.

**Tuning and confirming**, per checkpoint, as stage 4 (the plan's grid both
ways, stage 2's rule). The target LM is the other dataset's, the prior LM
the checkpoint's own.

```bash
style_prior/submit.sh enclap-lms
CHECKPOINT=audiocaps style_prior/submit.sh enclap-tune           # the grid on Clotho validation
CHECKPOINT=clotho style_prior/submit.sh enclap-tune              # the grid on AudioCaps validation
python -m style_prior.tune $SCRATCH_RECAP/enclap/audiocaps/style_prior_clotho_val \
    --output $SCRATCH_RECAP/enclap/clotho_tuned_enclap-base.json
python -m style_prior.tune $SCRATCH_RECAP/enclap/clotho/style_prior_audiocaps_val \
    --output $SCRATCH_RECAP/enclap/audiocaps_tuned_enclap-base.json
CHECKPOINT=audiocaps style_prior/submit.sh enclap-confirm        # the picks on Clotho evaluation, and the rule
CHECKPOINT=clotho style_prior/submit.sh enclap-confirm           # the picks on AudioCaps test
CHECKPOINT=audiocaps style_prior/submit.sh enclap-aac            # and clotho: aac-metrics, confirm.txt again
```

If a pick sits on an edge of the grid, widen once with `A_GRID`, `B_GRID`,
`PUSH_GRID` or `EOS_BIAS` on `enclap-tune` (what is decoded already is kept).

**EnCLAP-large** (added 2026-12-09, before any fused test decode): the same
jobs with `SIZE=large`, from the gate on. The features and the style LMs are
the base ones (same inputs, same BART vocabulary). Its weights are checked
against their line in `$SCRATCH_RECAP/enclap/checksums.txt`; its results go
to `$SCRATCH_RECAP/enclap/<checkpoint>-large/` and its picks to
`<other dataset>_tuned_enclap-large.json`. Gates: AudioCaps 0.803, Clotho
0.426 (the paper's Tables 1 and 2), within 0.03.

```bash
CHECKPOINT=audiocaps SIZE=large style_prior/submit.sh enclap-repro
CHECKPOINT=clotho SIZE=large style_prior/submit.sh enclap-repro
CHECKPOINT=audiocaps SIZE=large style_prior/submit.sh enclap-tune     # after its gate passed
CHECKPOINT=clotho SIZE=large style_prior/submit.sh enclap-tune
```

**On EnCLAP's own 957 AudioCaps test clips** (`enclap_subset.py`, no job; a
minute or two on a login node with Java): the AudioCaps test results scored
again on the 957 clips of EnCLAP's test CSV, as DRCap's table quotes
EnCLAP-large, with their references and CIDEr's word weights over those
clips. Plain decoding, the tuned length control and each pick, and the tuned
fusion against plain decoding and the length control with intervals. The
rule is not read here; it was read on all 975 clips.

```bash
python -m style_prior.enclap_subset $SCRATCH_RECAP/enclap/clotho-large/style_prior_audiocaps \
    --tuned $SCRATCH_RECAP/enclap/audiocaps_tuned_enclap-large.json \
    --theirs $SCRATCH_RECAP/enclap/audiocaps/repro/test_ours.csv     # writes subset_957.txt there
```

**Copy rates** (`enclap_copies.py`, no job; seconds): for plain decoding, the
tuned length control and every pick on a test set, the share of captions that
are word for word one of the target dataset's training captions (the target
LM's), one of the source dataset's, or no other clip's caption. Only rates are
written, never a caption.

```bash
python -m style_prior.enclap_copies $SCRATCH_RECAP/enclap/audiocaps/style_prior_clotho \
    --tuned $SCRATCH_RECAP/enclap/clotho_tuned_enclap-base.json \
    --captions $SCRATCH_RECAP/enclap/lms/captions                     # writes copies.txt there
```

## What the code guarantees

* **The run's own inputs.** Features, caches and labels are read from the
  run's `settings.txt`. `FEAT_DIR`, `CACHE_DIR` and `LABELS_DIR` in the shell
  are ignored. Only `DECODE_FEAT_DIR`, `DECODE_CACHE_DIR`, `DECODE_LABELS_DIR`
  and `DECODE_TRAIN_CSV` override that.
* **Plain decoding first.** Before any fusion, the run is decoded with the
  fusion off, and the captions must be the ones the run's own evaluation wrote
  (`preds_<set>.json`, at least 95% identical). Otherwise the job stops and
  scores nothing.
* **Same decoding as the training job.** 3 beams, length penalty 0, up to 60
  new tokens. With `a = b = 0` the fusion returns its input untouched.
* **Same token layout.** A style LM is trained on exactly what the captioner's
  decoder sees without retrieval: start token, "This audio sounds like", the
  caption, and the project's own end-of-caption token ("."). The tokenizer
  comes from the finished run, and an LM trained in another layout is refused.
* **Only plausible words.** A token can be chosen only if the captioner gives
  it at least `ALPHA` (0.1) times the probability of its top token. Without
  that limit, subtracting the prior rewards words the prior finds absurd.
* **Beam search over real captions only.** With that limit there are often
  fewer allowed next tokens than beam search has beams, and it fills the spare
  beams with copies of the best beam or with disallowed tokens. Left alone,
  those fillers count as finished captions and stop the search early. The
  code tracks which beams are real: a filler cannot end and is scored far
  below any caption. A test compares the result with a separate
  implementation of beam search over the allowed tokens. Both the fusion and
  the "allowed tokens only" control decode this way.
* **No mixed results.** A results folder records its inputs and its language
  models, and refuses results made with others.
* **No evaluation captions in the style sets.** Building the sets stops if a
  training clip is also a validation or test clip.

## Limits of this version

* Cross-attention captioners only (the GPT-2 runs). Prefix models (Qwen) are
  refused: their tokenizer differs from the style LMs'.
* On a run with retrieved captions or sound labels in the prompt, the style
  LMs see only "This audio sounds like" and the words generated so far; the
  `all` prior LM does not know the retrieved captions either.
* On another dataset, runs with sound labels are refused. The
  `zero` prior keeps the full prompt and drops only the audio.
* The extra models are run without caching, so a fusion setting takes several
  times as long as plain decoding.
* The weights are fixed per run. Weights that adapt per step belong to a
  later phase.
* FENSE here is a port, not the reference package (see "Tuning and
  confirming"); `aac_check.py` compares the two (see "Reference metrics").

## Files

| file | what it does |
|---|---|
| `build_style_sets.py` | `short` / `long` / `all` caption sets from a train CSV |
| `train_style_lm.py` | fine-tune GPT-2 small on one set |
| `perplexity.py` | each LM's fit to the val and test references (check 1) |
| `fusion.py` | the logits processors: the fusion and the two controls |
| `lm_format.py`, `lm_utils.py` | the shared token layout; batching and scoring |
| `run_settings.py` | a run's inputs from its `settings.txt` |
| `decode.py` | decode a run over the grid, verify, score |
| `summarize.py` | the table |
| `by_style.py` | the same results by the style of each clip's references, with intervals |
| `tune.py` | pick the fusion setting, and the length control's best point, on validation |
| `confirm.py` | the picks on the evaluation set against what they have to beat, and the rule |
| `stage3_report.py` | stage 3: both retrieval families side by side, the verdicts, the other comparisons |
| `stage4_report.py` | stage 4: both families on AudioCaps test, the verdicts, and the replication seeds |
| `fense.py` | FENSE of decoded captions, with the same intervals |
| `aac_scores.py` | METEOR, SPICE, SPIDEr, SPIDEr-FL and FENSE from aac-metrics, in its own environment |
| `aac_check.py` | those set against the project's CIDEr and FENSE, and their tables |
| `clotho_captions.py` | Clotho's caption files, one row per caption, in the captioner's form |
| `clotho_features.py` | BEATs features of long clips, checked against the run's own features |
| `retrieve.py` | stage 3: the retrievers' checks, DRCap's training caches, the Clotho caches |
| `clotho_run.py` | stage 4: the folder a captioner trained on Clotho reads, and its recipe |
| `enclap_features.py` | EnCLAP's inputs with its own preprocessing, its test CSVs pointed at them, the gate |
| `enclap_model.py` | EnCLAP in the `audio` environment: their class with the shim, their inputs and decoding |
| `enclap_decode.py` | EnCLAP on the other dataset: the gate and the home check first, then decode.py's files and grid |
| `enclap_lm.py` | the style LMs in EnCLAP's layout, and their training captions |
| `enclap_subset.py` | the AudioCaps test results on EnCLAP's own 957 clips, for published tables |
| `enclap_copies.py` | how often EnCLAP's captions are training captions word for word, per setting |
| `drcap_clap/` | DRCap's CLAP, rebuilt from SLAM-LLM's code (MIT) so its checkpoint loads strictly |
| `phoenix_style_prior.sbatch`, `phoenix_clotho.sbatch`, `phoenix_retrieval.sbatch`, `phoenix_enclap.sbatch`, `submit.sh` | the Slurm jobs and their wrapper |
| `RESULTS.md` | the results through stage 4 |
| `tests/` | `python -m pytest style_prior/tests -q` |
