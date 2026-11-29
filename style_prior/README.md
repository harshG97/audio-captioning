# Style-prior swap

An experiment kept apart from the rest of the project. It imports from the
main code (model loading, prompt text, scoring) and nothing in the main code
imports it. Run everything from the repo root.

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
  LMs see only "This audio sounds like" and the words generated so far. The
  `zero` prior keeps the full prompt and drops only the audio.
* The extra models are run without caching, so a fusion setting takes several
  times as long as plain decoding.
* The weights are fixed per run. Weights that adapt per step, and scoring with
  FENSE next to CIDEr, belong to the next phase, as does a second dataset.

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
| `phoenix_style_prior.sbatch`, `submit.sh` | the Slurm job and its wrapper |
| `tests/` | `python -m pytest style_prior/tests -q` |
