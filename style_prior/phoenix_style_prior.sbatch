#!/bin/bash
# Style-prior swap: change a trained captioner's phrasing at decoding time
# with a small language model trained on captions only. See README.md here.
#
# Submit through style_prior/submit.sh (from the repo root):
#   RUN=c_paper_k0_beats-medium_s42 style_prior/submit.sh lms       once
#   RUN=c_paper_k0_beats-medium_s42 style_prior/submit.sh decode    per run
#
# STAGE=lms     builds the caption sets from the run's training captions,
#               trains one language model per set (LMS, default "short long
#               all") and prints how well each fits the val and test
#               references. The run gives the tokenizer and the train CSV;
#               its weights are not used. Everything goes to STYLE_DIR
#               (default $SCRATCH_RECAP/style_prior). Sets and language
#               models that are already there are kept.
# STAGE=decode  decodes the run (plain, the two controls, then every target x
#               prior x a x b) and prints the table. Results go to
#               <run>/style_prior/ only. Settings already scored are
#               skipped, so a resubmitted job continues where it stopped.
#
# STAGE=confirm decodes the settings picked on validation (TUNED, written by
#               style_prior.tune) on the evaluation set, then prints the
#               tables: summary, by style, FENSE, and the picks against what
#               they have to beat (style_prior/confirm.py).
# STAGE=fense   FENSE of everything decoded in the results folder. Decodes nothing.
#
# Another dataset (submit.sh clotho-decode, or ac-* for a captioner trained on
# Clotho): DATASET, DATASET_FEAT_DIR and HOME_CHECK are handed to decode.py
# whenever DATASET_FEAT_DIR is set, the results go to DECODE_OUT, and
# BY_STYLE=1 adds the table with intervals (style_prior/by_style.py). A run
# with retrieved captions also gets DATASET_CACHE_DIR and DATASTORE, and
# CONFIRM_ARGS sets the rule confirm.py reads (stage 3's).
#
# As in the decode job, FEAT_DIR, CACHE_DIR and LABELS_DIR in the environment
# are NOT read: the run's own settings.txt says which inputs it was trained
# and evaluated with. DECODE_FEAT_DIR, DECODE_CACHE_DIR, DECODE_LABELS_DIR and
# DECODE_TRAIN_CSV override that on purpose.

#SBATCH --job-name=recap-style-prior
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

ANACONDA_MODULE=${ANACONDA_MODULE:-anaconda3}
CONDA_ENV=${CONDA_ENV:-audio}
PROJ=${PROJ:-/storage/project/r-amadabhushi9-ext_em/hgupta312}
SCRATCH_RECAP=${SCRATCH_RECAP:-$HOME/scratch/recap}
STYLE_DIR=${STYLE_DIR:-$SCRATCH_RECAP/style_prior}
STAGE=${STAGE:?set STAGE to lms, decode, confirm or fense (style_prior/submit.sh sets it)}
RUN_DIR=${RUN_DIR:?set RUN_DIR to a finished run folder (style_prior/submit.sh sets it from RUN)}
RUN_DIR=${RUN_DIR%/}
# Space-separated name:csv:split triples, as in the training job.
EVAL_SETS=${EVAL_SETS:-val:data/paper_split/val.csv:val test:data/paper_split/test.csv:test}
LMS=${LMS:-short long all}             # lms: the sets to train a language model on
BASE_LM=${BASE_LM:-gpt2}               # lms: the pretrained model each one starts from
LM_EPOCHS=${LM_EPOCHS:-3}
TARGETS=${TARGETS-short long}          # decode: the styles to steer towards (TARGETS= for plain decoding only)
PRIORS=${PRIORS-none zero lm}          # decode: what is subtracted
PRIOR_LM=${PRIOR_LM:-all}              # decode: the language model the 'lm' prior uses
A=${A:-0.3}                            # decode: weights of the prior
B=${B:-0.3 0.6}                        # decode: weights of the target language model
ALPHA=${ALPHA:-0.1}
EOS_BIAS=${EOS_BIAS--2 -1 1 2}         # decode: the length control (EOS_BIAS= for none)
PUSH=${PUSH:-0}                        # decode: the length push inside the fusion (0: none)
FENSE_DIR=${FENSE_DIR:-$STYLE_DIR/fense}       # confirm, fense: the two FENSE models
export HF_HOME=${HF_HOME:-$PROJ/.cache/huggingface}
export SCRATCH_RECAP
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"      # the repo: the CSV paths are relative to it

case $STAGE in lms|decode|confirm|fense) ;; *) echo "STAGE must be lms, decode, confirm or fense (got $STAGE)" >&2; exit 1 ;; esac
for f in model.safetensors config.json settings.txt; do
    [ -f "$RUN_DIR/$f" ] || { echo "$RUN_DIR has no $f: not a finished run" >&2; exit 1; }
done
SETS=$STYLE_DIR/sets
LM_ROOT=$STYLE_DIR/lms
echo "stage: $STAGE"
echo "run: $RUN_DIR"
echo "style sets and language models: $STYLE_DIR"
RESULTS=${DECODE_OUT:-$RUN_DIR/style_prior}
other_dataset() {
    [ -z "${DATASET_FEAT_DIR:-}" ] || echo "dataset: ${DATASET:-}  features: $DATASET_FEAT_DIR  results: ${DECODE_OUT:-}"
    [ -z "${DATASET_CACHE_DIR:-}" ] || echo "retrieval: ${DATASET_CACHE_DIR}, datastore ds-${DATASTORE:-}"
}
need_lm() {
    [ -f "$LM_ROOT/$1/style_lm.json" ] || [ "${DRY_RUN:-0}" = 1 ] || {
        echo "no language model $LM_ROOT/$1: run the lms stage first (style_prior/submit.sh lms)" >&2; exit 1; }
}
case $STAGE in
    lms)
        echo "language models: $LMS (from $BASE_LM, $LM_EPOCHS epochs)" ;;
    decode)
        echo "targets: ${TARGETS:-none}  priors: ${PRIORS:-none}  a: $A  b: $B  alpha: $ALPHA  eos bias: ${EOS_BIAS:-none}$([ "$PUSH" = 0 ] || echo "  push: $PUSH")"
        other_dataset
        for name in $TARGETS $([[ " $PRIORS " == *" lm "* ]] && echo "$PRIOR_LM"); do need_lm "$name"; done ;;
    confirm)
        TUNED=${TUNED:?set TUNED to the picks written by style_prior.tune (style_prior/submit.sh clotho-confirm sets it)}
        echo "picks: $TUNED  alpha: $ALPHA  eos bias: ${EOS_BIAS:-none}  FENSE models: $FENSE_DIR"
        other_dataset
        [ -z "${CONFIRM_ARGS:-}" ] || echo "rule: $CONFIRM_ARGS"
        [ -f "$TUNED" ] || [ "${DRY_RUN:-0}" = 1 ] || { echo "no $TUNED: pick the settings first (python -m style_prior.tune)" >&2; exit 1; } ;;
    fense)
        echo "FENSE of the results in: $RESULTS  models: $FENSE_DIR" ;;
esac
if [ "${DRY_RUN:-0}" = 1 ]; then exit 0; fi

# ---------- environment ----------
if [ "${SKIP_CONDA:-0}" != 1 ]; then
    module load "$ANACONDA_MODULE"
    eval "$(conda shell.bash hook)"
    conda activate "$CONDA_ENV"
fi
# Each Slurm job gets its own Triton kernel cache (see scripts/phoenix_train.sbatch).
if [ -n "${SLURM_JOB_ID:-}" ] && [ -z "${TRITON_CACHE_DIR:-}" ]; then
    export TRITON_CACHE_DIR=${TMPDIR:-/tmp}/triton-cache-$SLURM_JOB_ID
    mkdir -p "$TRITON_CACHE_DIR"
fi

echo "host: $(hostname)  job: ${SLURM_JOB_ID:-local}  start: $(date)"
echo "code: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
python -c "import torch, transformers; print('torch', torch.__version__, '| transformers', transformers.__version__, '| cuda', torch.cuda.is_available())"
if [ "${ALLOW_CPU:-0}" != 1 ]; then
    python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 'CUDA not available: compare the nvidia-smi CUDA version with the torch build')"
fi

OVERRIDES=()
[ -z "${DECODE_FEAT_DIR:-}" ] || OVERRIDES+=(--feat_dir "$DECODE_FEAT_DIR")
[ -z "${DECODE_CACHE_DIR:-}" ] || OVERRIDES+=(--cache_dir "$DECODE_CACHE_DIR")
[ -z "${DECODE_LABELS_DIR:-}" ] || OVERRIDES+=(--labels_dir "$DECODE_LABELS_DIR")
[ -z "${DECODE_TRAIN_CSV:-}" ] || OVERRIDES+=(--train_csv "$DECODE_TRAIN_CSV")

if [ "$STAGE" = lms ]; then
    TRAIN_ARGS=()
    [ -z "${DECODE_TRAIN_CSV:-}" ] || TRAIN_ARGS=(--train_csv "$DECODE_TRAIN_CSV")
    TRAIN_CSV=$(python -m style_prior.run_settings --run "$RUN_DIR" "${TRAIN_ARGS[@]}")
    holdout=(); csv_args=()
    for spec in $EVAL_SETS; do
        IFS=: read -r name csv split <<< "$spec"
        [ -f "$csv" ] || { echo "missing $csv" >&2; exit 1; }
        holdout+=("$csv"); csv_args+=("$name:$csv")
    done

    # The sets belong to one training CSV. Stop rather than train language
    # models on sets made from another one.
    if [ -f "$SETS/sets.json" ]; then
        made_from=$(python -c "import json, sys; print(json.load(open(sys.argv[1]))['train_csv'])" "$SETS/sets.json")
        if [ "$made_from" != "$TRAIN_CSV" ]; then
            echo "$SETS was built from $made_from, but this run was trained on $TRAIN_CSV." >&2
            echo "Set STYLE_DIR to another folder for this run's sets and language models." >&2
            exit 1
        fi
        echo "=== caption sets: kept ($SETS)"
    else
        echo "=== caption sets from $TRAIN_CSV  $(date +%T)"
        python -m style_prior.build_style_sets --train_csv "$TRAIN_CSV" --holdout_csv "${holdout[@]}" --out_dir "$SETS"
    fi

    lm_dirs=()
    for name in $LMS; do
        [ -f "$SETS/$name.json" ] || { echo "no caption set $SETS/$name.json (sets: $(cd "$SETS" && ls *.json | grep -v '^sets.json$' | sed 's/.json$//' | tr '\n' ' '))" >&2; exit 1; }
        lm_dirs+=("$LM_ROOT/$name")
        # style_lm.json is written last, so a model cut off halfway is trained again.
        if [ -f "$LM_ROOT/$name/style_lm.json" ]; then
            echo "=== language model $name: kept ($LM_ROOT/$name)"
            continue
        fi
        echo "=== language model $name  $(date +%T)"
        python -m style_prior.train_style_lm --captions "$SETS/$name.json" --captioner "$RUN_DIR" \
            --base_model "$BASE_LM" --epochs "$LM_EPOCHS" --output_dir "$LM_ROOT/$name"
    done

    echo "=== how well each language model fits the reference captions  $(date +%T)"
    python -m style_prior.perplexity --lm "${lm_dirs[@]}" --csv "${csv_args[@]}" \
        --output "$STYLE_DIR/perplexity.json" | tee "$STYLE_DIR/perplexity.txt"
    echo "=== all done  $(date)"
    exit 0
fi

OUT_ARGS=()
[ -z "${DECODE_OUT:-}" ] || OUT_ARGS=(--output_dir "$DECODE_OUT")

if [ "$STAGE" = fense ]; then
    python -m style_prior.fense "$RUN_DIR" "${OUT_ARGS[@]}" --models_dir "$FENSE_DIR"
    echo "=== all done  $(date)"
    exit 0
fi

# ---------- decode, confirm ----------
BIAS_ARGS=()
SPICE_ARGS=()
[ "${SKIP_SPICE:-1}" = 1 ] || SPICE_ARGS=(--spice)
DATASET_ARGS=()
if [ -n "${DATASET_FEAT_DIR:-}" ]; then
    DATASET_ARGS=(--dataset "${DATASET:?set DATASET}" --dataset_feat_dir "$DATASET_FEAT_DIR"
                  --home_check "${HOME_CHECK:?set HOME_CHECK}")
    if [ -n "${DATASET_CACHE_DIR:-}" ]; then
        DATASET_ARGS+=(--dataset_cache_dir "$DATASET_CACHE_DIR" --datastore "${DATASTORE:?set DATASTORE}")
    fi
fi

if [ "$STAGE" = confirm ]; then
    # One decode call per picked setting: the picks are single points, not a grid.
    picks=$(python -m style_prior.tune --show "$TUNED")
    echo "$picks"
    # The tuned length control has to be decoded here too, whatever EOS_BIAS says.
    EOS_BIAS="$EOS_BIAS $(awk '$1 == "length" { print $2 }' <<< "$picks")"
    # shellcheck disable=SC2206
    BIAS_ARGS=(--eos_bias $EOS_BIAS)
    while read -r kind target prior a b push; do
        [ "$kind" = fusion ] || continue
        need_lm "$target"
        PRIOR_ARGS=()
        if [ "$prior" = lm ]; then need_lm "$PRIOR_LM"; PRIOR_ARGS=(--prior_lm "$LM_ROOT/$PRIOR_LM"); fi
        echo "=== picked: $target LM, prior $prior, a=$a b=$b push=$push  $(date +%T)"
        # shellcheck disable=SC2086
        python -m style_prior.decode --run "$RUN_DIR" --sets $EVAL_SETS --scratch "$SCRATCH_RECAP" \
            --target_lm "$LM_ROOT/$target" --prior "$prior" "${PRIOR_ARGS[@]}" --a "$a" --b "$b" --push "$push" \
            --alpha "$ALPHA" "${BIAS_ARGS[@]}" "${SPICE_ARGS[@]}" "${OVERRIDES[@]}" "${DATASET_ARGS[@]}" \
            "${OUT_ARGS[@]}" < /dev/null
    done <<< "$picks"
else
    target_dirs=()
    for name in $TARGETS; do target_dirs+=("$LM_ROOT/$name"); done
    PRIOR_ARGS=()
    [[ " $PRIORS " == *" lm "* ]] && PRIOR_ARGS=(--prior_lm "$LM_ROOT/$PRIOR_LM")
    # shellcheck disable=SC2206
    [ -z "$EOS_BIAS" ] || BIAS_ARGS=(--eos_bias $EOS_BIAS)
    # shellcheck disable=SC2086
    python -m style_prior.decode --run "$RUN_DIR" --sets $EVAL_SETS --scratch "$SCRATCH_RECAP" \
        --target_lm "${target_dirs[@]}" --prior $PRIORS "${PRIOR_ARGS[@]}" --a $A --b $B --push $PUSH --alpha "$ALPHA" \
        "${BIAS_ARGS[@]}" "${SPICE_ARGS[@]}" "${OVERRIDES[@]}" "${DATASET_ARGS[@]}" "${OUT_ARGS[@]}"
fi
echo "=== summary  $(date +%T)"
python -m style_prior.summarize "$RUN_DIR" "${OUT_ARGS[@]}"
if [ "${BY_STYLE:-0}" = 1 ]; then
    echo "=== by reference style, with intervals  $(date +%T)"
    python -m style_prior.by_style "$RUN_DIR" "${OUT_ARGS[@]}"
fi
if [ "$STAGE" = confirm ]; then
    # FENSE needs two models from the internet. Without them the CIDEr tables below still stand.
    echo "=== FENSE  $(date +%T)"
    fense_failed=0
    python -m style_prior.fense "$RUN_DIR" "${OUT_ARGS[@]}" --models_dir "$FENSE_DIR" || fense_failed=1
    echo "=== the picks against what they have to beat  $(date +%T)"
    # shellcheck disable=SC2086
    python -m style_prior.confirm "$RESULTS" --tuned "$TUNED" ${CONFIRM_ARGS:-}
    if [ "$fense_failed" = 1 ]; then
        echo "=== done, but FENSE failed (see above): the last table has CIDEr only. Fix it and run clotho-fense, then this job again; nothing is decoded twice.  $(date)"
        exit 1
    fi
fi
echo "=== all done  $(date)"
