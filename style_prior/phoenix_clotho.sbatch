#!/bin/bash
# Clotho for the style-prior swap: its captions, its features and its
# language model. Decoding is the decode stage of phoenix_style_prior.sbatch.
# See README.md here, "Another dataset".
#
# Submit through style_prior/submit.sh (from the repo root):
#   RUN=<run> BEATS_CKPT=<.pt> style_prior/submit.sh clotho-prepare
#   RUN=<run> style_prior/submit.sh clotho-lm
#   RUN=<run> BEATS_CKPT=<.pt> style_prior/submit.sh clotho-trainset   (stage 4)
#
# STAGE=prepare  writes Clotho's caption files in the project's form to
#                CLOTHO_DATA, then BEATs features of the validation and
#                evaluation clips for each of VARIANTS to
#                ${CLOTHO_FEAT_ROOT}_<variant>/. The run names the features it
#                was trained on; before features are written, clips of the
#                run's own dataset are encoded again and must match them.
#                SPLITS (default "val test") are the splits encoded; with
#                train among them (stage 4, submit.sh clotho-trainset) the
#                development clips are encoded too, and RUN_INPUTS_ROOT
#                gets the folder a captioner trained on Clotho reads,
#                ${RUN_INPUTS_ROOT}_<variant>/ (style_prior/clotho_run.py).
# STAGE=lm       trains the language model `clotho` on the development
#                captions, next to the other language models in STYLE_DIR,
#                and prints how well it and COMPARE_LMS fit the references.
#                The run gives the tokenizer; its weights are not used.
#
# What is already there is kept, so a resubmitted job continues.

#SBATCH --job-name=recap-style-clotho
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

ANACONDA_MODULE=${ANACONDA_MODULE:-anaconda3}
CONDA_ENV=${CONDA_ENV:-audio}
PROJ=${PROJ:-/storage/project/r-amadabhushi9-ext_em/hgupta312}
SCRATCH_RECAP=${SCRATCH_RECAP:-$HOME/scratch/recap}
STYLE_DIR=${STYLE_DIR:-$SCRATCH_RECAP/style_prior}
STAGE=${STAGE:?set STAGE to prepare or lm (style_prior/submit.sh sets it)}
RUN_DIR=${RUN_DIR:?set RUN_DIR to a finished run folder (style_prior/submit.sh sets it from RUN)}
RUN_DIR=${RUN_DIR%/}
CLOTHO_DIR=${CLOTHO_DIR:-$PROJ/clotho}                  # the downloaded files: clotho_captions_*.csv, validation/, evaluation/
CLOTHO_AUDIO_TRAIN=${CLOTHO_AUDIO_TRAIN:-$CLOTHO_DIR/development}  # prepare with SPLITS including train
CLOTHO_AUDIO_VAL=${CLOTHO_AUDIO_VAL:-$CLOTHO_DIR/validation}    # prepare: the unpacked audio, if it is somewhere else
CLOTHO_AUDIO_TEST=${CLOTHO_AUDIO_TEST:-$CLOTHO_DIR/evaluation}
CLOTHO_DATA=${CLOTHO_DATA:-$SCRATCH_RECAP/clotho}       # the caption files in the project's form
CLOTHO_FEAT_ROOT=${CLOTHO_FEAT_ROOT:-$SCRATCH_RECAP/features_beats_clotho}
VARIANTS=${VARIANTS:-first10 windows}                   # prepare: how a long clip is shown to the captioner
SPLITS=${SPLITS:-val test}                              # prepare: which splits get features
RUN_INPUTS_ROOT=${RUN_INPUTS_ROOT:-$SCRATCH_RECAP/clotho_run}   # prepare with train: the training job's folder
AUDIO_DIR=${AUDIO_DIR:-$PROJ/audiocaps_raw_audio}       # prepare: the run's own audio, for the encoder check
CHECK_CSV=${CHECK_CSV:-data/paper_split/test.csv}       # prepare: clips of the run's own dataset to encode again
CHECK_SPLIT=${CHECK_SPLIT:-test}
BASE_LM=${BASE_LM:-gpt2}                                # lm: the pretrained model it starts from
LM_EPOCHS=${LM_EPOCHS:-3}
COMPARE_LMS=${COMPARE_LMS:-all long}                    # lm: language models to set next to it in the table
export HF_HOME=${HF_HOME:-$PROJ/.cache/huggingface}
export SCRATCH_RECAP
WORKERS=${SLURM_CPUS_PER_TASK:-8}
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"      # the repo: the CSV paths are relative to it

case $STAGE in prepare|lm) ;; *) echo "STAGE must be prepare or lm (got $STAGE)" >&2; exit 1 ;; esac
for f in model.safetensors config.json settings.txt; do
    [ -f "$RUN_DIR/$f" ] || { echo "$RUN_DIR has no $f: not a finished run" >&2; exit 1; }
done
LM_ROOT=$STYLE_DIR/lms
echo "stage: $STAGE"
echo "run: $RUN_DIR"
echo "clotho files: $CLOTHO_DIR"
echo "caption files: $CLOTHO_DATA"
if [ "$STAGE" = prepare ]; then
    BEATS_CKPT=${BEATS_CKPT:?set BEATS_CKPT to the BEATs .pt checkpoint the features of the run were made with}
    for split in $SPLITS; do
        case $split in train|val|test) ;; *) echo "SPLITS are train, val and test (got $split)" >&2; exit 1 ;; esac
    done
    echo "features: ${CLOTHO_FEAT_ROOT}_<variant> for: $VARIANTS, splits: $SPLITS"
    [[ " $SPLITS " != *" train "* ]] || echo "inputs of a captioner trained on Clotho: ${RUN_INPUTS_ROOT}_<variant>"
    echo "checkpoint: $BEATS_CKPT"
    [ -f "$BEATS_CKPT" ] || [ "${DRY_RUN:-0}" = 1 ] || { echo "BEATS_CKPT=$BEATS_CKPT not found" >&2; exit 1; }
else
    echo "language model: $LM_ROOT/clotho (from $BASE_LM, $LM_EPOCHS epochs), compared with: $COMPARE_LMS"
fi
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

# The caption files take seconds and both stages read them, so they are
# written again each time: what the language model and the references are
# made from is always what the downloaded files say now.
echo "=== caption files  $(date +%T)"
python -m style_prior.clotho_captions --clotho_dir "$CLOTHO_DIR" --out_dir "$CLOTHO_DATA"

if [ "$STAGE" = prepare ]; then
    HOME_FEAT_DIR=$(python -m style_prior.run_settings --run "$RUN_DIR" --show feat_dir)
    echo "the run's features: $HOME_FEAT_DIR"
    for variant in $VARIANTS; do
        for split in $SPLITS; do
            case $split in train) audio=$CLOTHO_AUDIO_TRAIN ;; val) audio=$CLOTHO_AUDIO_VAL ;; test) audio=$CLOTHO_AUDIO_TEST ;; esac
            [ -d "$audio" ] || { echo "no $audio (the unpacked $split audio; set CLOTHO_AUDIO_TRAIN / CLOTHO_AUDIO_VAL / CLOTHO_AUDIO_TEST if it is elsewhere)" >&2; exit 1; }
            echo "=== features $variant / $split  $(date +%T)"
            python -m style_prior.clotho_features --checkpoint "$BEATS_CKPT" --like "$HOME_FEAT_DIR" \
                --audio_dir "$audio" --captions_csv "$CLOTHO_DATA/$split.csv" --split "$split" \
                --variant "$variant" --output_dir "${CLOTHO_FEAT_ROOT}_$variant" \
                --check_audio_dir "$AUDIO_DIR" --check_csv "$CHECK_CSV" --check_split "$CHECK_SPLIT" \
                --num_workers "$WORKERS"
        done
        if [[ " $SPLITS " == *" train "* ]]; then
            echo "=== the inputs of a captioner trained on Clotho, $variant  $(date +%T)"
            python -m style_prior.clotho_run inputs --clotho_data "$CLOTHO_DATA" --features "${CLOTHO_FEAT_ROOT}_$variant" \
                --like "$HOME_FEAT_DIR" --output_dir "${RUN_INPUTS_ROOT}_$variant"
        fi
    done
    echo "=== all done  $(date)"
    exit 0
fi

# ---------- lm ----------
# style_lm.json is written last, so a model cut off halfway is trained again.
if [ -f "$LM_ROOT/clotho/style_lm.json" ]; then
    echo "=== language model clotho: kept ($LM_ROOT/clotho)"
else
    echo "=== language model clotho  $(date +%T)"
    python -m style_prior.train_style_lm --captions "$CLOTHO_DATA/clotho.json" --captioner "$RUN_DIR" \
        --base_model "$BASE_LM" --epochs "$LM_EPOCHS" --output_dir "$LM_ROOT/clotho"
fi
lm_dirs=("$LM_ROOT/clotho")
for name in $COMPARE_LMS; do
    if [ -f "$LM_ROOT/$name/style_lm.json" ]; then
        lm_dirs+=("$LM_ROOT/$name")
    else
        echo "note: no language model $LM_ROOT/$name to compare with (style_prior/submit.sh lms trains it)"
    fi
done
echo "=== how well each language model fits the reference captions  $(date +%T)"
python -m style_prior.perplexity --lm "${lm_dirs[@]}" \
    --csv "audiocaps_test:$CHECK_CSV" "clotho_val:$CLOTHO_DATA/val.csv" "clotho_eval:$CLOTHO_DATA/test.csv" \
    --output "$STYLE_DIR/perplexity_clotho.json" | tee "$STYLE_DIR/perplexity_clotho.txt"
echo "=== all done  $(date)"
