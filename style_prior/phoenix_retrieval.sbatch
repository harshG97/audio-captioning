#!/bin/bash
# Stage 3: the retrieval caches the captioners with retrieved captions need
# on Clotho (style_prior/retrieve.py). Submit through style_prior/submit.sh:
#   style_prior/submit.sh retrieval-laion
#   style_prior/submit.sh retrieval-drcap
#
# STAGE=laion  1. laion-check: the LAION encoder as run here must give the
#                 AudioCaps test caches the runs were trained with
#                 (CACHE_LIKE/retrieved_top4_test.json), or the job stops.
#              2. clotho: caches for Clotho validation and evaluation from
#                 the Clotho development captions (ds-clotho) and the
#                 AudioCaps training captions (ds-ac), in OUT_ROOT_laion.
# STAGE=drcap  1. drcap-check: DRCap's CLAP must retrieve on Clotho's
#                 evaluation set as its training log says, or the job stops.
#              2. audiocaps: the training caches for the new captioners, in
#                 FEATURES_DRCAP, for exactly the clips of CACHE_LIKE.
#              3. clotho: as for laion, in OUT_ROOT_drcap.
# STAGE=reverse-<laion|drcap>   stage 4, captioners trained on Clotho
#                 (style_prior/submit.sh retrieval-reverse-drcap). Needs the
#                 retriever's check passed (OUT_ROOT_<retriever>/check_*.json).
#              1. clotho-train: training caches for the Clotho clips (the
#                 development captions; a clip's own excluded), in
#                 TRAIN_CACHES_ROOT_<retriever>.
#              2. audiocaps-eval: caches for the full AudioCaps validation and
#                 test sets (AC_DATA) from ds-ac and ds-clotho, in
#                 AC_RETRIEVAL_ROOT_<retriever>.
# What is already made is kept, so a job submitted again continues.

#SBATCH --job-name=recap-style-retrieval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

ANACONDA_MODULE=${ANACONDA_MODULE:-anaconda3}
CONDA_ENV=${CONDA_ENV:-audio}
PROJ=${PROJ:-/storage/project/r-amadabhushi9-ext_em/hgupta312}
SCRATCH_RECAP=${SCRATCH_RECAP:-$HOME/scratch/recap}
STAGE=${STAGE:?set STAGE to laion, drcap, reverse-laion or reverse-drcap (style_prior/submit.sh sets it)}
AUDIO_DIR=${AUDIO_DIR:-$PROJ/audiocaps_raw_audio}             # AudioCaps audio
CLOTHO_DIR=${CLOTHO_DIR:-$PROJ/clotho}
CLOTHO_AUDIO_TRAIN=${CLOTHO_AUDIO_TRAIN:-$CLOTHO_DIR/development}
CLOTHO_AUDIO_VAL=${CLOTHO_AUDIO_VAL:-$CLOTHO_DIR/validation}
CLOTHO_AUDIO_TEST=${CLOTHO_AUDIO_TEST:-$CLOTHO_DIR/evaluation}
CLOTHO_DATA=${CLOTHO_DATA:-$SCRATCH_RECAP/clotho}              # train/val/test.csv from clotho-prepare
CACHE_LIKE=${CACHE_LIKE:-$SCRATCH_RECAP/features_unfused}     # the LAION caches the runs trained with
OUT_ROOT=${OUT_ROOT:-$SCRATCH_RECAP/clotho_retrieval}          # -> ${OUT_ROOT}_<retriever>
FEATURES_DRCAP=${FEATURES_DRCAP:-$SCRATCH_RECAP/features_drcap}
DRCAP_DIR=${DRCAP_DIR:-$HOME/models/drcap_clap}
DRCAP_CKPT=${DRCAP_CKPT:-$DRCAP_DIR/DRCap/clap/best_model.pt}
DRCAP_LOG=${DRCAP_LOG:-$DRCAP_DIR/DRCap/clap/logging/output.txt}
TEXT_DIR=${TEXT_DIR:-$DRCAP_DIR/roberta-base}
DATA_DIR=${DATA_DIR:-data/paper_split}
AC_DATA=${AC_DATA:-data}                                       # stage 4: the full AudioCaps val and test sets
TRAIN_CACHES_ROOT=${TRAIN_CACHES_ROOT:-$SCRATCH_RECAP/clotho_run}         # -> ${TRAIN_CACHES_ROOT}_<retriever>
AC_RETRIEVAL_ROOT=${AC_RETRIEVAL_ROOT:-$SCRATCH_RECAP/audiocaps_retrieval} # -> ${AC_RETRIEVAL_ROOT}_<retriever>
WORKERS=${SLURM_CPUS_PER_TASK:-8}
export HF_HOME=${HF_HOME:-$PROJ/.cache/huggingface}
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"      # the repo: the CSV paths are relative to it

case $STAGE in laion|drcap|reverse-laion|reverse-drcap) ;; *) echo "STAGE must be laion or drcap, or reverse-laion or reverse-drcap for stage 4 (got $STAGE)" >&2; exit 1 ;; esac
RETRIEVER=${STAGE#reverse-}
OUT=${OUT_ROOT}_$RETRIEVER
echo "stage: $STAGE"
if [ "$STAGE" != "$RETRIEVER" ]; then
    echo "check: $OUT/check_$RETRIEVER.json"
    echo "Clotho training caches: ${TRAIN_CACHES_ROOT}_$RETRIEVER  (audio: $CLOTHO_AUDIO_TRAIN, $CLOTHO_AUDIO_VAL, $CLOTHO_AUDIO_TEST)"
    echo "AudioCaps caches: ${AC_RETRIEVAL_ROOT}_$RETRIEVER  (clips: $AC_DATA/val.csv, $AC_DATA/test.csv; ds-ac: $DATA_DIR/train.csv)"
    for f in "$CLOTHO_DATA/train.csv" "$CLOTHO_DATA/val.csv" "$CLOTHO_DATA/test.csv" "$AC_DATA/val.csv" "$AC_DATA/test.csv" \
             "$DATA_DIR/train.csv" "$OUT/check_$RETRIEVER.json"; do
        [ -f "$f" ] || [ "${DRY_RUN:-0}" = 1 ] || { echo "missing $f" >&2; exit 1; }
    done
    [ -d "$CLOTHO_AUDIO_TRAIN" ] || [ "${DRY_RUN:-0}" = 1 ] || { echo "no $CLOTHO_AUDIO_TRAIN (Clotho's development audio, unpacked)" >&2; exit 1; }
fi
echo "caches: $OUT$([ "$STAGE" = drcap ] && echo "  training caches: $FEATURES_DRCAP")"
echo "clotho captions: $CLOTHO_DATA  audio: $CLOTHO_AUDIO_VAL, $CLOTHO_AUDIO_TEST"
echo "audiocaps audio: $AUDIO_DIR  LAION caches the runs trained with: $CACHE_LIKE"
[ "$STAGE" = laion ] || echo "DRCap checkpoint: $DRCAP_CKPT  log: $DRCAP_LOG  text: $TEXT_DIR"
for f in "$CLOTHO_DATA/train.csv" "$CLOTHO_DATA/val.csv" "$CLOTHO_DATA/test.csv" "$CACHE_LIKE/retrieved_top4_test.json"; do
    [ -f "$f" ] || [ "${DRY_RUN:-0}" = 1 ] || { echo "missing $f" >&2; exit 1; }
done
if [ "$RETRIEVER" = drcap ]; then
    for f in "$DRCAP_CKPT" "$DRCAP_LOG" "$TEXT_DIR/config.json"; do
        [ -f "$f" ] || [ "${DRY_RUN:-0}" = 1 ] || {
            echo "missing $f (the text files: python -m style_prior.drcap_clap --download --text_dir $TEXT_DIR, on a login node)" >&2; exit 1; }
    done
fi
if [ "${DRY_RUN:-0}" = 1 ]; then exit 0; fi

# ---------- environment ----------
if [ "${SKIP_CONDA:-0}" != 1 ]; then
    module load "$ANACONDA_MODULE"
    eval "$(conda shell.bash hook)"
    conda activate "$CONDA_ENV"
fi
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
if [ "$RETRIEVER" = drcap ]; then
    python -c "import torchlibrosa" 2>/dev/null || {
        echo "DRCap's CLAP needs torchlibrosa: pip install --no-deps torchlibrosa==0.1.0 (in $CONDA_ENV)" >&2; exit 1; }
fi

if [ "$STAGE" != "$RETRIEVER" ]; then
    ARGS=(--retriever "$RETRIEVER" --check_dir "$OUT" --workers "$WORKERS")
    [ "$RETRIEVER" = laion ] || ARGS+=(--checkpoint "$DRCAP_CKPT" --text_dir "$TEXT_DIR")
    echo "=== Clotho training caches  $(date +%T)"
    python -m style_prior.retrieve clotho-train "${ARGS[@]}" --out_dir "${TRAIN_CACHES_ROOT}_$RETRIEVER" \
        --clotho_data "$CLOTHO_DATA" --audio_train "$CLOTHO_AUDIO_TRAIN" --audio_val "$CLOTHO_AUDIO_VAL" \
        --audio_test "$CLOTHO_AUDIO_TEST"
    echo "=== AudioCaps caches  $(date +%T)"
    python -m style_prior.retrieve audiocaps-eval "${ARGS[@]}" --out_dir "${AC_RETRIEVAL_ROOT}_$RETRIEVER" \
        --clotho_data "$CLOTHO_DATA" --audio_dir "$AUDIO_DIR" --ac_data "$AC_DATA" --ac_train_csv "$DATA_DIR/train.csv"
    ls -l "${TRAIN_CACHES_ROOT}_$RETRIEVER" "${AC_RETRIEVAL_ROOT}_$RETRIEVER"
elif [ "$STAGE" = laion ]; then
    echo "=== laion-check  $(date +%T)"
    python -m style_prior.retrieve laion-check --out_dir "$OUT" --like_cache_dir "$CACHE_LIKE" \
        --audio_dir "$AUDIO_DIR" --test_csv "$DATA_DIR/test.csv" --train_csv "$DATA_DIR/train.csv" --workers "$WORKERS"
    echo "=== clotho caches  $(date +%T)"
    python -m style_prior.retrieve clotho --retriever laion --out_dir "$OUT" --clotho_data "$CLOTHO_DATA" \
        --audio_val "$CLOTHO_AUDIO_VAL" --audio_test "$CLOTHO_AUDIO_TEST" --ac_train_csv "$DATA_DIR/train.csv" \
        --workers "$WORKERS"
else
    DRCAP_ARGS=(--checkpoint "$DRCAP_CKPT" --text_dir "$TEXT_DIR" --workers "$WORKERS")
    echo "=== drcap-check  $(date +%T)"
    python -m style_prior.retrieve drcap-check --out_dir "$OUT" "${DRCAP_ARGS[@]}" --log "$DRCAP_LOG" \
        --clotho_csv "$CLOTHO_DATA/test.csv" --clotho_audio_dir "$CLOTHO_AUDIO_TEST"
    echo "=== audiocaps training caches  $(date +%T)"
    python -m style_prior.retrieve audiocaps --retriever drcap --out_dir "$FEATURES_DRCAP" "${DRCAP_ARGS[@]}" \
        --check_dir "$OUT" --like_cache_dir "$CACHE_LIKE" --audio_dir "$AUDIO_DIR" --data_dir "$DATA_DIR"
    echo "=== clotho caches  $(date +%T)"
    python -m style_prior.retrieve clotho --retriever drcap --out_dir "$OUT" "${DRCAP_ARGS[@]}" \
        --clotho_data "$CLOTHO_DATA" --audio_val "$CLOTHO_AUDIO_VAL" --audio_test "$CLOTHO_AUDIO_TEST" \
        --ac_train_csv "$DATA_DIR/train.csv"
fi
echo "=== all done  $(date)"
ls -l "$OUT"
