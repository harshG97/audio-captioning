#!/bin/bash
# The EnCLAP extension, in the enclap environment (EnCLAP's pinned versions; see
# README.md, "EnCLAP"). Submit through style_prior/submit.sh:
#   style_prior/submit.sh enclap-features
#   CHECKPOINT=audiocaps|clotho style_prior/submit.sh enclap-repro
#
# STAGE=features  EnCodec codes and CLAP embeddings, made with EnCLAP's own
#                 preprocessing calls (style_prior/enclap_features.py), for
#                 AudioCaps validation and test (AC_DATA) and Clotho validation
#                 and evaluation (CLOTHO_DATA), in FEATURES. What is made is kept,
#                 so a job submitted again continues.
# STAGE=repro     the reproduction gate of one checkpoint: their test CSV pointed
#                 at FEATURES, their evaluate.py unchanged, then gate.json in
#                 ENCLAP_ROOT/<CHECKPOINT>/repro. The job fails if the gate does.
# STAGE=decode    in the audio environment (CONDA_ENV), with style_prior.enclap_decode:
#                 the home check against the gate's captions, then plain
#                 decoding of the other dataset (DATASET) into DECODE_OUT.
# Torch 1.13 has no kernels for H100 or H200 cards: features and repro run on A100 (or V100).

#SBATCH --job-name=recap-style-enclap
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

ANACONDA_MODULE=${ANACONDA_MODULE:-anaconda3}
ENCLAP_ENV=${ENCLAP_ENV:-enclap}
CONDA_ENV=${CONDA_ENV:-audio}                                   # ours: for STAGE=decode
PROJ=${PROJ:-/storage/project/r-amadabhushi9-ext_em/hgupta312}
SCRATCH_RECAP=${SCRATCH_RECAP:-$HOME/scratch/recap}
STAGE=${STAGE:?set STAGE to features, repro or decode (style_prior/submit.sh sets it)}
ENCLAP_ROOT=${ENCLAP_ROOT:-$SCRATCH_RECAP/enclap}
ENCLAP_DIR=${ENCLAP_DIR:-$ENCLAP_ROOT/code}                    # their repository
CLAP_CKPT=${CLAP_CKPT:-$ENCLAP_ROOT/clap/630k-audioset-fusion-best.pt}
FEATURES=${FEATURES:-$ENCLAP_ROOT/features}
AUDIO_DIR=${AUDIO_DIR:-$PROJ/audiocaps_raw_audio}             # AudioCaps audio
AC_DATA=${AC_DATA:-data}                                       # val.csv (495 clips), test.csv (975)
CLOTHO_DIR=${CLOTHO_DIR:-$PROJ/clotho}
CLOTHO_AUDIO_VAL=${CLOTHO_AUDIO_VAL:-$CLOTHO_DIR/validation}
CLOTHO_AUDIO_TEST=${CLOTHO_AUDIO_TEST:-$CLOTHO_DIR/evaluation}
CLOTHO_DATA=${CLOTHO_DATA:-$SCRATCH_RECAP/clotho}              # val.csv, test.csv from clotho-prepare
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"      # the repo: the CSV paths are relative to it

echo "stage: $STAGE"
echo "EnCLAP: $ENCLAP_DIR  CLAP: $CLAP_CKPT  features: $FEATURES"
need=("$ENCLAP_DIR/inference.py" "$ENCLAP_DIR/evaluate.py" "$CLAP_CKPT")
case $STAGE in
    features)
        echo "AudioCaps: $AC_DATA/val.csv, $AC_DATA/test.csv  audio: $AUDIO_DIR"
        echo "Clotho: $CLOTHO_DATA/val.csv, $CLOTHO_DATA/test.csv  audio: $CLOTHO_AUDIO_VAL, $CLOTHO_AUDIO_TEST"
        need+=("$AC_DATA/val.csv" "$AC_DATA/test.csv" "$CLOTHO_DATA/val.csv" "$CLOTHO_DATA/test.csv") ;;
    repro)
        CHECKPOINT=${CHECKPOINT:?set CHECKPOINT to audiocaps or clotho}
        case $CHECKPOINT in audiocaps|clotho) ;; *) echo "CHECKPOINT is audiocaps or clotho (got $CHECKPOINT)" >&2; exit 1 ;; esac
        CKPT_DIR=${CKPT_DIR:-$ENCLAP_ROOT/checkpoints/$CHECKPOINT/base}
        THEIR_CSV=$ENCLAP_DIR/csv/$CHECKPOINT/test.csv
        OUT=$ENCLAP_ROOT/$CHECKPOINT/repro
        echo "checkpoint: $CKPT_DIR  their test CSV: $THEIR_CSV  results: $OUT"
        need+=("$CKPT_DIR/config.json" "$CKPT_DIR/pytorch_model.bin" "$THEIR_CSV" "$FEATURES/features.txt") ;;
    decode)
        CHECKPOINT=${CHECKPOINT:?set CHECKPOINT to audiocaps or clotho}
        case $CHECKPOINT in audiocaps|clotho) ;; *) echo "CHECKPOINT is audiocaps or clotho (got $CHECKPOINT)" >&2; exit 1 ;; esac
        CKPT_DIR=${CKPT_DIR:-$ENCLAP_ROOT/checkpoints/$CHECKPOINT/base}
        HOME_DIR=$ENCLAP_ROOT/$CHECKPOINT/repro
        DATASET=${DATASET:?set DATASET (the other dataset)}
        DECODE_OUT=${DECODE_OUT:?set DECODE_OUT (the results folder)}
        EVAL_SETS=${EVAL_SETS:?set EVAL_SETS (name:csv:split)}
        echo "checkpoint: $CKPT_DIR  home check: $HOME_DIR  dataset: $DATASET  sets: $EVAL_SETS  results: $DECODE_OUT"
        need+=("$CKPT_DIR/pytorch_model.bin" "$HOME_DIR/gate.json" "$HOME_DIR/test_ours.csv" "$HOME_DIR/captions.csv"
               "$FEATURES/features.txt")
        for spec in $EVAL_SETS; do need+=("$(echo "$spec" | cut -d: -f2)"); done ;;
    *) echo "STAGE is features, repro or decode (got $STAGE)" >&2; exit 1 ;;
esac
for f in "${need[@]}"; do
    [ -f "$f" ] || [ "${DRY_RUN:-0}" = 1 ] || { echo "missing $f" >&2; exit 1; }
done
if [ "${DRY_RUN:-0}" = 1 ]; then exit 0; fi

# ---------- environment ----------
if [ "${SKIP_CONDA:-0}" != 1 ]; then
    module load "$ANACONDA_MODULE"
    eval "$(conda shell.bash hook)"
    if [ "$STAGE" = decode ]; then conda activate "$CONDA_ENV"; else conda activate "$ENCLAP_ENV"; fi
fi
echo "host: $(hostname)  job: ${SLURM_JOB_ID:-local}  start: $(date)"
echo "code: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)  EnCLAP: $(git -C "$ENCLAP_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
python -c "import torch, transformers; print('torch', torch.__version__, '| transformers', transformers.__version__, '| cuda', torch.cuda.is_available())"
if [ "${ALLOW_CPU:-0}" != 1 ]; then
    python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 'CUDA not available (in enclap, torch 1.13 runs on A100 or V100 cards)')"
fi

if [ "$STAGE" = features ]; then
    echo "=== features  $(date +%T)"
    python -m style_prior.enclap_features features --out "$FEATURES" --clap_ckpt "$CLAP_CKPT" \
        --enclap_dir "$ENCLAP_DIR" \
        --set "audiocaps:val:$AC_DATA/val.csv:$AUDIO_DIR" --set "audiocaps:test:$AC_DATA/test.csv:$AUDIO_DIR" \
        --set "clotho:val:$CLOTHO_DATA/val.csv:$CLOTHO_AUDIO_VAL" --set "clotho:test:$CLOTHO_DATA/test.csv:$CLOTHO_AUDIO_TEST"
    cat "$FEATURES/features.txt"
elif [ "$STAGE" = decode ]; then
    echo "=== decode  $(date +%T)"
    # shellcheck disable=SC2086
    python -m style_prior.enclap_decode --checkpoint "$CHECKPOINT" --checkpoint_dir "$CKPT_DIR" \
        --enclap_dir "$ENCLAP_DIR" --features "$FEATURES" --home_check "$HOME_DIR" --dataset "$DATASET" \
        --sets $EVAL_SETS --output_dir "$DECODE_OUT" ${DECODE_ARGS:-}
else
    java -version 2>&1 | head -1 || { echo "aac-metrics needs Java in $ENCLAP_ENV (README.md, \"EnCLAP\")" >&2; exit 1; }
    mkdir -p "$OUT"
    REPO=$(pwd)
    echo "=== their test CSV, pointed at our features  $(date +%T)"
    python -m style_prior.enclap_features gate-csv --theirs "$THEIR_CSV" --dataset "$CHECKPOINT" \
        --features "$FEATURES" --out "$OUT/test_ours.csv"
    echo "=== their evaluate.py  $(date +%T)"
    (cd "$ENCLAP_DIR" && python evaluate.py --ckpt "$CKPT_DIR" --clap_ckpt "$CLAP_CKPT" --test_csv "$OUT/test_ours.csv" \
        --from_preprocessed --encodec_path "$FEATURES/$CHECKPOINT/encodec" --clap_path "$FEATURES/$CHECKPOINT/clap" \
        --save_path "$OUT/captions.csv") 2>&1 | tee "$OUT/evaluate.log"
    echo "=== the gate  $(date +%T)"
    cd "$REPO"
    python -m style_prior.enclap_features gate --checkpoint "$CHECKPOINT" --checkpoint_dir "$CKPT_DIR" \
        --clap_ckpt "$CLAP_CKPT" --test_csv "$OUT/test_ours.csv" --captions "$OUT/captions.csv" \
        --log "$OUT/evaluate.log" --features "$FEATURES" --enclap_dir "$ENCLAP_DIR" --out "$OUT/gate.json"
fi
echo "=== all done  $(date)"
