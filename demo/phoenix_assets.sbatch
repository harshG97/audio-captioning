#!/bin/bash
# Build the demo's assets folder from the two finished runs: copy what the
# page loads, then caption the three example clips with the copy and hold
# them against the runs' own captions (demo/prepare_assets.py). Needs a GPU
# for the Qwen model; takes a few minutes.
#
# From the repo root:
#   BEATS_CKPT=<the BEATs .pt the features were made with> \
#   sbatch -A "$RECAP_ACCOUNT" -q "${RECAP_QOS:-inferno}" --gres="gpu:${RECAP_GPU:-a100}:1" demo/phoenix_assets.sbatch
#
# Settings (defaults in brackets):
#   OUT        the folder to make; must not exist yet, or be empty [$SCRATCH_RECAP/demo_assets]
#   GPT2_RUN   run folder name under $SCRATCH_RECAP/runs, or a path [the one in demo/settings.py]
#   QWEN_RUN   the same for the Qwen model
#   AUDIO_DIR  the AudioCaps wav files [$PROJ/audiocaps_raw_audio]
#   CLIPS      the example clips, in page order [the three in demo/settings.py]
#
# The length penalty is the one in demo/settings.py.
# FEAT_DIR, CACHE_DIR and LABELS_DIR in the environment are not read.

#SBATCH --job-name=recap-demo-assets
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

ANACONDA_MODULE=${ANACONDA_MODULE:-anaconda3}
CONDA_ENV=${CONDA_ENV:-audio}
PROJ=${PROJ:-/storage/project/r-amadabhushi9-ext_em/hgupta312}
SCRATCH_RECAP=${SCRATCH_RECAP:-$HOME/scratch/recap}
OUT=${OUT:-$SCRATCH_RECAP/demo_assets}
AUDIO_DIR=${AUDIO_DIR:-$PROJ/audiocaps_raw_audio}
BEATS_CKPT=${BEATS_CKPT:?set BEATS_CKPT to the BEATs .pt the features were made with (its name is in the features folder, encoder.txt)}
export HF_HOME=${HF_HOME:-$PROJ/.cache/huggingface}
export SCRATCH_RECAP
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"      # the repo

RUN_ARGS=()
[ -z "${GPT2_RUN:-}" ] || RUN_ARGS+=("gpt2-medium=$GPT2_RUN")
[ -z "${QWEN_RUN:-}" ] || RUN_ARGS+=("qwen=$QWEN_RUN")
[ -d "$AUDIO_DIR" ] || { echo "no audio folder $AUDIO_DIR; set AUDIO_DIR" >&2; exit 1; }
[ -f "$BEATS_CKPT" ] || { echo "no BEATs checkpoint $BEATS_CKPT" >&2; exit 1; }
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then
    echo "$OUT is not empty; remove it or set OUT to a new folder" >&2; exit 1
fi
echo "out: $OUT"
echo "runs: ${RUN_ARGS[*]:-the two in demo/settings.py}"
echo "audio: $AUDIO_DIR  beats: $BEATS_CKPT"
if [ "${DRY_RUN:-0}" = 1 ]; then exit 0; fi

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

python -m demo.prepare_assets --audio_dir "$AUDIO_DIR" --beats_checkpoint "$BEATS_CKPT" --out "$OUT" \
    --scratch "$SCRATCH_RECAP" ${RUN_ARGS[@]+--runs "${RUN_ARGS[@]}"} ${CLIPS:+--clips $CLIPS}
echo "=== all done  $(date)"
