#!/bin/bash
# Check the demo's path from an audio file against finished runs: features,
# sound labels and captions must be the ones the runs were trained and
# evaluated on (demo/check_against_run.py). Needs a GPU for the Qwen model;
# takes a few minutes.
#
# From the repo root:
#   BEATS_CKPT=<the BEATs .pt the features were made with> \
#   sbatch -A "$RECAP_ACCOUNT" -q "${RECAP_QOS:-inferno}" --gres="gpu:${RECAP_GPU:-a100}:1" demo/phoenix_check.sbatch
#
# Settings (defaults in brackets):
#   RUNS       run folder names under $SCRATCH_RECAP/runs, or paths [the two demo runs]
#   AUDIO_DIR  the AudioCaps wav files [$PROJ/audiocaps_raw_audio]
#   CLIPS      clip ids always included [the three example clips]
#   N          clips in all [50]
#   PENALTIES  length penalties to compare captions at ["0 1"]
#
# As everywhere else, FEAT_DIR, CACHE_DIR and LABELS_DIR in the environment are
# not read: each run's settings.txt says which inputs it was trained with.

#SBATCH --job-name=recap-demo-check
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
RUNS=${RUNS:-c_paper_k0_lab5_beats-medium_s42 c_paper_k0_lab5_prefix_plr1e-3_wu1_beats-lr2e-5_s42}
AUDIO_DIR=${AUDIO_DIR:-$PROJ/audiocaps_raw_audio}
BEATS_CKPT=${BEATS_CKPT:?set BEATS_CKPT to the BEATs .pt the features were made with (its name is in the features folder, encoder.txt)}
CLIPS=${CLIPS-dxow2DcTrwk_70 9dLLsZVRSZI_110 0ury8KHQdL4_480}
N=${N:-50}
PENALTIES=${PENALTIES:-0 1}
export HF_HOME=${HF_HOME:-$PROJ/.cache/huggingface}
export SCRATCH_RECAP
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"      # the repo

run_dirs=()
for run in $RUNS; do
    case $run in */*) dir=${run%/} ;; *) dir=$SCRATCH_RECAP/runs/$run ;; esac
    for f in model.safetensors config.json settings.txt; do
        [ -f "$dir/$f" ] || { echo "$dir has no $f: not a finished run" >&2; exit 1; }
    done
    run_dirs+=("$dir")
done
[ -d "$AUDIO_DIR" ] || { echo "no audio folder $AUDIO_DIR; set AUDIO_DIR" >&2; exit 1; }
[ -f "$BEATS_CKPT" ] || { echo "no BEATs checkpoint $BEATS_CKPT" >&2; exit 1; }
echo "runs: ${run_dirs[*]}"
echo "audio: $AUDIO_DIR  beats: $BEATS_CKPT"
echo "clips: $N, always including: ${CLIPS:-none}  penalties: $PENALTIES"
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

CLIP_ARGS=()
[ -z "$CLIPS" ] || CLIP_ARGS=(--clips $CLIPS)
# shellcheck disable=SC2086
python -m demo.check_against_run --run "${run_dirs[@]}" --audio_dir "$AUDIO_DIR" \
    --beats_checkpoint "$BEATS_CKPT" --n "$N" --penalties $PENALTIES --scratch "$SCRATCH_RECAP" "${CLIP_ARGS[@]}"
echo "=== all done  $(date)"
