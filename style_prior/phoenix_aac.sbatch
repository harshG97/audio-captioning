#!/bin/bash
# The standard audio-captioning metrics for a style_prior results folder, on CPU.
# Submit with style_prior/submit.sh clotho-aac (see README.md, "Reference metrics").
#
#   1. in the aac-metrics environment (AAC_ENV): style_prior.aac_scores scores every
#      captions file not scored yet (METEOR, SPIDEr-FL with CIDEr-D and SPICE, FENSE);
#   2. in the captioner's environment (CONDA_ENV): style_prior.aac_check sets the
#      package's CIDEr-D and FENSE against the project's own and writes aac.txt;
#   3. if TUNED names the picks: style_prior.confirm again, now with the new metrics.
#
# Needs: DECODE_OUT (the results folder). The aac-metrics environment has to be
# made once, with its tools and models downloaded, on a login node (README.md).
#SBATCH --job-name=recap-style-aac
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

ANACONDA_MODULE=${ANACONDA_MODULE:-anaconda3}
AAC_ENV=${AAC_ENV:-aacm}
CONDA_ENV=${CONDA_ENV:-audio}
RESULTS=${DECODE_OUT:?set DECODE_OUT to the results folder (style_prior/submit.sh clotho-aac sets it)}
RESULTS=${RESULTS%/}
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"      # the repo

echo "stage: aac"
echo "results: $RESULTS"
echo "environments: $AAC_ENV (aac-metrics), $CONDA_ENV (the captioner)"
[ -z "${TUNED:-}" ] || echo "picks: $TUNED"
[ -f "$RESULTS/inputs.txt" ] || [ "${DRY_RUN:-0}" = 1 ] || { echo "$RESULTS holds no style_prior results" >&2; exit 1; }
if [ "${DRY_RUN:-0}" = 1 ]; then exit 0; fi

use_env() {
    echo "environment: $1"
    if [ "${SKIP_CONDA:-0}" != 1 ]; then
        conda activate "$1"
    fi
}
if [ "${SKIP_CONDA:-0}" != 1 ]; then
    module load "$ANACONDA_MODULE"
    eval "$(conda shell.bash hook)"
fi
echo "host: $(hostname)  job: ${SLURM_JOB_ID:-local}  start: $(date)"
echo "code: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"

echo "=== aac-metrics scores  $(date +%T)"
use_env "$AAC_ENV"
java -version 2>&1 | head -1
python -m style_prior.aac_scores "$RESULTS" ${AAC_ARGS:-}

echo "=== against the project's own, and the tables  $(date +%T)"
use_env "$CONDA_ENV"
python -m style_prior.aac_check "$RESULTS"

if [ -n "${TUNED:-}" ]; then
    if [ -f "$TUNED" ]; then
        echo "=== the picks against what they have to beat  $(date +%T)"
        # shellcheck disable=SC2086
        python -m style_prior.confirm "$RESULTS" --tuned "$TUNED" ${CONFIRM_ARGS:-}
    else
        echo "note: no $TUNED, so confirm.txt is not made again"
    fi
fi
echo "=== all done  $(date)"
