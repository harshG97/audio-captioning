#!/bin/bash
# Submit a style-prior job to Slurm. Run it from anywhere in the repo:
#
#   RUN=<run> style_prior/submit.sh lms       build the caption sets, train the language models (once)
#   RUN=<run> style_prior/submit.sh decode    decode a finished run over the grid (once per run)
#   style_prior/submit.sh list
#
# RUN is a finished run: its folder name under RUNS_DIR ($SCRATCH_RECAP/runs),
# or a path. Cluster settings are the ones scripts/submit.sh uses
# (RECAP_ACCOUNT, RECAP_QOS, RECAP_GPU, RECAP_CPUS, RECAP_MEM, NOTIFY_EMAIL).
#
# Settings (defaults in brackets):
#   STYLE_DIR   where caption sets and language models live [$SCRATCH_RECAP/style_prior]
#   lms:     LMS ["short long all"]  BASE_LM [gpt2]  LM_EPOCHS [3]
#   decode:  TARGETS ["short long"]  PRIORS ["none zero lm"]  PRIOR_LM [all]
#            A ["0.3"]  B ["0.3 0.6"]  ALPHA [0.1]  EOS_BIAS ["-2 -1 1 2"; EOS_BIAS= for none]
#   AFTER=<job id>   start only after that job ended well (decode after lms)
#   DRY_RUN=1        print the sbatch command and the settings instead of submitting
#   LOCAL=1          run right here instead of submitting (active Python environment)
#
# FEAT_DIR, CACHE_DIR and LABELS_DIR are not passed on: the run's own
# settings.txt says which inputs it was trained with. DECODE_FEAT_DIR,
# DECODE_CACHE_DIR, DECODE_LABELS_DIR and DECODE_TRAIN_CSV override it.

set -euo pipefail
cd "$(dirname "$0")/.."

usage() {
    cat <<'USAGE'
jobs:
  lms       caption sets from the run's training captions, one language model per set
            (LMS, default "short long all"), and how well each fits the val and test
            references. RUN gives the tokenizer and the train CSV. Run once.
  decode    decode a finished run (RUN) with the style-prior swap over the grid and
            print the table; results go to <run>/style_prior/. Run after lms.
USAGE
}

job=${1:-}
[ -n "$job" ] || { usage; exit 1; }
shift
[ "$job" = list ] && { usage; exit 0; }
case $job in
    lms) time=01:00:00 ;;
    decode) time=06:00:00 ;;
    *) echo "unknown job: $job" >&2; usage >&2; exit 1 ;;
esac

LOCAL=${LOCAL:-0}
if [ "$LOCAL" != 1 ]; then
    : "${RECAP_ACCOUNT:?set RECAP_ACCOUNT (your charge account) in ~/.bashrc}"
fi
QOS=${RECAP_QOS:-inferno}
GPU=${RECAP_GPU:-a100}
CPUS=${RECAP_CPUS:-8}
MEM=${RECAP_MEM:-64G}
if [[ $GPU == l40s* ]] && [ "$CPUS" -gt 4 ]; then
    echo "note: l40s nodes allow at most 4 CPUs per GPU; using 4"
    CPUS=4
fi

SCRATCH_RECAP=${SCRATCH_RECAP:-$HOME/scratch/recap}
RUNS_DIR=${RUNS_DIR:-$SCRATCH_RECAP/runs}
: "${RUN:?set RUN to a finished run: its folder name under $RUNS_DIR, or a path}"
case $RUN in */*) RUN_DIR=${RUN%/} ;; *) RUN_DIR=$RUNS_DIR/$RUN ;; esac
for f in model.safetensors config.json settings.txt; do
    [ -f "$RUN_DIR/$f" ] || { echo "$RUN_DIR has no $f: not a finished run" >&2; exit 1; }
done

NUMBER='^([0-9]+\.?[0-9]*|\.[0-9]+)$'
check_numbers() {  # check_numbers <name> <pattern> <values...>
    local name=$1 pattern=$2 v; shift 2
    for v in "$@"; do
        [[ $v =~ $pattern ]] || { echo "$name must be numbers (got $v)" >&2; exit 1; }
    done
}
export STAGE=$job RUN_DIR SCRATCH_RECAP
export EVAL_SETS="${EVAL_SETS:-val:data/paper_split/val.csv:val test:data/paper_split/test.csv:test}"
SHOWN="STAGE|RUN_DIR|STYLE_DIR|EVAL_SETS|DECODE_FEAT_DIR|DECODE_CACHE_DIR|DECODE_LABELS_DIR|DECODE_TRAIN_CSV"
if [ "$job" = lms ]; then
    export LMS="${LMS:-short long all}" BASE_LM=${BASE_LM:-gpt2} LM_EPOCHS=${LM_EPOCHS:-3}
    [[ $LM_EPOCHS =~ ^[1-9][0-9]*$ ]] || { echo "LM_EPOCHS must be a whole number of 1 or more (got $LM_EPOCHS)" >&2; exit 1; }
    SHOWN+="|LMS|BASE_LM|LM_EPOCHS"
else
    export TARGETS="${TARGETS:-short long}" PRIORS="${PRIORS:-none zero lm}" PRIOR_LM=${PRIOR_LM:-all} \
           A="${A:-0.3}" B="${B:-0.3 0.6}" ALPHA=${ALPHA:-0.1} EOS_BIAS="${EOS_BIAS--2 -1 1 2}" \
           SKIP_SPICE=${SKIP_SPICE:-1}
    for prior in $PRIORS; do
        case $prior in none|zero|lm) ;; *) echo "PRIORS are none, zero and lm (got $prior)" >&2; exit 1 ;; esac
    done
    # shellcheck disable=SC2086
    { check_numbers A "$NUMBER" $A; check_numbers B "$NUMBER" $B; check_numbers ALPHA "$NUMBER" $ALPHA
      check_numbers EOS_BIAS "^-?${NUMBER:1}" $EOS_BIAS; }
    [ -n "$TARGETS" ] || { echo "TARGETS is empty: name at least one language model" >&2; exit 1; }
    SHOWN+="|TARGETS|PRIORS|PRIOR_LM|A|B|ALPHA|EOS_BIAS|SKIP_SPICE"
fi

script=style_prior/phoenix_style_prior.sbatch
mkdir -p logs
if [ "$LOCAL" = 1 ]; then
    # No module system or cluster paths here: use the active environment and
    # keep the Hugging Face cache in $HOME.
    export SKIP_CONDA=1 PROJ=${PROJ:-$SCRATCH_RECAP}
    export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
    [ $# -eq 0 ] || echo "note: LOCAL=1 ignores the sbatch options: $*"
    log=logs/recap-style-prior-$job-$(date +%Y%m%d-%H%M%S).log
    if [ "${DRY_RUN:-0}" = 1 ]; then
        echo "bash $script 2>&1 | tee $log"
        env | grep -E "^($SHOWN|HF_HOME)=" | sort
        exit 0
    fi
    echo "log: $log"
    bash "$script" 2>&1 | tee "$log"   # pipefail: exits with the job's status
    exit
fi

args=(--account="$RECAP_ACCOUNT" --qos="$QOS" --gres="gpu:$GPU:1"
      --cpus-per-task="$CPUS" --mem="$MEM" --time="$time" --job-name="recap-style-$job")
if [ -n "${AFTER:-}" ]; then
    [[ $AFTER =~ ^[0-9]+$ ]] || { echo "AFTER must be a job id (got $AFTER)" >&2; exit 1; }
    args+=(--dependency="afterok:$AFTER")
fi
if [ -n "${NOTIFY_EMAIL:-}" ]; then
    args+=("--mail-type=BEGIN,END,FAIL" --mail-user="$NOTIFY_EMAIL")
fi
if [ "${DRY_RUN:-0}" = 1 ]; then
    printf 'sbatch'; printf ' %q' "${args[@]}" "$@" "$script"; echo
    env | grep -E "^($SHOWN)=" | sort
    exit 0
fi
sbatch "${args[@]}" "$@" "$script"
