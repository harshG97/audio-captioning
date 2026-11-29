#!/bin/bash
# Re-decode a finished run with other beam-search length penalties and score
# each one, to see how much the decoding rule (not the model) decides.
#
# Submit through scripts/submit.sh:
#   RUN=c_paper_k0_lab5_beats-medium_s42 scripts/submit.sh decode
#
# The run's own settings.txt says which features, caches and sound labels it
# was trained and evaluated with, and those are used here. FEAT_DIR,
# CACHE_DIR and LABELS_DIR in the environment are deliberately NOT read: they
# are set for training jobs all the time, and one left over in the shell
# would silently feed this model another run's inputs. To point at other
# folders on purpose (a run copied from another machine), set
# DECODE_FEAT_DIR, DECODE_CACHE_DIR or DECODE_LABELS_DIR.
#
# LENGTH_PENALTIES (default "0 0.5 1") are the values tried: 0 scores a
# caption by its total log-probability and is what the training job and the
# RECAP reference code use; 1 scores it per token, the usual beam-search
# default, which lets longer captions win. Everything else about decoding
# stays as in the training job (3 beams, up to 60 new tokens).
#
# Penalty 0 is always decoded first, and its captions are compared with the
# ones the run's own evaluation wrote (preds_<set>.json). They must be the
# same: if they are not, the model is not seeing the run's inputs, and the
# job stops there instead of scoring anything.
#
# Writes only into <run>/decode/: preds_<set>_lp<value>.json,
# metrics_<set>_lp<value>.json, inputs.txt and summary.txt. A value that is
# already scored is skipped, so a resubmitted job continues where it stopped;
# results made with other inputs are never mixed in (inputs.txt).

#SBATCH --job-name=recap-decode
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
RUN_DIR=${RUN_DIR:?set RUN_DIR to a finished run folder (scripts/submit.sh decode sets it from RUN)}
RUN_DIR=${RUN_DIR%/}
LENGTH_PENALTIES=${LENGTH_PENALTIES:-0 0.5 1}
# Space-separated name:csv:split triples, as in the training job.
EVAL_SETS=${EVAL_SETS:-val:data/paper_split/val.csv:val test:data/paper_split/test.csv:test}
SKIP_SPICE=${SKIP_SPICE:-1}     # SPICE is slow and CIDEr is what is compared here
export HF_HOME=${HF_HOME:-$PROJ/.cache/huggingface}
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"      # the repo: the CSV paths below are relative to it

for f in model.safetensors config.json settings.txt; do
    [ -f "$RUN_DIR/$f" ] || { echo "$RUN_DIR has no $f: not a finished run" >&2; exit 1; }
done
# Penalty 0 first, always: it is the check that the inputs are the run's own.
penalties="0"
for lp in $LENGTH_PENALTIES; do
    [[ $lp =~ ^([0-9]+\.?[0-9]*|\.[0-9]+)$ ]] || { echo "LENGTH_PENALTIES must be numbers of 0 or more (got $lp)" >&2; exit 1; }
    [[ $lp =~ ^[0.]+$ ]] || penalties+=" $lp"
done
LENGTH_PENALTIES=$penalties

# ---------- the run's own settings ----------
# settings.txt holds KEY=VALUE pairs, one or several to a line.
setting() { tr ' ' '\n' < "$RUN_DIR/settings.txt" | sed -n "s/^$1=//p" | tail -1; }
K=$(setting K); CACHE_K=$(setting CACHE_K); CACHE_VARIANT=$(setting CACHE_VARIANT)
LABELS=$(setting LABELS); LABELS=${LABELS:-0}
[[ $K =~ ^[0-9]+$ ]] && [[ $CACHE_K =~ ^[0-9]+$ ]] || { echo "cannot read K and CACHE_K from $RUN_DIR/settings.txt" >&2; exit 1; }

# A folder the run recorded, or the one given now. A run made on another
# machine recorded that machine's paths: then the folder of the same name
# under SCRATCH_RECAP is used, and said so.
folder() {  # folder <what> <given now> <recorded>
    local what=$1 given=$2 recorded=$3
    if [ -n "$given" ]; then echo "${given%/}"; return; fi
    [ -n "$recorded" ] || { echo "$RUN_DIR/settings.txt does not record $what; set DECODE_$what" >&2; return 1; }
    if [ -d "$recorded" ]; then echo "${recorded%/}"; return; fi
    local here=$SCRATCH_RECAP/$(basename "$recorded")
    [ -d "$here" ] || { echo "$what: neither $recorded (recorded by the run) nor $here exists; set DECODE_$what" >&2; return 1; }
    echo "note: $what $recorded (recorded by the run) is not on this machine; using $here" >&2
    echo "$here"
}
# Only the DECODE_* names override the run's record (see the top of the file).
FEAT_DIR=$(folder FEAT_DIR "${DECODE_FEAT_DIR:-}" "$(setting FEAT_DIR)")
CACHE_DIR=$(folder CACHE_DIR "${DECODE_CACHE_DIR:-}" "$(setting CACHE_DIR)")
LABELS_DIR=""
if [ "$LABELS" != 0 ]; then
    recorded_labels=$(setting LABELS_DIR)
    LABELS_DIR=$(folder LABELS_DIR "${DECODE_LABELS_DIR:-}" "${recorded_labels:-$(setting FEAT_DIR)}")
fi
TRAIN_CSV=${DECODE_TRAIN_CSV:-$(setting DATA_DIR)/train.csv}
[ -f "$TRAIN_CSV" ] || { echo "no $TRAIN_CSV (the run's training captions, for the train-copy rate); set DECODE_TRAIN_CSV" >&2; exit 1; }

cache() {  # cache <split>: as in the training job
    if [ "$K" -gt 0 ]; then
        echo "$CACHE_DIR/retrieved_top${CACHE_K}${CACHE_VARIANT}_$1.json"
    else
        echo "$FEAT_DIR/empty_$1.json"
    fi
}
for spec in $EVAL_SETS; do
    IFS=: read -r name csv split <<< "$spec"
    needed=("$csv" "$FEAT_DIR/audiocaps_$split.hdf5" "$(cache "$split")")
    [ "$LABELS" = 0 ] || needed+=("$LABELS_DIR/labels_$split.json")
    for f in "${needed[@]}"; do
        [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }
    done
done

echo "run: $RUN_DIR"
echo "K=$K features: $FEAT_DIR  caches: $CACHE_DIR  labels: $([ "$LABELS" = 0 ] && echo none || echo "$LABELS from $LABELS_DIR")"
echo "length penalties: $LENGTH_PENALTIES"
if [ "${DRY_RUN:-0}" = 1 ]; then exit 0; fi

# Results in decode/ belong to one set of inputs. Stop rather than add to
# results made with other folders, or by a version that did not record them.
OUT=$RUN_DIR/decode
inputs=$(printf '%s\n' "FEAT_DIR=$FEAT_DIR" "CACHE_DIR=$CACHE_DIR" "LABELS_DIR=$LABELS_DIR" "TRAIN_CSV=$TRAIN_CSV")
if [ -f "$OUT/inputs.txt" ]; then
    if [ "$(cat "$OUT/inputs.txt")" != "$inputs" ]; then
        echo "$OUT holds results made with other inputs (< before, > now):" >&2
        diff <(cat "$OUT/inputs.txt") <(echo "$inputs") >&2 || true
        echo "Remove $OUT to decode with the inputs given now." >&2
        exit 1
    fi
elif compgen -G "$OUT/*.json" > /dev/null; then
    echo "$OUT holds results but no inputs.txt (made by an earlier version, with unknown inputs)." >&2
    echo "Remove $OUT and submit again." >&2
    exit 1
fi
mkdir -p "$OUT"
echo "$inputs" > "$OUT/inputs.txt"

# ---------- environment ----------
if [ "${SKIP_CONDA:-0}" != 1 ]; then
    module load "$ANACONDA_MODULE"
    eval "$(conda shell.bash hook)"
    conda activate "$CONDA_ENV"
fi
# Each Slurm job gets its own Triton kernel cache (see phoenix_train.sbatch).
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

# The captions decoded with penalty 0 must be the run's own. A few clips may
# differ between GPU types (a near-tie between beams); more than 5% means the
# model was given other inputs than the run's.
same_as_own() {  # same_as_own <set name> <penalty-0 predictions>
    local own=$RUN_DIR/preds_$1.json
    if [ ! -f "$own" ]; then echo "note: $own not found, so the inputs cannot be verified for $1"; return 0; fi
    python - "$own" "$2" "$1" <<'PY'
import json, sys
own, new, name = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3]
differ = sum(own[k]["prediction"] != new.get(k, {}).get("prediction") for k in own) + len(set(new) - set(own))
print(f"{name}: penalty 0 reproduces the run's own captions for {len(own) - differ} of {len(own)} clips")
sys.exit(0 if differ <= 0.05 * len(own) else 3)
PY
}

SPICE_ARGS=()
[ "$SKIP_SPICE" = 1 ] && SPICE_ARGS=(--skip_spice)
for lp in $LENGTH_PENALTIES; do
    for spec in $EVAL_SETS; do
        IFS=: read -r name csv split <<< "$spec"
        preds=$OUT/preds_${name}_lp$lp.json; metrics=$OUT/metrics_${name}_lp$lp.json
        if [ -f "$metrics" ]; then
            echo "=== skip lp$lp / $name (done)"
        else
            echo "=== lp$lp / $name  $(date +%T)"
            LABEL_ARGS=()
            [ "$LABELS" != 0 ] && LABEL_ARGS=(--labels_path "$LABELS_DIR/labels_$split.json")
            python evaluate.py --checkpoint "$RUN_DIR" --csv_path "$csv" \
                --hdf5_path "$FEAT_DIR/audiocaps_$split.hdf5" --retrieval_cache "$(cache "$split")" \
                --output_path "$preds" --length_penalty "$lp" "${LABEL_ARGS[@]}"
        fi
        if [ "$lp" = 0 ] && ! same_as_own "$name" "$preds"; then
            echo "STOPPED: with penalty 0 the captions for $name are not the run's own, so the model is not" >&2
            echo "seeing the inputs it was trained and evaluated with. Used: features $FEAT_DIR," >&2
            echo "caches $CACHE_DIR, labels ${LABELS_DIR:-none}. Nothing was scored for these captions." >&2
            # Leave nothing a later job could take for valid results.
            rm -f "$preds" "$metrics"
            compgen -G "$OUT/metrics_*.json" > /dev/null || rm -f "$OUT/inputs.txt"
            exit 1
        fi
        if [ ! -f "$metrics" ]; then
            python score_predictions.py --predictions "$preds" --output "$metrics.tmp" \
                --train_csv "$TRAIN_CSV" "${SPICE_ARGS[@]}"
            mv "$metrics.tmp" "$metrics"
        fi
    done
done

echo "=== summary  $(date +%T)"
python - "$RUN_DIR" "$EVAL_SETS" "$LENGTH_PENALTIES" <<'PY' | tee "$OUT/summary.txt"
import json, os, sys
run, sets, penalties = sys.argv[1], [s.split(":")[0] for s in sys.argv[2].split()], sys.argv[3].split()
out = os.path.join(run, "decode")
load = lambda p: json.load(open(p))
print(os.path.basename(run))
print(f"{'length penalty':15s}" + "".join(f"{s + ' CIDEr':>13s}{s + ' words':>13s}{s + ' distinct':>15s}" for s in sets))
for lp in penalties:
    row = f"{lp:15s}"
    for s in sets:
        m = load(f"{out}/metrics_{s}_lp{lp}.json")
        row += f"{m['CIDEr']:13.3f}{m['mean_words']:13.2f}{m['unique_rate']:15.3f}"
    print(row)
# Penalty 0 is the training job's own decoding (the job stopped above if its
# captions were not the run's own).
for s in sets:
    own = os.path.join(run, f"preds_{s}.json")
    if not os.path.isfile(own):
        print(f"{s}: not verified (the run has no preds_{s}.json)")
        continue
    a, b = load(own), load(f"{out}/preds_{s}_lp0.json")
    same = sum(a[k]["prediction"] == b.get(k, {}).get("prediction") for k in a)
    print(f"{s}: penalty 0 reproduces the run's own captions for {same} of {len(a)} clips")
PY
echo "=== all done  $(date)"
