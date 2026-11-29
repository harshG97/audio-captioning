#!/bin/bash
# Train one RECAP configuration, then evaluate, score and run the health checks.
# Submit through scripts/submit.sh, which sets the account, GPU, time limit,
# email and the run settings below. Run `scripts/submit.sh list` for presets.
#
# Steps (each leaves a marker in $RUN_DIR/.done/, so a resubmitted job skips
# finished steps; training itself resumes from its last checkpoint):
#   1. train            train.py, evaluating and saving once per epoch
#   2. per eval set     evaluate.py -> score_predictions.py (health metrics,
#                       train-copy rate)
#   3. ablate           ablate_audio.py on the first eval set: loss with the
#                       audio intact, zeroed and shuffled
#   4. copy baseline    (K > 0) output the top retrieved caption, scored the
#                       same way, so the model can be compared against copying
#   5. summary          one table with the numbers that decide pass or fail

#SBATCH --job-name=recap-train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

# ---------- settings (submit.sh exports these; defaults shown) ----------
ANACONDA_MODULE=${ANACONDA_MODULE:-anaconda3}
CONDA_ENV=${CONDA_ENV:-audio}
PROJ=${PROJ:-/storage/project/r-amadabhushi9-ext_em/hgupta312}
FEAT_DIR=${FEAT_DIR:-$HOME/scratch/recap/features}        # HDF5 features
CACHE_DIR=${CACHE_DIR:-$FEAT_DIR}                          # retrieval caches
RUNS_DIR=${RUNS_DIR:-$HOME/scratch/recap/runs}
DATA_DIR=${DATA_DIR:-data}                                 # train/val CSVs
RUN_NAME=${RUN_NAME:?set RUN_NAME}
K=${K:-4}                     # captions in the prompt; 0 = no retrieval
CACHE_K=${CACHE_K:-4}         # k the top-k caches were built with (>= K)
CACHE_VARIANT=${CACHE_VARIANT:-}   # "" or "_dedup" (distinct captions only)
EPOCHS=${EPOCHS:-1}
BATCH=${BATCH:-32}
LR=${LR:-5e-5}
PROMPT_DROPOUT=${PROMPT_DROPOUT:-0.0}
PATIENCE=${PATIENCE:-0}       # early stopping patience in epochs; 0 = off
SEED=${SEED:-42}
SKIP_SPICE=${SKIP_SPICE:-1}
# The CLAP checkpoint the features were made with (recorded by preprocessing);
# the encoder weights are not used in training, which reads FEAT_DIR. BEATs
# features (FEAT_DIR/encoder.txt, scripts/phoenix_beats.sbatch) are also
# 768 wide, so the default CLAP config serves for their width.
ENCODER_NAME=${ENCODER_NAME:-$(cat "$FEAT_DIR/clap.txt" 2>/dev/null || echo laion/clap-htsat-fused)}
FEATURES=$ENCODER_NAME
[ -f "$FEAT_DIR/encoder.txt" ] && FEATURES=$(cat "$FEAT_DIR/encoder.txt")
DECODER_NAME=${DECODER_NAME:-gpt2}
XATTN=${XATTN:-7}             # cross-attention size in millions: 28 14 7 3.5 1.75
TRAIN_DECODER=${TRAIN_DECODER:-0}   # 1 = fine-tune all of GPT-2 too
# xattn: RECAP (GPT-2 + cross-attention). prefix: a decoder-only LLM
# (DECODER_NAME, e.g. Qwen/Qwen2.5-1.5B) reading the audio as prefix tokens,
# trained with LoRA (model/prefix_lm.py); XATTN and TRAIN_DECODER do not apply.
ARCH=${ARCH:-xattn}
# ARCH=prefix only. Audio tokens: each group of AUDIO_POOL feature vectors is
# averaged (mean) or stacked side by side (concat). PROJ_LR gives the
# projector its own learning rate (LR is then LoRA's); for the first
# LORA_WARMUP epochs only the projector trains. LORA_TARGETS: all (attention
# and MLP layers) or attn.
AUDIO_POOL=${AUDIO_POOL:-4}
AUDIO_MERGE=${AUDIO_MERGE:-mean}
LORA_R=${LORA_R:-16}
LORA_TARGETS=${LORA_TARGETS:-all}
LORA_DROPOUT=${LORA_DROPOUT:-0.05}
PROJ_LR=${PROJ_LR:-}
LORA_WARMUP=${LORA_WARMUP:-0}
# Sound labels in the prompt ("Sounds: speech; typing"): LABELS=N shows up to
# N per clip, read from LABELS_DIR/labels_<split>.json
# (data/build_sound_labels.py; default LABELS_DIR is FEAT_DIR). Either model.
# ZERO_AUDIO=1 is a control: the audio features are replaced by zeros.
LABELS=${LABELS:-0}
LABELS_DIR=${LABELS_DIR:-$FEAT_DIR}
ZERO_AUDIO=${ZERO_AUDIO:-0}
# Encoder layers stored side by side in the features (beats-features with
# LAYERS=4,8,12 records them). The prefix model blends them into one vector
# with learned weights (LAYER_MERGE=mix, the default) or keeps them side by
# side so its projector reads each layer separately (LAYER_MERGE=concat).
# GPT-2's cross-attention reads them as one longer sequence, each vector
# tagged with its layer.
FEATURE_LAYERS=$(sed -n 's/.*layers=\([0-9,]*\).*/\1/p' "$FEAT_DIR/encoder.txt" 2>/dev/null || true)
LAYER_MERGE=${LAYER_MERGE:-mix}
case $LAYER_MERGE in
    mix) ;;
    concat) [ "$ARCH" = prefix ] && [[ $FEATURE_LAYERS == *,* ]] \
                || { echo "LAYER_MERGE=concat needs ARCH=prefix and a FEAT_DIR with several encoder layers (got '${FEATURE_LAYERS:-one layer}')" >&2; exit 1; } ;;
    *) echo "LAYER_MERGE must be mix or concat (got $LAYER_MERGE)" >&2; exit 1 ;;
esac
PREFIX_SETTINGS="AUDIO_POOL=$AUDIO_POOL AUDIO_MERGE=$AUDIO_MERGE LORA_R=$LORA_R LORA_TARGETS=$LORA_TARGETS LORA_DROPOUT=$LORA_DROPOUT PROJ_LR=$PROJ_LR LORA_WARMUP=$LORA_WARMUP"
PREFIX_DEFAULTS="AUDIO_POOL=4 AUDIO_MERGE=mean LORA_R=16 LORA_TARGETS=all LORA_DROPOUT=0.05 PROJ_LR= LORA_WARMUP=0"
case $ARCH in
    xattn) [ "$PREFIX_SETTINGS" = "$PREFIX_DEFAULTS" ] \
                || { echo "AUDIO_*, LORA_* and PROJ_LR only apply with ARCH=prefix" >&2; exit 1; } ;;
    prefix) [ "$XATTN" = 7 ] && [ "$TRAIN_DECODER" = 0 ] \
                || { echo "ARCH=prefix: XATTN and TRAIN_DECODER do not apply" >&2; exit 1; } ;;
    *) echo "ARCH must be xattn or prefix (got $ARCH)" >&2; exit 1 ;;
esac
# best: keep the epoch with the lowest val loss (early stopping if PATIENCE>0).
# last: train all EPOCHS and keep the last, as RECAP's own code does. Every
# CHECKPOINT_EVERY-th epoch (20) and the lowest-val-loss epoch (snapshots/best)
# are kept as full, resumable checkpoints in snapshots/, and scored on the
# first eval set. SNAPSHOT_EVERY=N adds model-only snapshots (off by default).
# RESUME_FROM=<checkpoint folder> starts this run from another run's checkpoint.
RESUME_FROM=${RESUME_FROM:-}
KEEP=${KEEP:-best}
if [ "$KEEP" = last ]; then
    SNAPSHOT_EVERY=${SNAPSHOT_EVERY:-0}; CHECKPOINT_EVERY=${CHECKPOINT_EVERY:-20}
else
    SNAPSHOT_EVERY=${SNAPSHOT_EVERY:-0}; CHECKPOINT_EVERY=${CHECKPOINT_EVERY:-0}
fi
# Space-separated name:csv:split triples; split picks the HDF5 and cache files.
EVAL_SETS=${EVAL_SETS:-val:$DATA_DIR/val.csv:val}
WORKERS=${SLURM_CPUS_PER_TASK:-8}
export HF_HOME=${HF_HOME:-$PROJ/.cache/huggingface}

RUN_DIR=$RUNS_DIR/$RUN_NAME
case $KEEP in
    best) ;;
    last) [ "$PATIENCE" = 0 ] || { echo "KEEP=last trains every epoch: set PATIENCE=0 (got $PATIENCE)" >&2; exit 1; } ;;
    *) echo "KEEP must be best or last (got $KEEP)" >&2; exit 1 ;;
esac
if [ "$K" -gt "$CACHE_K" ]; then
    echo "K=$K but the caches hold only $CACHE_K captions per clip (CACHE_K)" >&2
    exit 1
fi

# ---------- environment ----------
if [ "${SKIP_CONDA:-0}" != 1 ]; then
    module load "$ANACONDA_MODULE"
    eval "$(conda shell.bash hook)"
    conda activate "$CONDA_ENV"
fi
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# torch compiles some GPU kernels on first use (Triton) and caches them, by
# default under ~/.triton, which every node shares. Two jobs compiling the
# same kernel at once then overwrite each other's files ("Stale file
# handle"). Under Slurm each job gets its own cache on the node's local disk.
if [ -n "${SLURM_JOB_ID:-}" ] && [ -z "${TRITON_CACHE_DIR:-}" ]; then
    export TRITON_CACHE_DIR=${TMPDIR:-/tmp}/triton-cache-$SLURM_JOB_ID
    mkdir -p "$TRITON_CACHE_DIR"
fi
mkdir -p "$RUN_DIR/.done"

# Everything that shapes training. A resubmission must match the settings the
# run folder was started with; otherwise its finished steps would be reused
# for a different experiment. (EVAL_SETS and SKIP_SPICE may change: they only
# add or rescore evaluations.)
settings=$(printf '%s\n' "K=$K" "CACHE_K=$CACHE_K" "CACHE_VARIANT=$CACHE_VARIANT" \
    "DATA_DIR=$DATA_DIR" "FEAT_DIR=$FEAT_DIR" "CACHE_DIR=$CACHE_DIR" "EPOCHS=$EPOCHS" \
    "BATCH=$BATCH" "LR=$LR" "PROMPT_DROPOUT=$PROMPT_DROPOUT" "PATIENCE=$PATIENCE" \
    "SEED=$SEED" "ENCODER_NAME=$ENCODER_NAME" "DECODER_NAME=$DECODER_NAME" \
    "XATTN=$XATTN" "TRAIN_DECODER=$TRAIN_DECODER")
# Recorded only when not the default, so folders started before these
# settings existed still match.
if [ "$KEEP" != best ] || [ "$SNAPSHOT_EVERY" != 0 ] || [ "$CHECKPOINT_EVERY" != 0 ]; then
    settings+=$'\n'"KEEP=$KEEP"$'\n'"SNAPSHOT_EVERY=$SNAPSHOT_EVERY"$'\n'"CHECKPOINT_EVERY=$CHECKPOINT_EVERY"
fi
[ -z "$RESUME_FROM" ] || settings+=$'\n'"RESUME_FROM=$RESUME_FROM"
[ "$ARCH" = xattn ] || settings+=$'\n'"ARCH=$ARCH"
[ "$PREFIX_SETTINGS" = "$PREFIX_DEFAULTS" ] || settings+=$'\n'"$PREFIX_SETTINGS"
[ "$LABELS" = 0 ] || settings+=$'\n'"LABELS=$LABELS LABELS_DIR=$LABELS_DIR"
[ "$ZERO_AUDIO" = 0 ] || settings+=$'\n'"ZERO_AUDIO=$ZERO_AUDIO"
[ "$LAYER_MERGE" = mix ] || settings+=$'\n'"LAYER_MERGE=$LAYER_MERGE"
if [ -f "$RUN_DIR/settings.txt" ]; then
    if ! diff <(cat "$RUN_DIR/settings.txt") <(echo "$settings") > /dev/null; then
        echo "$RUN_DIR was started with different settings (< before, > now):" >&2
        diff <(cat "$RUN_DIR/settings.txt") <(echo "$settings") >&2 || true
        echo "Use a new RUN_NAME or TAG, or delete $RUN_DIR/settings.txt if the change is intended." >&2
        exit 1
    fi
else
    echo "$settings" > "$RUN_DIR/settings.txt"
fi

echo "host: $(hostname)  job: ${SLURM_JOB_ID:-local}  start: $(date)"
echo "run: $RUN_DIR"
# Which code this job runs. A job reads train.py and the other scripts when
# it starts, not when it was submitted, so a `git pull` while it waited in
# the queue changes what it runs.
code=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
echo "code: $code"
echo "kernel cache: ${TRITON_CACHE_DIR:-default (~/.triton)}"
if [ -n "${RECAP_COMMIT:-}" ] && [ "$code" != "$RECAP_COMMIT" ]; then
    echo "WARNING: the code changed since this job was submitted ($RECAP_COMMIT then, $code now)"
fi
cache_label=top${CACHE_K}${CACHE_VARIANT}
[ "$K" -eq 0 ] && cache_label=empty
if [ "$ARCH" = prefix ]; then
    echo "arch=prefix decoder=$DECODER_NAME keep=$KEEP snapshot_every=$SNAPSHOT_EVERY checkpoint_every=$CHECKPOINT_EVERY"
    echo "audio tokens: $AUDIO_MERGE of $AUDIO_POOL | LoRA r=$LORA_R on $LORA_TARGETS, dropout $LORA_DROPOUT, warm-up $LORA_WARMUP epochs | projector lr=${PROJ_LR:-$LR}"
else
    echo "encoder=$ENCODER_NAME decoder=$DECODER_NAME xattn=${XATTN}M train_decoder=$TRAIN_DECODER keep=$KEEP snapshot_every=$SNAPSHOT_EVERY checkpoint_every=$CHECKPOINT_EVERY"
fi
echo "K=$K cache=$cache_label epochs=$EPOCHS batch=$BATCH lr=$LR prompt_dropout=$PROMPT_DROPOUT patience=$PATIENCE seed=$SEED"
echo "train csv: $DATA_DIR/train.csv  features: $FEAT_DIR ($FEATURES)  caches: $CACHE_DIR"
if [ "$LABELS" != 0 ]; then echo "sound labels in the prompt: up to $LABELS, from $LABELS_DIR"; fi
if [[ $FEATURE_LAYERS == *,* ]]; then
    if [ "$ARCH" = prefix ]; then echo "encoder layers $FEATURE_LAYERS: $LAYER_MERGE"
    else echo "encoder layers $FEATURE_LAYERS: one sequence for cross-attention"; fi
fi
if [ "$ZERO_AUDIO" != 0 ]; then echo "CONTROL RUN: audio features replaced by zeros"; fi
python -c "import torch, transformers; print('torch', torch.__version__, '| transformers', transformers.__version__, '| cuda', torch.cuda.is_available())"
if [ "${ALLOW_CPU:-0}" != 1 ]; then
    python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 'CUDA not available: compare the nvidia-smi CUDA version with the torch build')"
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true

step() {  # step <name> <command...>
    local name=$1; shift
    if [ -f "$RUN_DIR/.done/$name" ]; then
        echo "=== skip $name (done)"
        return
    fi
    echo "=== $name  $(date +%T)"
    "$@"
    touch "$RUN_DIR/.done/$name"
}

cache() {  # cache <split>
    if [ "$K" -gt 0 ]; then
        echo "$CACHE_DIR/retrieved_top${CACHE_K}${CACHE_VARIANT}_$1.json"
    else
        echo "$FEAT_DIR/empty_$1.json"
    fi
}

if [ "$K" -gt 0 ]; then
    RAG_ARGS=(--rag --retrieval_k "$K" --retrieval_strategy topk)
else
    RAG_ARGS=(--no-rag)
fi
EARLY_ARGS=()
[ "$PATIENCE" -gt 0 ] && EARLY_ARGS=(--early_stopping_patience "$PATIENCE")

# Training on more than the paper split (TRAIN_DIR): every clip beyond the
# paper train clips must have features and a retrieval entry. The dataset
# skips clips without them, so a features or cache folder left at its paper
# default would otherwise train on the paper clips alone, without a word.
if cmp -s "$DATA_DIR/val.csv" data/paper_split/val.csv && ! cmp -s "$DATA_DIR/train.csv" data/paper_split/train.csv; then
    python - "$DATA_DIR/train.csv" data/paper_split/train.csv "$FEAT_DIR/audiocaps_train.hdf5" "$(cache train)" <<'EOF'
import json, sys, h5py, pandas as pd
sys.path.insert(0, ".")
from data.access_id import build_access_id_column
from data.caption_filter import drop_placeholder_captions
train_csv, paper_csv, hdf5, cache = sys.argv[1:]
ids = lambda p: set(drop_placeholder_captions(build_access_id_column(pd.read_csv(p, dtype={"youtube_id": str}), "audiocaps"))["access_id"].astype(str))
extra = ids(train_csv) - ids(paper_csv)
with h5py.File(hdf5, "r") as f:
    no_feat = extra - set(f.keys())
no_cache = extra - set(json.load(open(cache)))
print(f"training clips beyond the paper split: {len(extra)}")
if no_feat or no_cache:
    sys.exit(f"{len(no_feat)} of them have no features in {hdf5} and {len(no_cache)} no entry "
             f"in {cache}: point FEAT_DIR / CACHE_DIR at folders built for {train_csv}")
EOF
fi

# 1. Train (resumes from the last checkpoint if the job was cut short)
DECODER_ARGS=()
[ "$TRAIN_DECODER" = 1 ] && DECODER_ARGS=(--train_decoder)
if [ "$ARCH" = prefix ]; then
    ARCH_ARGS=(--arch prefix --audio_pool "$AUDIO_POOL" --audio_merge "$AUDIO_MERGE" --lora_r "$LORA_R"
               --lora_targets "$LORA_TARGETS" --lora_dropout "$LORA_DROPOUT" --lora_warmup_epochs "$LORA_WARMUP")
    [ -n "$PROJ_LR" ] && ARCH_ARGS+=(--projector_lr "$PROJ_LR")
    [ -n "$FEATURE_LAYERS" ] && ARCH_ARGS+=(--feature_layers "$FEATURE_LAYERS")
    [ "$LAYER_MERGE" != mix ] && ARCH_ARGS+=(--layer_merge "$LAYER_MERGE")
else
    ARCH_ARGS=(--arch xattn --attention_size "$XATTN")
    [ -n "$FEATURE_LAYERS" ] && ARCH_ARGS+=(--feature_layers "$FEATURE_LAYERS")
fi
# Sound labels: every split that is trained or evaluated on needs its file.
labels_file() { echo "$LABELS_DIR/labels_$1.json"; }
LABEL_TRAIN_ARGS=()
if [ "$LABELS" != 0 ]; then
    needed="train val"
    for spec in $EVAL_SETS; do IFS=: read -r _ _ split <<< "$spec"; needed+=" $split"; done
    for split in $needed; do
        [ -f "$(labels_file "$split")" ] || { echo "missing $(labels_file "$split"): run data/build_sound_labels.py" >&2; exit 1; }
    done
    LABEL_TRAIN_ARGS=(--sound_labels "$LABELS" --train_labels "$(labels_file train)" --val_labels "$(labels_file val)")
fi
[ "$ZERO_AUDIO" = 1 ] && LABEL_TRAIN_ARGS+=(--zero_audio)
BEST_ARGS=(--load_best_model_at_end)
[ "$KEEP" = last ] && BEST_ARGS=(--track_best)
[ -n "$RESUME_FROM" ] && BEST_ARGS+=(--resume_from "$RESUME_FROM")
step train python train.py \
    --train_csv "$DATA_DIR/train.csv" --train_hdf5 "$FEAT_DIR/audiocaps_train.hdf5" \
    --train_retrieval_cache "$(cache train)" \
    --val_csv "$DATA_DIR/val.csv" --val_hdf5 "$FEAT_DIR/audiocaps_val.hdf5" \
    --val_retrieval_cache "$(cache val)" \
    --output_dir "$RUN_DIR" \
    --encoder_name "$ENCODER_NAME" --decoder_name "$DECODER_NAME" \
    "${ARCH_ARGS[@]}" "${DECODER_ARGS[@]}" \
    "${RAG_ARGS[@]}" --prompt_dropout "$PROMPT_DROPOUT" "${LABEL_TRAIN_ARGS[@]}" \
    --num_train_epochs "$EPOCHS" --per_device_train_batch_size "$BATCH" \
    --per_device_eval_batch_size "$BATCH" --learning_rate "$LR" --seed "$SEED" \
    --eval_save_strategy epoch "${BEST_ARGS[@]}" --save_total_limit 2 \
    --snapshot_every "$SNAPSHOT_EVERY" --checkpoint_every "$CHECKPOINT_EVERY" "${EARLY_ARGS[@]}" --resume --bf16 --num_workers "$WORKERS"

SPICE_ARGS=()
[ "$SKIP_SPICE" = 1 ] && SPICE_ARGS=(--skip_spice)

# 2. Generate and score on each eval set
for spec in $EVAL_SETS; do
    IFS=: read -r name csv split <<< "$spec"
    LABEL_EVAL_ARGS=()
    [ "$LABELS" != 0 ] && LABEL_EVAL_ARGS=(--labels_path "$(labels_file "$split")")
    step "eval_$name" python evaluate.py \
        --checkpoint "$RUN_DIR" --csv_path "$csv" \
        --hdf5_path "$FEAT_DIR/audiocaps_$split.hdf5" --retrieval_cache "$(cache "$split")" \
        --output_path "$RUN_DIR/preds_$name.json" "${LABEL_EVAL_ARGS[@]}"
    step "score_$name" python score_predictions.py \
        --predictions "$RUN_DIR/preds_$name.json" --output "$RUN_DIR/metrics_$name.json" \
        --train_csv "$DATA_DIR/train.csv" "${SPICE_ARGS[@]}"
done

# 3. Audio ablation on the first eval set
IFS=: read -r name csv split <<< "${EVAL_SETS%% *}"
LABEL_ABLATE=""
[ "$LABELS" != 0 ] && LABEL_ABLATE="--labels_path '$(labels_file "$split")'"
if [ "$ZERO_AUDIO" = 1 ]; then
    echo "=== skip ablate (no-audio control: the model never saw audio)"
else
    step ablate bash -c "set -o pipefail; python scripts/ablate_audio.py --checkpoint '$RUN_DIR' --csv_path '$csv' \
        --hdf5_path '$FEAT_DIR/audiocaps_$split.hdf5' --retrieval_cache '$(cache "$split")' $LABEL_ABLATE \
        --batch_size '$BATCH' --num_workers '$WORKERS' | tee '$RUN_DIR/ablate_$name.txt'"
fi

# 4. Copy baseline: output the top retrieved caption for every clip
if [ "$K" -gt 0 ]; then
    for spec in $EVAL_SETS; do
        IFS=: read -r name csv split <<< "$spec"
        step "copy_$name" python scripts/copy_retrieval_baseline.py \
            --csv_path "$csv" --retrieval_cache "$(cache "$split")" --rank 1 \
            --hdf5_path "$FEAT_DIR/audiocaps_$split.hdf5" --output_path "$RUN_DIR/copy_preds_$name.json"
        step "copy_score_$name" python score_predictions.py \
            --predictions "$RUN_DIR/copy_preds_$name.json" --output "$RUN_DIR/copy_metrics_$name.json" \
            --train_csv "$DATA_DIR/train.csv" "${SPICE_ARGS[@]}"
    done
fi

# 4b. Snapshots (KEEP=last): generate and score each on the first eval set,
#     to see at which epoch caption quality peaks
if [ -d "$RUN_DIR/snapshots" ]; then
    IFS=: read -r name csv split <<< "${EVAL_SETS%% *}"
    LABEL_EVAL_ARGS=()
    [ "$LABELS" != 0 ] && LABEL_EVAL_ARGS=(--labels_path "$(labels_file "$split")")
    for snap in "$RUN_DIR"/snapshots/epoch* "$RUN_DIR"/snapshots/best; do
        [ -d "$snap" ] || continue
        e=$(basename "$snap")
        step "snap_${e}_eval_$name" python evaluate.py \
            --checkpoint "$snap" --csv_path "$csv" \
            --hdf5_path "$FEAT_DIR/audiocaps_$split.hdf5" --retrieval_cache "$(cache "$split")" \
            --output_path "$snap/preds_$name.json" "${LABEL_EVAL_ARGS[@]}"
        step "snap_${e}_score_$name" python score_predictions.py \
            --predictions "$snap/preds_$name.json" --output "$snap/metrics_$name.json" \
            --train_csv "$DATA_DIR/train.csv" "${SPICE_ARGS[@]}"
    done
fi

# 5. Summary
echo "=== summary  $(date +%T)"
python - "$RUN_DIR" $EVAL_SETS <<'EOF'
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
cols = ["CIDEr", "SPIDEr", "METEOR", "eos_stop_rate", "max_tokens_rate",
        "unique_rate", "train_copy_rate", "mean_words"]
print(f"{'':22s}" + "".join(f"{c:>16s}" for c in cols))
for spec in sys.argv[2:]:
    name = spec.split(":")[0]
    for label, f in [(f"model / {name}", f"metrics_{name}.json"),
                     (f"copy top-1 / {name}", f"copy_metrics_{name}.json")]:
        p = run / f
        if not p.exists():
            continue
        m = json.loads(p.read_text())
        cells = "".join(f"{m[c]:>16.3f}" if isinstance(m.get(c), (int, float)) else f"{'-':>16s}"
                        for c in cols)
        print(f"{label:22s}{cells}")
snaps = (sorted(run.glob("snapshots/epoch*/metrics_*.json"))
         + sorted(run.glob("snapshots/best/metrics_*.json")))
if snaps:
    print()
    print("snapshots (first eval set; best = lowest val loss):")
    for p in snaps:
        m = json.loads(p.read_text())
        name = p.parent.name
        if name == "best":
            state = p.parent / "trainer_state.json"
            if state.exists():
                name = f"best (ep {round(json.loads(state.read_text()).get('epoch', 0))})"
        label = f"{name} / {p.stem.removeprefix('metrics_')}"
        cells = "".join(f"{m[c]:>16.3f}" if isinstance(m.get(c), (int, float)) else f"{'-':>16s}"
                        for c in cols)
        print(f"{label:22s}{cells}")
for p in sorted(run.glob("ablate_*.txt")):
    print()
    print(f"audio ablation ({p.stem.removeprefix('ablate_')}):")
    lines = p.read_text().splitlines()
    start = next((i for i, l in enumerate(lines) if l.startswith("condition")), 0)
    print("\n".join(lines[start:]))
EOF
echo "=== all done  $(date)"
