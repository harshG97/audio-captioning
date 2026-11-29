#!/bin/bash
# Submit a RECAP job to Slurm with the right resources and settings.
#
#   scripts/submit.sh <job> [extra sbatch options]
#   scripts/submit.sh list
#
# Cluster settings come from your environment (put them in ~/.bashrc), so no
# account names or email addresses live in the repo:
#   RECAP_ACCOUNT   charge account (required), e.g. from pace-quota
#   RECAP_QOS       inferno (paid, default) or embers (free, preemptible)
#   RECAP_GPU       GPU type as listed by `sinfo -o "%G"` (default a100)
#   RECAP_CPUS      CPU cores (default 8; capped at 4 on l40s nodes)
#   RECAP_MEM       memory (default 64G)
#   NOTIFY_EMAIL    if set, email on job start, end and failure
#
# Any run setting can be overridden for one submission, for example
#   SEED=1 scripts/submit.sh run-a
#   K=2 EPOCHS=5 scripts/submit.sh g2
# K sets the captions per prompt (1 to 4, taken from the top-4 caches) and
# appears in the run name (a_paper_k2_s42), so each k gets its own run folder.
# DEDUP=1 retrieves from distinct captions only (repeated captions merged);
# the run name gets a _dedup suffix so both versions sit side by side.
# DRY_RUN=1 prints the sbatch command instead of submitting.
#
# Experiment settings (training jobs). Each non-default value adds a suffix
# to the run name, so a variant never lands in an existing run's folder:
#   XATTN=28|14|7|3.5|1.75   cross-attention size in millions (default 7)  -> _x28
#   TRAIN_DECODER=1          fine-tune all of GPT-2, not just cross-attention -> _ftdec
#   PROMPT_DROPOUT=0.3       train without the retrieved captions 30% of the time -> _pd0.3
#   LABELS=5                 show up to 5 of each clip's sound labels in the prompt
#                            ("Sounds: speech; typing"), from LABELS_DIR/labels_<split>.json
#                            (data/build_sound_labels.py; default FEAT_DIR)    -> _lab5
#   ZERO_AUDIO=1             control: audio features replaced by zeros         -> _noaudio
#   ARCH=prefix              a decoder-only LLM (DECODER_NAME, default Qwen/Qwen2.5-1.5B)
#                            reading the audio as prefix tokens, with LoRA; defaults
#                            EPOCHS=20 PATIENCE=3 LR=1e-4                     -> _prefix
#     With ARCH=prefix only:
#     AUDIO_POOL=1|2|4       feature vectors per audio token (default 4)      -> _ap2
#     AUDIO_MERGE=concat     stack them side by side instead of averaging     -> _ap2c
#     PROJ_LR=1e-3           the projector's own learning rate; LR is then LoRA's -> _plr1e-3
#     LORA_WARMUP=1          epochs in which only the projector trains        -> _wu1
#     LORA_TARGETS=attn      LoRA on the attention layers only (default all)  -> _attn
#     LORA_R=8               LoRA rank (default 16; alpha is twice the rank)  -> _r8
#     LORA_DROPOUT=0.1       LoRA dropout (default 0.05)                      -> _ld0.1
#     LAYER_MERGE=concat     on features with several encoder layers: keep the layers
#                            side by side instead of blending them            -> _lcat
#   KEEP=last                train all EPOCHS without early stopping and keep the
#                            last epoch, as RECAP's code does. snapshots/ gets full,
#                            resumable checkpoints every CHECKPOINT_EVERY (20)
#                            epochs and of the lowest-val-loss epoch, all scored
#                            (SNAPSHOT_EVERY=N adds model-only ones) -> _last
# Pointing a training job at other features, caches or models, or starting it
# from another run's checkpoint, needs a TAG, which is appended to the run
# name (TAG=ds2 -> a_paper_k4_ds2_s42):
#   FEAT_DIR, CACHE_DIR, ENCODER_NAME, DECODER_NAME, RESUME_FROM
#   RESUME_FROM=<run>/snapshots/epoch040 TAG=from40 KEEP=last scripts/submit.sh run-a
#   CACHE_DIR=$HOME/scratch/recap/features TAG=ds2 scripts/submit.sh run-a
# Preprocessing takes CLAP=<checkpoint> (default laion/clap-htsat-fused) and
# refuses to mix checkpoints in one FEAT_DIR, e.g. for the paper split only:
#   CLAP=laion/clap-htsat-unfused FEAT_DIR=$HOME/scratch/recap/features_unfused \
#   DATA_DIR=data/paper_split scripts/submit.sh preprocess
# BEATs features for cross-attention (paper split, in features_beats; POOL=1
# keeps all 496 vectors per clip instead of 124), then train with CLAP
# retrieval caches from another folder:
#   BEATS_CKPT=~/models/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt scripts/submit.sh beats-features
#   FEAT_DIR=$HOME/scratch/recap/features_beats CACHE_DIR=$HOME/scratch/recap/features_unfused \
#   TAG=beats scripts/submit.sh run-a
#
# LOCAL=1 runs the job right here instead of submitting it, for a single GPU
# machine without Slurm (a cloud instance, say). Activate the conda env
# first and set AUDIO_DIR for the preprocessing jobs; RECAP_ACCOUNT is not
# needed and extra sbatch options are ignored. The log is tee'd to logs/.
#   LOCAL=1 AUDIO_DIR=~/data/audiocaps_raw_audio scripts/submit.sh preprocess
#   LOCAL=1 K=2 DEDUP=1 scripts/submit.sh g2

set -euo pipefail
cd "$(dirname "$0")/.."

# Values given by the caller, before any defaults are filled in below.
ORIG_FEAT_DIR=${FEAT_DIR:-}
ORIG_CACHE_DIR=${CACHE_DIR:-}
ORIG_ENCODER_NAME=${ENCODER_NAME:-}
ORIG_DECODER_NAME=${DECODER_NAME:-}
ORIG_PATIENCE=${PATIENCE:-}
TRAIN_DIR=${TRAIN_DIR:-}

usage() {
    cat <<'EOF'
jobs:
  preprocess    CLAP features, retrieval embeddings, empty and top-4 caches (full splits),
                top-4 caches both as-is and over distinct captions (_dedup)
  paper-caches  top-4 caches with the paper split's train captions as the datastore
                (reuses the preprocess features; run after preprocess)
  beats-features  BEATs features (BEATS_CKPT=<.pt>) and empty caches for the paper split,
                in features_beats; retrieval caches still come from CLAP
  expand-data   paper train + the other AudioCaps 2.0 train clips (data/expanded/cap3 and
                cap3_agree10) and their retrieval caches (features_unfused_plus); train on
                them with TRAIN_DIR=data/expanded/<name> (run after preprocess)
  g1            sanity gate 1: k=0, 1 epoch on the full train set, checked on val
  g2            sanity gate 2: k=4, 3 epochs on the full train set, checked on val
  run-a         paper-faithful: paper split, k=4, up to 100 epochs, early stopping
  run-b         same settings on the full 91k train set, tested on both test sets
  run-c         no-retrieval baseline: paper split, k=0, same settings as run-a
  decode        re-decode a finished run (RUN=<run folder name or path>) with other
                beam-search length penalties (LENGTH_PENALTIES, default "0 0.5 1") and
                score each; results go to <run>/decode/
EOF
}

job=${1:-}
[ -n "$job" ] || { usage; exit 1; }
shift
[ "$job" = list ] && { usage; exit 0; }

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
export FEAT_DIR=${FEAT_DIR:-$SCRATCH_RECAP/features}
export RUNS_DIR=${RUNS_DIR:-$SCRATCH_RECAP/runs}
export SEED=${SEED:-42}
PAPER_FEAT=$SCRATCH_RECAP/features_paper
DEDUP_SUFFIX=""
if [ "${DEDUP:-0}" = 1 ]; then
    export CACHE_VARIANT=_dedup
    DEDUP_SUFFIX=_dedup
fi

# Run-name suffix for the experiment settings (empty with the defaults, so
# existing run names are unchanged).
VARIANT=""
if [ -n "${XATTN:-}" ]; then
    case $XATTN in
        28|14|7|3.5|1.75) ;;
        *) echo "XATTN must be one of 28 14 7 3.5 1.75 (got $XATTN)" >&2; exit 1 ;;
    esac
    [ "$XATTN" = 7 ] || VARIANT+="_x$XATTN"
fi
case ${TRAIN_DECODER:-0} in
    0) ;;
    1) VARIANT+="_ftdec" ;;
    *) echo "TRAIN_DECODER must be 0 or 1 (got $TRAIN_DECODER)" >&2; exit 1 ;;
esac
if [ -n "${PROMPT_DROPOUT:-}" ]; then
    [[ $PROMPT_DROPOUT =~ ^(0(\.[0-9]+)?|1(\.0+)?)$ ]] || { echo "PROMPT_DROPOUT must be a number from 0 to 1 (got $PROMPT_DROPOUT)" >&2; exit 1; }
    awk -v p="$PROMPT_DROPOUT" 'BEGIN { exit (p + 0 == 0) }' && VARIANT+="_pd$PROMPT_DROPOUT"
fi
if [ -n "${LABELS:-}" ]; then
    [[ $LABELS =~ ^[0-9]+$ ]] || { echo "LABELS must be a whole number (got $LABELS)" >&2; exit 1; }
    if [ "$LABELS" != 0 ]; then VARIANT+="_lab$LABELS"; fi
fi
case ${ZERO_AUDIO:-0} in
    0) ;;
    1) VARIANT+="_noaudio" ;;
    *) echo "ZERO_AUDIO must be 0 or 1 (got $ZERO_AUDIO)" >&2; exit 1 ;;
esac
case ${KEEP:-best} in
    best) ;;
    last) VARIANT+="_last" ;;
    *) echo "KEEP must be best or last (got $KEEP)" >&2; exit 1 ;;
esac
PREFIX_SETTINGS="AUDIO_POOL AUDIO_MERGE LORA_R LORA_TARGETS LORA_DROPOUT PROJ_LR LORA_WARMUP LAYER_MERGE"
NUMBER='^([0-9]+\.?[0-9]*|\.[0-9]+)(e-?[0-9]+)?$'
case ${ARCH:-xattn} in
    xattn)
        for v in $PREFIX_SETTINGS; do
            if [ -n "${!v:-}" ]; then echo "$v only applies with ARCH=prefix" >&2; exit 1; fi
        done ;;
    prefix)
        if { [ -n "${XATTN:-}" ] && [ "$XATTN" != 7 ]; } || [ "${TRAIN_DECODER:-0}" != 0 ]; then
            echo "ARCH=prefix has no cross-attention and trains LoRA: XATTN and TRAIN_DECODER do not apply" >&2; exit 1
        fi
        VARIANT+="_prefix"
        case ${AUDIO_POOL:-4} in 1|2|4) ;; *) echo "AUDIO_POOL must be 1, 2 or 4 (got $AUDIO_POOL)" >&2; exit 1 ;; esac
        case ${AUDIO_MERGE:-mean} in mean|concat) ;; *) echo "AUDIO_MERGE must be mean or concat (got $AUDIO_MERGE)" >&2; exit 1 ;; esac
        case ${LORA_TARGETS:-all} in all|attn) ;; *) echo "LORA_TARGETS must be all or attn (got $LORA_TARGETS)" >&2; exit 1 ;; esac
        case ${LAYER_MERGE:-mix} in mix|concat) ;; *) echo "LAYER_MERGE must be mix or concat (got $LAYER_MERGE)" >&2; exit 1 ;; esac
        [[ ${LORA_R:-16} =~ ^[1-9][0-9]*$ ]] || { echo "LORA_R must be a positive whole number (got $LORA_R)" >&2; exit 1; }
        for v in LORA_DROPOUT PROJ_LR LORA_WARMUP; do
            if [ -n "${!v:-}" ] && ! [[ ${!v} =~ $NUMBER ]]; then echo "$v must be a number (got ${!v})" >&2; exit 1; fi
        done
        # Each non-default setting shows in the run name.
        if [ "${AUDIO_POOL:-4}" != 4 ] || [ "${AUDIO_MERGE:-mean}" != mean ]; then
            VARIANT+="_ap${AUDIO_POOL:-4}"
            if [ "${AUDIO_MERGE:-mean}" = concat ]; then VARIANT+="c"; fi
        fi
        if [ "${LORA_R:-16}" != 16 ]; then VARIANT+="_r$LORA_R"; fi
        if [ "${LORA_TARGETS:-all}" != all ]; then VARIANT+="_$LORA_TARGETS"; fi
        if [ "${LORA_DROPOUT:-0.05}" != 0.05 ]; then VARIANT+="_ld$LORA_DROPOUT"; fi
        if [ -n "${PROJ_LR:-}" ]; then VARIANT+="_plr$PROJ_LR"; fi
        if [ -n "${LORA_WARMUP:-}" ] && [ "$LORA_WARMUP" != 0 ]; then VARIANT+="_wu$LORA_WARMUP"; fi
        if [ "${LAYER_MERGE:-mix}" = concat ]; then VARIANT+="_lcat"; fi
        # An LLM with LoRA converges in far fewer epochs than RECAP's
        # cross-attention, at a higher learning rate.
        export DECODER_NAME=${DECODER_NAME:-Qwen/Qwen2.5-1.5B} EPOCHS=${EPOCHS:-20} \
               PATIENCE=${PATIENCE:-3} LR=${LR:-1e-4} ;;
    *) echo "ARCH must be xattn or prefix (got $ARCH)" >&2; exit 1 ;;
esac
if [ -n "${TAG:-}" ]; then
    [[ $TAG =~ ^[A-Za-z0-9.-]+$ ]] || { echo "TAG may only use letters, digits, . and - (got $TAG)" >&2; exit 1; }
    VARIANT+="_$TAG"
fi

case $job in
    preprocess)
        script=scripts/phoenix_preprocess.sbatch; time=08:00:00 ;;
    paper-caches)
        script=scripts/phoenix_preprocess.sbatch; time=01:00:00
        export REUSE_FROM=$FEAT_DIR FEAT_DIR=$PAPER_FEAT DATA_DIR=data/paper_split ;;
    beats-features)
        script=scripts/phoenix_beats.sbatch; time=02:00:00
        : "${BEATS_CKPT:?set BEATS_CKPT to the BEATs .pt checkpoint}"
        export FEAT_DIR=${ORIG_FEAT_DIR:-$SCRATCH_RECAP/features_beats} DATA_DIR=${DATA_DIR:-data/paper_split} \
               MATCH_FEAT_DIR=${MATCH_FEAT_DIR:-$SCRATCH_RECAP/features} ;;
    g1)
        script=scripts/phoenix_train.sbatch; time=03:00:00
        export RUN_NAME=${RUN_NAME:-g1_k${K:-0}${VARIANT}_s$SEED} K=${K:-0} EPOCHS=${EPOCHS:-1} \
               DATA_DIR=data SKIP_SPICE=${SKIP_SPICE:-1} ;;
    g2)
        script=scripts/phoenix_train.sbatch; time=06:00:00
        export RUN_NAME=${RUN_NAME:-g2_k${K:-4}${DEDUP_SUFFIX}${VARIANT}_s$SEED} K=${K:-4} EPOCHS=${EPOCHS:-3} \
               DATA_DIR=data SKIP_SPICE=${SKIP_SPICE:-1} ;;
    run-a)
        script=scripts/phoenix_train.sbatch; time=24:00:00
        export RUN_NAME=${RUN_NAME:-a_paper_k${K:-4}${DEDUP_SUFFIX}${VARIANT}_s$SEED} K=${K:-4} EPOCHS=${EPOCHS:-100} \
               PATIENCE=${PATIENCE:-5} DATA_DIR=${TRAIN_DIR:-data/paper_split} CACHE_DIR=${CACHE_DIR:-$PAPER_FEAT} \
               SKIP_SPICE=${SKIP_SPICE:-0} \
               EVAL_SETS="val:data/paper_split/val.csv:val test:data/paper_split/test.csv:test" ;;
    run-b)
        script=scripts/phoenix_train.sbatch; time=24:00:00
        export RUN_NAME=${RUN_NAME:-b_full_k${K:-4}${DEDUP_SUFFIX}${VARIANT}_s$SEED} K=${K:-4} EPOCHS=${EPOCHS:-100} \
               PATIENCE=${PATIENCE:-5} DATA_DIR=data SKIP_SPICE=${SKIP_SPICE:-0} \
               EVAL_SETS="val:data/val.csv:val test:data/test.csv:test papertest:data/paper_split/test.csv:test" ;;
    run-c)
        script=scripts/phoenix_train.sbatch; time=24:00:00
        export RUN_NAME=${RUN_NAME:-c_paper_k${K:-0}${VARIANT}_s$SEED} K=${K:-0} EPOCHS=${EPOCHS:-100} \
               PATIENCE=${PATIENCE:-5} DATA_DIR=${TRAIN_DIR:-data/paper_split} SKIP_SPICE=${SKIP_SPICE:-0} \
               EVAL_SETS="val:data/paper_split/val.csv:val test:data/paper_split/test.csv:test" ;;
    decode)
        script=scripts/phoenix_decode.sbatch; time=01:00:00
        : "${RUN:?set RUN to a finished run: its folder name under $RUNS_DIR, or a path}"
        case $RUN in */*) RUN_DIR=${RUN%/} ;; *) RUN_DIR=$RUNS_DIR/$RUN ;; esac
        for f in model.safetensors config.json settings.txt; do
            [ -f "$RUN_DIR/$f" ] || { echo "$RUN_DIR has no $f: not a finished run" >&2; exit 1; }
        done
        # The run's own settings.txt names its features, caches and labels.
        # FEAT_DIR and CACHE_DIR are not passed on as overrides: one left in
        # the shell from a training job would feed the model another run's
        # inputs. DECODE_FEAT_DIR, DECODE_CACHE_DIR and DECODE_LABELS_DIR do.
        export RUN_DIR SCRATCH_RECAP \
               LENGTH_PENALTIES="${LENGTH_PENALTIES:-0 0.5 1}" SKIP_SPICE=${SKIP_SPICE:-1} \
               EVAL_SETS="${EVAL_SETS:-val:data/paper_split/val.csv:val test:data/paper_split/test.csv:test}"
        for lp in $LENGTH_PENALTIES; do
            [[ $lp =~ ^([0-9]+\.?[0-9]*|\.[0-9]+)$ ]] || { echo "LENGTH_PENALTIES must be numbers of 0 or more (got $lp)" >&2; exit 1; }
        done ;;
    expand-data)
        script=scripts/phoenix_expand.sbatch; time=02:00:00
        export EMB_DIR=${EMB_DIR:-$SCRATCH_RECAP/features} DATASTORE_DIR=${DATASTORE_DIR:-$SCRATCH_RECAP/features_unfused} \
               CACHE_DIR=${ORIG_CACHE_DIR:-$SCRATCH_RECAP/features_unfused_plus} ;;
    *)
        echo "unknown job: $job" >&2; usage >&2; exit 1 ;;
esac
if [ -n "${LAYERS:-}" ]; then
    # A training job takes its layers from the features folder (encoder.txt).
    [ "$job" = beats-features ] || { echo "LAYERS only applies to beats-features; a training job reads the layers from FEAT_DIR" >&2; exit 1; }
    [[ $LAYERS =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "LAYERS must be numbers separated by commas, e.g. 4,8,12 (got $LAYERS)" >&2; exit 1; }
fi
# LAYER_MERGE=concat needs features with several layers. The job checks this
# when it starts; say so now if the features are already there to look at.
if [ "${LAYER_MERGE:-mix}" = concat ] && [ -f "$FEAT_DIR/encoder.txt" ] \
   && ! grep -q 'layers=[0-9][0-9]*,' "$FEAT_DIR/encoder.txt"; then
    echo "LAYER_MERGE=concat: $FEAT_DIR holds one encoder layer ($(cat "$FEAT_DIR/encoder.txt")); use features made with LAYERS=4,8,12" >&2
    exit 1
fi

if [ -n "${RESUME_FROM:-}" ]; then
    for f in trainer_state.json optimizer.pt scheduler.pt; do
        if [ ! -f "$RESUME_FROM/$f" ]; then
            echo "RESUME_FROM=$RESUME_FROM is not a full checkpoint (no $f); model-only snapshots cannot be resumed" >&2
            exit 1
        fi
    done
fi

# KEEP=last trains every epoch, so early stopping is off.
if [ "${KEEP:-best}" = last ] && [ "$script" = scripts/phoenix_train.sbatch ]; then
    if [ -n "$ORIG_PATIENCE" ] && [ "$ORIG_PATIENCE" != 0 ]; then
        echo "KEEP=last trains every epoch; it cannot be combined with PATIENCE=$ORIG_PATIENCE" >&2
        exit 1
    fi
    export PATIENCE=0
fi

# Other training data (TRAIN_DIR) is only for run-a and run-c, and must keep
# the paper split's val and test, so selection and scores stay comparable.
if [ -n "$TRAIN_DIR" ]; then
    if [ "$job" != run-a ] && [ "$job" != run-c ]; then
        echo "TRAIN_DIR is for run-a and run-c only" >&2; exit 1
    fi
    for split in val test; do
        if ! cmp -s "$TRAIN_DIR/$split.csv" "data/paper_split/$split.csv"; then
            echo "$TRAIN_DIR/$split.csv differs from data/paper_split/$split.csv" >&2; exit 1
        fi
    done
    [ -f "$TRAIN_DIR/train.csv" ] || { echo "no $TRAIN_DIR/train.csv" >&2; exit 1; }
fi

# A training job pointed at other features, caches or models must say so in
# its run name; otherwise it would reuse (and skip) an existing run's steps.
if [ "$script" = scripts/phoenix_train.sbatch ] && [ -z "${TAG:-}" ]; then
    default_cache=$FEAT_DIR
    [ "$job" = run-a ] && default_cache=$PAPER_FEAT
    overridden=()
    [ -n "$ORIG_FEAT_DIR" ] && [ "${ORIG_FEAT_DIR%/}" != "$SCRATCH_RECAP/features" ] && overridden+=(FEAT_DIR)
    [ -n "$ORIG_CACHE_DIR" ] && [ "${ORIG_CACHE_DIR%/}" != "$default_cache" ] && overridden+=(CACHE_DIR)
    [ -n "$ORIG_ENCODER_NAME" ] && [ "$ORIG_ENCODER_NAME" != laion/clap-htsat-fused ] && overridden+=(ENCODER_NAME)
    [ -n "$ORIG_DECODER_NAME" ] && [ "$ORIG_DECODER_NAME" != gpt2 ] && overridden+=(DECODER_NAME)
    [ -n "${RESUME_FROM:-}" ] && overridden+=(RESUME_FROM)
    [ -n "$TRAIN_DIR" ] && overridden+=(TRAIN_DIR)
    if [ ${#overridden[@]} -gt 0 ]; then
        echo "${overridden[*]} set: also set TAG=<name> so this variant gets its own run folder" >&2
        exit 1
    fi
fi

mkdir -p logs
echo "job: $job  script: $script  ${RUN_NAME:+run: $RUNS_DIR/$RUN_NAME}${RUN_DIR:+run: $RUN_DIR}"

# The commit at submission; the training job warns if the code has changed
# by the time it starts (it reads the scripts then, not now).
export RECAP_COMMIT=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
if [ "$LOCAL" = 1 ]; then
    # No module system or cluster paths here: use the active env, keep the
    # Hugging Face cache in $HOME, and require the audio location explicitly.
    export SKIP_CONDA=1 PROJ=${PROJ:-$SCRATCH_RECAP}
    export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
    if { [ "$script" = scripts/phoenix_preprocess.sbatch ] && [ -z "${REUSE_FROM:-}" ]; } \
       || [ "$script" = scripts/phoenix_beats.sbatch ] || [ "$script" = scripts/phoenix_expand.sbatch ]; then
        : "${AUDIO_DIR:?set AUDIO_DIR to the raw audio folder}"
    fi
    [ $# -eq 0 ] || echo "note: LOCAL=1 ignores the sbatch options: $*"
    log=logs/recap-$job-$(date +%Y%m%d-%H%M%S).log
    if [ "${DRY_RUN:-0}" = 1 ]; then
        echo "bash $script 2>&1 | tee $log"
        env | grep -E '^(RUN_NAME|K|EPOCHS|PATIENCE|SEED|DATA_DIR|FEAT_DIR|CACHE_DIR|CACHE_VARIANT|RUNS_DIR|REUSE_FROM|EVAL_SETS|SKIP_SPICE|XATTN|TRAIN_DECODER|ARCH|LR|AUDIO_POOL|AUDIO_MERGE|LORA_R|LORA_TARGETS|LORA_DROPOUT|PROJ_LR|LORA_WARMUP|PROMPT_DROPOUT|LABELS|LABELS_DIR|ZERO_AUDIO|LAYERS|LAYER_MERGE|RUN_DIR|LENGTH_PENALTIES|DECODE_FEAT_DIR|DECODE_CACHE_DIR|DECODE_LABELS_DIR|KEEP|SNAPSHOT_EVERY|CHECKPOINT_EVERY|RESUME_FROM|ENCODER_NAME|DECODER_NAME|CLAP|BEATS_CKPT|POOL|MATCH_FEAT_DIR|EMB_DIR|DATASTORE_DIR|CAP|DROP_PCT|AUDIO_DIR|HF_HOME)=' | sort
        exit 0
    fi
    echo "log: $log"
    bash "$script" 2>&1 | tee "$log"   # pipefail: exits with the job's status
    exit
fi

args=(--account="$RECAP_ACCOUNT" --qos="$QOS" --gres="gpu:$GPU:1"
      --cpus-per-task="$CPUS" --mem="$MEM" --time="$time" --job-name="recap-$job")
if [ -n "${NOTIFY_EMAIL:-}" ]; then
    args+=("--mail-type=BEGIN,END,FAIL" --mail-user="$NOTIFY_EMAIL")
fi
if [ "${DRY_RUN:-0}" = 1 ]; then
    printf 'sbatch'; printf ' %q' "${args[@]}" "$@" "$script"; echo
    env | grep -E '^(RUN_NAME|K|EPOCHS|PATIENCE|SEED|DATA_DIR|FEAT_DIR|CACHE_DIR|CACHE_VARIANT|RUNS_DIR|REUSE_FROM|EVAL_SETS|SKIP_SPICE|XATTN|TRAIN_DECODER|ARCH|LR|AUDIO_POOL|AUDIO_MERGE|LORA_R|LORA_TARGETS|LORA_DROPOUT|PROJ_LR|LORA_WARMUP|PROMPT_DROPOUT|LABELS|LABELS_DIR|ZERO_AUDIO|LAYERS|LAYER_MERGE|RUN_DIR|LENGTH_PENALTIES|DECODE_FEAT_DIR|DECODE_CACHE_DIR|DECODE_LABELS_DIR|KEEP|SNAPSHOT_EVERY|CHECKPOINT_EVERY|RESUME_FROM|ENCODER_NAME|DECODER_NAME|CLAP|BEATS_CKPT|POOL|MATCH_FEAT_DIR|EMB_DIR|DATASTORE_DIR|CAP|DROP_PCT)=' | sort
    exit 0
fi
sbatch "${args[@]}" "$@" "$script"
