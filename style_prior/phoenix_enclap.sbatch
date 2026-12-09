#!/bin/bash
# The EnCLAP extension, in the enclap environment (EnCLAP's pinned versions; see
# README.md, "EnCLAP"). Submit through style_prior/submit.sh:
#   style_prior/submit.sh enclap-features
#   CHECKPOINT=audiocaps|clotho [SIZE=large] style_prior/submit.sh enclap-repro
# SIZE: base (default) or large. A large checkpoint's results go to
# ENCLAP_ROOT/<CHECKPOINT>-large/, base's to ENCLAP_ROOT/<CHECKPOINT>/.
#
# STAGE=features  EnCodec codes and CLAP embeddings, made with EnCLAP's own
#                 preprocessing calls (style_prior/enclap_features.py), for
#                 AudioCaps validation and test (AC_DATA) and Clotho validation
#                 and evaluation (CLOTHO_DATA), in FEATURES. What is made is kept,
#                 so a job submitted again continues.
# STAGE=repro     the reproduction gate of one checkpoint: their test CSV pointed
#                 at FEATURES, their evaluate.py unchanged, then gate.json in
#                 ENCLAP_ROOT/<CHECKPOINT>/repro. The job fails if the gate does.
# In the audio environment (CONDA_ENV):
# STAGE=lms       their training captions (style_prior.enclap_lm captions), then
#                 one style LM per dataset in EnCLAP's layout, in LM_ROOT. An LM
#                 whose style_lm.json is there is kept.
# STAGE=decode    style_prior.enclap_decode: the home check against the gate's
#                 captions, then the other dataset (DATASET) into DECODE_OUT:
#                 plain decoding, and with TARGETS the length control, the mask
#                 and the fusion grid (PRIORS, A, B, PUSH, EOS_BIAS, ALPHA).
# STAGE=confirm   the picks (TUNED, written by style_prior.tune) on the test set,
#                 then summary, by-style table, FENSE and style_prior.confirm
#                 with CONFIRM_ARGS.
# STAGE=fense     FENSE of what DECODE_OUT holds.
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
CONDA_ENV=${CONDA_ENV:-audio}                                   # ours: lms, decode, confirm, fense
PROJ=${PROJ:-/storage/project/r-amadabhushi9-ext_em/hgupta312}
SCRATCH_RECAP=${SCRATCH_RECAP:-$HOME/scratch/recap}
STAGE=${STAGE:?set STAGE to features, repro, lms, decode, confirm or fense (style_prior/submit.sh sets it)}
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
LM_ROOT=${LM_ROOT:-$ENCLAP_ROOT/lms}                           # captions/, audiocaps/, clotho/
FENSE_DIR=${FENSE_DIR:-$SCRATCH_RECAP/style_prior/fense}       # the two FENSE models
ALPHA=${ALPHA:-0.1}
SIZE=${SIZE:-base}                                             # EnCLAP-base or -large
CHECKSUMS=${CHECKSUMS:-$ENCLAP_ROOT/checksums.txt}             # sha256 of the downloads (the large weights)
case $SIZE in base|large) ;; *) echo "SIZE is base or large (got $SIZE)" >&2; exit 1 ;; esac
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
        CKPT_DIR=${CKPT_DIR:-$ENCLAP_ROOT/checkpoints/$CHECKPOINT/$SIZE}
        THEIR_CSV=$ENCLAP_DIR/csv/$CHECKPOINT/test.csv
        RUN_NAME=$CHECKPOINT; [ "$SIZE" = base ] || RUN_NAME=$CHECKPOINT-$SIZE
        OUT=$ENCLAP_ROOT/$RUN_NAME/repro
        echo "checkpoint: $CKPT_DIR  their test CSV: $THEIR_CSV  results: $OUT"
        need+=("$CKPT_DIR/config.json" "$CKPT_DIR/pytorch_model.bin" "$THEIR_CSV" "$FEATURES/features.txt")
        [ "$SIZE" = base ] || need+=("$CHECKSUMS") ;;
    lms)
        echo "LMs: $LM_ROOT  (excluded from the Clotho LM: their valid and test clips, and $CLOTHO_DATA/val.csv, test.csv)"
        need+=("$ENCLAP_DIR/csv/audiocaps/train.csv" "$ENCLAP_DIR/csv/clotho/train.csv" "$ENCLAP_DIR/csv/clotho/valid.csv"
               "$ENCLAP_DIR/csv/clotho/test.csv" "$CLOTHO_DATA/val.csv" "$CLOTHO_DATA/test.csv") ;;
    decode|confirm|fense)
        CHECKPOINT=${CHECKPOINT:?set CHECKPOINT to audiocaps or clotho}
        case $CHECKPOINT in audiocaps|clotho) ;; *) echo "CHECKPOINT is audiocaps or clotho (got $CHECKPOINT)" >&2; exit 1 ;; esac
        CKPT_DIR=${CKPT_DIR:-$ENCLAP_ROOT/checkpoints/$CHECKPOINT/$SIZE}
        RUN_NAME=$CHECKPOINT; [ "$SIZE" = base ] || RUN_NAME=$CHECKPOINT-$SIZE      # base keeps its first folders
        HOME_DIR=$ENCLAP_ROOT/$RUN_NAME/repro
        DATASET=${DATASET:?set DATASET (the other dataset)}
        DECODE_OUT=${DECODE_OUT:?set DECODE_OUT (the results folder)}
        EVAL_SETS=${EVAL_SETS:?set EVAL_SETS (name:csv:split)}
        echo "checkpoint: $CKPT_DIR  home check: $HOME_DIR  dataset: $DATASET  sets: $EVAL_SETS  results: $DECODE_OUT"
        need+=("$CKPT_DIR/pytorch_model.bin" "$HOME_DIR/gate.json" "$HOME_DIR/test_ours.csv" "$HOME_DIR/captions.csv"
               "$FEATURES/features.txt")
        for spec in $EVAL_SETS; do need+=("$(echo "$spec" | cut -d: -f2)"); done
        [ "$SIZE" = base ] || need+=("$CHECKSUMS")
        if [ -n "${TARGETS:-}" ]; then
            echo "grid: targets $TARGETS  priors $PRIORS (prior LM $PRIOR_LM)  a $A  b $B  push $PUSH  eos bias ${EOS_BIAS:-none}  alpha $ALPHA"
            for name in $TARGETS $PRIOR_LM; do need+=("$LM_ROOT/$name/style_lm.json"); done
        fi
        if [ "$STAGE" = confirm ]; then
            TUNED=${TUNED:?set TUNED to the picks written by style_prior.tune}
            echo "picks: $TUNED  rule: ${CONFIRM_ARGS:-the defaults of confirm.py}  FENSE models: $FENSE_DIR"
            need+=("$TUNED" "$LM_ROOT/${PRIOR_LM:?set PRIOR_LM}/style_lm.json")
        fi ;;
    *) echo "STAGE is features, repro, lms, decode, confirm or fense (got $STAGE)" >&2; exit 1 ;;
esac
for f in "${need[@]}"; do
    [ -f "$f" ] || [ "${DRY_RUN:-0}" = 1 ] || { echo "missing $f" >&2; exit 1; }
done
if [ "${DRY_RUN:-0}" = 1 ]; then exit 0; fi

# ---------- environment ----------
if [ "${SKIP_CONDA:-0}" != 1 ]; then
    module load "$ANACONDA_MODULE"
    eval "$(conda shell.bash hook)"
    case $STAGE in features|repro) conda activate "$ENCLAP_ENV" ;; *) conda activate "$CONDA_ENV" ;; esac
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
elif [ "$STAGE" = lms ]; then
    echo "=== their training captions  $(date +%T)"
    python -m style_prior.enclap_lm captions --enclap_dir "$ENCLAP_DIR" --out_dir "$LM_ROOT/captions" \
        --exclude_csv "$ENCLAP_DIR/csv/clotho/valid.csv" "$ENCLAP_DIR/csv/clotho/test.csv" \
                      "$CLOTHO_DATA/val.csv" "$CLOTHO_DATA/test.csv"
    for name in audiocaps clotho; do
        # style_lm.json is written last, so a model cut off halfway is trained again.
        if [ -f "$LM_ROOT/$name/style_lm.json" ]; then
            echo "=== language model $name: kept ($LM_ROOT/$name)"
            continue
        fi
        echo "=== language model $name  $(date +%T)"
        python -m style_prior.enclap_lm train --captions "$LM_ROOT/captions/$name.json" --output_dir "$LM_ROOT/$name" \
            --epochs "${LM_EPOCHS:-3}"
    done
    python -c "import json, sys
for d in sys.argv[1:]:
    i = json.load(open(d + '/style_lm.json'))
    print(f\"{i['set']}: {i['n_captions']} captions, held-out perplexity {i['heldout_perplexity']} (epoch {i['best_epoch']})\")" \
        "$LM_ROOT/audiocaps" "$LM_ROOT/clotho"
elif [ "$STAGE" = fense ]; then
    python -m style_prior.fense "$ENCLAP_ROOT/$RUN_NAME" --output_dir "$DECODE_OUT" --models_dir "$FENSE_DIR"
elif [ "$STAGE" = decode ] || [ "$STAGE" = confirm ]; then
    base=(python -m style_prior.enclap_decode --checkpoint "$CHECKPOINT" --size "$SIZE" --checkpoint_dir "$CKPT_DIR"
          --checksums "$CHECKSUMS"
          --enclap_dir "$ENCLAP_DIR" --features "$FEATURES" --home_check "$HOME_DIR" --dataset "$DATASET"
          --output_dir "$DECODE_OUT" --alpha "$ALPHA")
    # shellcheck disable=SC2206
    base+=(--sets $EVAL_SETS)
    BIAS_ARGS=()
    if [ "$STAGE" = confirm ]; then
        # One decode call per picked setting: the picks are single points, not a grid.
        picks=$(python -m style_prior.tune --show "$TUNED")
        echo "$picks"
        # The tuned length control has to be decoded here too, whatever EOS_BIAS says.
        EOS_BIAS="${EOS_BIAS:-} $(awk '$1 == "length" { print $2 }' <<< "$picks")"
        # shellcheck disable=SC2206
        BIAS_ARGS=(--eos_bias $EOS_BIAS)
        while read -r kind target prior a b push; do
            [ "$kind" = fusion ] || continue
            [ -f "$LM_ROOT/$target/style_lm.json" ] || { echo "no style LM $LM_ROOT/$target" >&2; exit 1; }
            PRIOR_ARGS=()
            [ "$prior" != lm ] || PRIOR_ARGS=(--prior_lm "$LM_ROOT/$PRIOR_LM")
            echo "=== picked: $target LM, prior $prior, a=$a b=$b push=$push  $(date +%T)"
            "${base[@]}" --target_lm "$LM_ROOT/$target" --prior "$prior" "${PRIOR_ARGS[@]}" --a "$a" --b "$b" \
                --push "$push" "${BIAS_ARGS[@]}" < /dev/null
        done <<< "$picks"
    elif [ -n "${TARGETS:-}" ]; then
        echo "=== decode: the grid  $(date +%T)"
        target_dirs=()
        for name in $TARGETS; do target_dirs+=("$LM_ROOT/$name"); done
        PRIOR_ARGS=()
        [[ " $PRIORS " != *" lm "* ]] || PRIOR_ARGS=(--prior_lm "$LM_ROOT/$PRIOR_LM")
        # shellcheck disable=SC2206
        [ -z "${EOS_BIAS:-}" ] || BIAS_ARGS=(--eos_bias $EOS_BIAS)
        # shellcheck disable=SC2086
        "${base[@]}" --target_lm "${target_dirs[@]}" --prior $PRIORS "${PRIOR_ARGS[@]}" --a $A --b $B --push $PUSH \
            "${BIAS_ARGS[@]}"
    else
        echo "=== decode: plain  $(date +%T)"
        "${base[@]}"
    fi
    echo "=== summary  $(date +%T)"
    python -m style_prior.summarize "$ENCLAP_ROOT/$RUN_NAME" --output_dir "$DECODE_OUT"
    if [ "$STAGE" = confirm ]; then
        echo "=== by reference style, with intervals  $(date +%T)"
        python -m style_prior.by_style "$ENCLAP_ROOT/$RUN_NAME" --output_dir "$DECODE_OUT"
        # FENSE needs two models from the internet. Without them the CIDEr tables below still stand.
        echo "=== FENSE  $(date +%T)"
        fense_failed=0
        python -m style_prior.fense "$ENCLAP_ROOT/$RUN_NAME" --output_dir "$DECODE_OUT" --models_dir "$FENSE_DIR" \
            || fense_failed=1
        echo "=== the picks against what they have to beat  $(date +%T)"
        # shellcheck disable=SC2086
        python -m style_prior.confirm "$DECODE_OUT" --tuned "$TUNED" ${CONFIRM_ARGS:-}
        if [ "$fense_failed" = 1 ]; then
            echo "=== done, but FENSE failed (see above): the last table has CIDEr only. Fix it and run enclap-fense, then this job again; nothing is decoded twice.  $(date)"
            exit 1
        fi
    fi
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
    python -m style_prior.enclap_features gate --checkpoint "$CHECKPOINT" --size "$SIZE" --checkpoint_dir "$CKPT_DIR" \
        --checksums "$CHECKSUMS" \
        --clap_ckpt "$CLAP_CKPT" --test_csv "$OUT/test_ours.csv" --captions "$OUT/captions.csv" \
        --log "$OUT/evaluate.log" --features "$FEATURES" --enclap_dir "$ENCLAP_DIR" --out "$OUT/gate.json"
fi
echo "=== all done  $(date)"
