#!/bin/bash
# Submit a style-prior job to Slurm. Run it from anywhere in the repo:
#
#   RUN=<run> style_prior/submit.sh lms       build the caption sets, train the language models (once)
#   RUN=<run> style_prior/submit.sh decode    decode a finished run over the grid (once per run)
#   style_prior/submit.sh list
#
# The same captioner on Clotho (see README.md, "Another dataset"):
#   RUN=<run> BEATS_CKPT=<.pt> style_prior/submit.sh clotho-prepare   caption files and features (once)
#   RUN=<run> style_prior/submit.sh clotho-lm                         the clotho language model (once)
#   RUN=<run> VARIANT=windows SPLIT=val style_prior/submit.sh clotho-decode   plain decoding on validation
#   RUN=<run> VARIANT=windows style_prior/submit.sh clotho-decode             the grid on evaluation
#
# Tuning on Clotho validation, then one confirming run (see README.md, "Tuning and confirming"):
#   RUN=<run> VARIANT=first10 style_prior/submit.sh clotho-tune       the tuning grid on validation
#   python -m style_prior.tune <val results of every run> --output <TUNED>     pick (no job; seconds)
#   RUN=<run> VARIANT=first10 style_prior/submit.sh clotho-confirm    the picks on evaluation, with intervals
#   RUN=<run> VARIANT=first10 style_prior/submit.sh clotho-fense      FENSE of what is decoded
#   RUN=<run> VARIANT=first10 style_prior/submit.sh clotho-aac        aac-metrics on what is decoded (CPU)
#
# Stage 3, captioners with retrieved captions (see README.md, "Retrieval on Clotho"):
#   style_prior/submit.sh retrieval-laion     check LAION-CLAP, then its Clotho caches (no RUN)
#   style_prior/submit.sh retrieval-drcap     check DRCap's CLAP, then its training and Clotho caches (no RUN)
#   RUN=<run with K>0> RETRIEVER=laion|drcap DATASTORE=clotho|ac VARIANT=first10 style_prior/submit.sh clotho-...
#     A run trained with retrieved captions is decoded with its own retriever's caches, from one datastore:
#     clotho (the Clotho development captions) or ac (the AudioCaps training captions; plain decoding only).
#     Results go to <run>/style_prior_clotho_<VARIANT>_ds-<DATASTORE>[_val]/.
#
# Stage 4, the other direction: captioners trained on Clotho, decoded on AudioCaps
# (see README.md, "The other direction"):
#   RUN=<an AudioCaps K0 run> BEATS_CKPT=<.pt> style_prior/submit.sh clotho-trainset   features of the development
#     clips, and the folder the training job reads (CLOTHO_RUN_INPUTS) (once)
#   SEED=<s> style_prior/submit.sh clotho-train      train c_clotho_k0_beats-medium_s<s> with the K0 recipe (no RUN)
#   RUN=<Clotho run> style_prior/submit.sh ac-tune     the tuning grid on AudioCaps validation (all 495 clips)
#   python -m style_prior.tune <val results of every run> --output <TUNED>     pick (no job; seconds)
#   RUN=<Clotho run> style_prior/submit.sh ac-confirm  the picks on AudioCaps test (all 975 clips), with intervals
#   RUN=<Clotho run> style_prior/submit.sh ac-fense / ac-aac   as clotho-fense and clotho-aac
#     Results go to <run>/style_prior_audiocaps[_val]/.
#   With retrieval (Clotho runs trained with RECIPE_FROM=a_paper_k3_beats-medium-drcap_s42):
#   style_prior/submit.sh retrieval-reverse-drcap        the Clotho training caches (CLOTHO_CACHES) and the
#     AudioCaps caches, both datastores (no RUN; needs the passed check of retrieval-drcap)
#   SEED=<s> RECIPE_FROM=a_paper_k3_beats-medium-drcap_s42 CLOTHO_CACHES=$SCRATCH_RECAP/clotho_run_drcap \
#     style_prior/submit.sh clotho-train
#   RUN=<run> RETRIEVER=drcap DATASTORE=ac style_prior/submit.sh ac-tune / ac-confirm / ac-aac
#   RUN=<run> RETRIEVER=drcap DATASTORE=clotho style_prior/submit.sh ac-decode   (arm C: plain decoding only)
#     Results go to <run>/style_prior_audiocaps_ds-<DATASTORE>[_val]/.
#
# The EnCLAP extension (see README.md, "EnCLAP"), in the enclap environment, on A100s (no RUN):
#   style_prior/submit.sh enclap-features                     EnCodec and CLAP inputs of every clip it decodes (once)
#   CHECKPOINT=audiocaps|clotho style_prior/submit.sh enclap-repro   their evaluate.py on their test set: the gate
#   CHECKPOINT=audiocaps|clotho [SPLIT=val] style_prior/submit.sh enclap-decode   in the audio environment: the home
#     check, then plain decoding of the other dataset's test (or validation) set (any GPU)
#   style_prior/submit.sh enclap-lms                          the two style LMs in EnCLAP's layout (once)
#   CHECKPOINT=audiocaps|clotho style_prior/submit.sh enclap-tune     the grid on the other dataset's validation set
#   python -m style_prior.tune $ENCLAP_ROOT/<CHECKPOINT>/style_prior_<other>_val --output $ENCLAP_ROOT/<other>_tuned_enclap-base.json
#   SIZE=large with any of these: EnCLAP-large instead of base (folders <CHECKPOINT>-large, picks ..._enclap-large.json)
#   CHECKPOINT=audiocaps|clotho style_prior/submit.sh enclap-confirm  the picks on its test set, and the rule
#   CHECKPOINT=audiocaps|clotho [SPLIT=val] style_prior/submit.sh enclap-fense / enclap-aac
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
#   clotho-prepare:  BEATS_CKPT (the checkpoint the run's features were made with)
#                    VARIANTS ["first10 windows"]  CLOTHO_DIR [$PROJ/clotho, the downloaded files]
#                    CLOTHO_AUDIO_VAL, CLOTHO_AUDIO_TEST [$CLOTHO_DIR/validation, $CLOTHO_DIR/evaluation]
#   clotho-decode:   VARIANT (first10 or windows)  SPLIT [test; val decodes plain only]
#                    TARGETS ["clotho long"]  PRIORS [lm]  EOS_BIAS ["-1 -2 -3 -4"]
#   clotho-tune:     VARIANT  TARGETS [clotho]  PRIORS ["none lm"]  A ["0.3 0.6"]  B ["0.3 0.6 0.9 1.2"]
#                    PUSH ["0 -1 -2", the length push inside the fusion]  EOS_BIAS ["-1 -2 -3 -4"]
#   clotho-confirm:  VARIANT  TUNED [$STYLE_DIR/clotho_tuned_<VARIANT>.json, written by style_prior.tune]
#   clotho-fense:    VARIANT  SPLIT [test; val scores the validation results]
#   FENSE_DIR [$STYLE_DIR/fense, the two FENSE models: python -m style_prior.fense --download --models_dir ...]
#   clotho-aac:      VARIANT  SPLIT [test]  AAC_ENV [aacm, the environment with aac-metrics]
#                    TUNED [as clotho-confirm; on test, confirm.txt is made again with the new metrics]
#   retrieval-*:     CLOTHO_DIR, CLOTHO_DATA as above; CACHE_LIKE [$SCRATCH_RECAP/features_unfused]
#                    OUT_ROOT [$SCRATCH_RECAP/clotho_retrieval]; drcap: DRCAP_DIR [~/models/drcap_clap]
#                    FEATURES_DRCAP [$SCRATCH_RECAP/features_drcap, the training caches]
#   runs with retrieval: RETRIEVER, DATASTORE; CLOTHO_RETRIEVAL_ROOT [$SCRATCH_RECAP/clotho_retrieval];
#                    clotho-tune's grid becomes A ["0.3 0.6 0.9"] PUSH ["0 -1 -2 -3"] (16 hours);
#                    TUNED [$STYLE_DIR/clotho_tuned_<VARIANT>_kr-<RETRIEVER>.json]; the rule read by
#                    confirm is stage 3's (CONFIRM_ARGS ["--go 0.02 --stop 0.01 --fense_against length"])
#   clotho-trainset: BEATS_CKPT, CLOTHO_DIR as clotho-prepare; CLOTHO_AUDIO_TRAIN [$CLOTHO_DIR/development]
#                    VARIANTS [first10]  RUN_INPUTS_ROOT [$SCRATCH_RECAP/clotho_run] (folder <root>_<variant>)
#   clotho-train:    SEED  RECIPE_FROM [c_paper_k0_beats-medium_s2: the run whose settings.txt is the recipe]
#                    CLOTHO_RUN_INPUTS [$SCRATCH_RECAP/clotho_run_first10]
#                    CLOTHO_CACHES [none: needed when RECIPE_FROM was trained with retrieved captions]
#   retrieval-reverse-<laion|drcap>: CLOTHO_AUDIO_TRAIN, AC_DATA [data], TRAIN_CACHES_ROOT [$SCRATCH_RECAP/clotho_run]
#                    (-> <root>_<retriever>), AC_RETRIEVAL_ROOT [$SCRATCH_RECAP/audiocaps_retrieval] (-> <root>_<retriever>)
#   ac-*:            AC_FEAT_DIR [$SCRATCH_RECAP/features_beats_full: AudioCaps features, every val and test clip]
#                    AC_DATA [data: the folder of AudioCaps' val.csv (495 clips) and test.csv (975)]
#                    ac-tune's grid: TARGETS [all] PRIORS ["none lm"] (lm is the clotho LM) A ["0.3 0.6 0.9"]
#                    B ["0.3 0.6 0.9 1.2"] PUSH ["2 1 0 -1 -2 -3"] EOS_BIAS ["2 1 -1 -2 -3 -4"]
#                    TUNED [$STYLE_DIR/audiocaps_tuned_<variant>.json]; the rule is stage 2's (CONFIRM_ARGS)
#                    runs with retrieval: RETRIEVER, DATASTORE (ac: the target, tuned and confirmed; clotho:
#                    the source, ac-decode only); the grid as above, 16 hours; TUNED [..._kr-<RETRIEVER>.json];
#                    the rule is stage 3's (--go 0.02 --stop 0.01 --fense_against length)
#   enclap-*:        ENCLAP_ROOT [$SCRATCH_RECAP/enclap: code/, checkpoints/, clap/]  FEATURES [$ENCLAP_ROOT/features]
#                    AUDIO_DIR, AC_DATA [data], CLOTHO_DIR, CLOTHO_DATA as above  ENCLAP_ENV [enclap]
#                    enclap-repro: CHECKPOINT (audiocaps or clotho); results in $ENCLAP_ROOT/<CHECKPOINT>/repro/
#                    enclap-decode: CHECKPOINT, SPLIT [test]; results in
#                    $ENCLAP_ROOT/<CHECKPOINT>/style_prior_<other dataset>[_val]/ (OUT_TAG as for the clotho jobs)
#                    enclap-lms: LM_ROOT [$ENCLAP_ROOT/lms]  LM_EPOCHS [3]
#                    enclap-tune: the target LM is the other dataset's, the prior LM the checkpoint's own;
#                    A_GRID ["0.3 0.6 0.9"] B_GRID ["0.3 0.6 0.9 1.2"] PUSH_GRID ["2 1 0 -1 -2 -3"]
#                    EOS_BIAS ["2 1 -1 -2 -3 -4"] (given only to widen once where a pick sits on an edge)
#                    enclap-confirm: TUNED [$ENCLAP_ROOT/<other dataset>_tuned_enclap-<SIZE>.json]; the rule is
#                    stage 2's (--go 0.03 --stop 0.015 --fense_against plain)
#   OUT_TAG [none]: any clotho or ac job writes to <results folder>_<OUT_TAG> instead, for a second copy of a run
#   CLOTHO_DATA [$SCRATCH_RECAP/clotho]  CLOTHO_FEAT_ROOT [$SCRATCH_RECAP/features_beats_clotho]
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
  clotho-prepare  Clotho's caption files in the project's form, and BEATs features of
            its validation and evaluation clips (VARIANTS), checked against the
            features RUN was trained on. Needs BEATS_CKPT. Run once.
  clotho-lm       the language model trained on Clotho's development captions, and how
            well it fits the Clotho references. Run once, after lms.
  clotho-decode   decode RUN on Clotho with the features of VARIANT. SPLIT=val: plain
            decoding of the validation clips. Default: the grid on the evaluation
            clips. Results go to <run>/style_prior_clotho_<VARIANT>[_val]/.
  clotho-tune     the tuning grid on Clotho's validation clips: the weights, with and
            without a prior, with and without a length push, and the length control.
            Results go to <run>/style_prior_clotho_<VARIANT>_val/. Once per run; then
            pick with: python -m style_prior.tune <those folders> --output <TUNED>
  clotho-confirm  decode the picked settings (TUNED) on the evaluation clips and read
            them against plain decoding and the tuned length control, with intervals,
            for CIDEr and FENSE. Once per run, after the pick.
  clotho-fense    FENSE of everything decoded in <run>/style_prior_clotho_<VARIANT>/
            (SPLIT=val: in ..._val/). Decodes nothing.
  clotho-aac      on CPU: METEOR, SPICE, SPIDEr, SPIDEr-FL and the reference FENSE from
            aac-metrics for everything decoded there, set against the project's own
            CIDEr and FENSE (aac.txt), and confirm.txt again. Decodes nothing.
  retrieval-laion LAION-CLAP as run here must give the caches the runs were trained with;
            then its caches for Clotho validation and evaluation. No RUN. Once.
  retrieval-drcap DRCap's CLAP must retrieve as its training log says; then the training
            caches for the new captioners (FEATURES_DRCAP) and its Clotho caches. No RUN. Once.
  clotho-trainset BEATs features of Clotho's development clips (and validation and evaluation,
            if not there yet), checked against the features RUN was trained on, then the folder
            a captioner trained on Clotho reads. Needs BEATS_CKPT. Once.
  clotho-train    train a captioner on Clotho with the K0 recipe (RECIPE_FROM's settings.txt),
            by the main project's training job. Needs SEED; no RUN.
  ac-tune         the tuning grid on AudioCaps validation for a run trained on Clotho; results
            in <run>/style_prior_audiocaps_val/. Then pick with style_prior.tune.
  ac-confirm      the picks (TUNED) on AudioCaps test, read against plain decoding and the
            tuned length control, with intervals, for CIDEr and FENSE.
  ac-fense        FENSE of what is decoded there (SPLIT=val: the validation results).
  ac-aac          on CPU: aac-metrics for what is decoded there, and confirm.txt again.
  ac-decode       a run with retrieval, DATASTORE=clotho: plain decoding on AudioCaps test (stage 4's arm C).
  retrieval-reverse-drcap / retrieval-reverse-laion   the caches for stage 4's runs with retrieval:
            Clotho training caches and AudioCaps caches. No RUN. Needs that retriever's check passed.
  enclap-features EnCLAP's inputs (EnCodec codes, CLAP embeddings, its own preprocessing) for AudioCaps
            validation and test and Clotho validation and evaluation. No RUN. Once; continues if cut off.
  enclap-repro    CHECKPOINT=audiocaps|clotho: their evaluate.py, unchanged, on their own test set, and the
            gate (CIDEr within 0.03 of the published number). No RUN. After enclap-features.
  enclap-decode   CHECKPOINT=audiocaps|clotho [SPLIT=val]: in the audio environment, their test set decoded
            here must give their captions (the home check); then plain decoding of the other dataset.
            Needs the passed gate. No RUN.
  enclap-lms      their training captions, and one style LM per dataset in EnCLAP's layout (BART-base's
            decoder). No RUN. Once.
  enclap-tune     CHECKPOINT: the plan's grid on the other dataset's validation set (the target LM is the
            other dataset's, the prior LM the checkpoint's own). Then pick with style_prior.tune.
  enclap-confirm  CHECKPOINT: the picks (TUNED) on the other dataset's test set, FENSE, and the rule.
  enclap-fense / enclap-aac   CHECKPOINT [SPLIT=val]: FENSE, or aac-metrics on CPU, of what is decoded there.
USAGE
}

job=${1:-}
[ -n "$job" ] || { usage; exit 1; }
shift
[ "$job" = list ] && { usage; exit 0; }
case $job in
    lms) time=01:00:00 ;;
    decode) time=06:00:00 ;;
    clotho-prepare) time=01:00:00 ;;
    clotho-lm) time=00:30:00 ;;
    clotho-decode) time=04:00:00 ;;
    # From the seconds per clip the decode jobs logged (0.23 plain, about 0.3 with one language
    # model, 0.4 to 0.6 with two and longer captions): the default grid is about 5 hours, a
    # confirming run about 40 minutes, FENSE about 5. A job that is cut off continues when
    # submitted again; another limit can be given after the job name (--time=...).
    clotho-tune) time=07:00:00 ;;
    clotho-confirm) time=01:30:00 ;;
    clotho-fense) time=00:30:00 ;;
    # SPICE parses every caption and reference again for each setting: a few minutes each.
    clotho-aac) time=03:00:00 ;;
    # Encoding 43,000 AudioCaps clips and 2,090 Clotho clips, and 62,000 captions: under an hour.
    retrieval-laion|retrieval-drcap) time=03:00:00 ;;
    # Stage 4. Encoding 3,839 development clips: minutes. A K0 run on AudioCaps took about an hour
    # on H200 (1,338 steps an epoch); Clotho has about 600. The grid: 96 fusion settings and 6
    # length points on 495 clips, about 3 minutes each. Confirming: about a dozen settings on 975.
    clotho-trainset) time=02:00:00 ;;
    clotho-train) time=03:00:00 ;;
    ac-tune) time=10:00:00 ;;
    ac-confirm|ac-aac) time=03:00:00 ;;
    ac-fense) time=00:45:00 ;;
    ac-decode) time=01:00:00 ;;
    # Encoding 5,929 Clotho and 1,470 AudioCaps clips and 62,000 captions: under an hour.
    retrieval-reverse-laion|retrieval-reverse-drcap) time=03:00:00 ;;
    # About 3,560 clips, one at a time, EnCodec and CLAP on an A100: well under an hour.
    enclap-features) time=02:00:00 ;;
    # About 1,000 clips decoded one at a time with 4 beams, then METEOR and SPICE: under half an hour.
    enclap-repro) time=01:00:00 ;;
    # The home check (about 1,000 clips) and one set of the other dataset, plain: about 10 minutes.
    enclap-decode) time=01:00:00 ;;
    # Two BART-base decoders on 47,000 and 18,000 captions, 3 epochs: well under an hour.
    enclap-lms) time=02:00:00 ;;
    # The grid: 96 fusion settings, the mask and 6 length points, at about 0.1 to 0.3 s a clip:
    # about 3 hours on 495 AudioCaps clips, 7 on 1,045 Clotho clips. A job cut off continues.
    enclap-tune) time=16:00:00 ;;
    enclap-confirm|enclap-aac) time=03:00:00 ;;
    enclap-fense) time=00:45:00 ;;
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
if [[ $job == enclap-* ]]; then
    # No run: EnCLAP's released checkpoints. features and repro run in their environment (torch 1.13,
    # A100 or V100 only); everything else in ours.
    unset RUN RUN_DIR DATASET DATASET_FEAT_DIR HOME_CHECK DECODE_OUT BY_STYLE AAC_ENV DATASET_CACHE_DIR DATASTORE
    case $job in
        enclap-features|enclap-repro)
            unset TUNED CONFIRM_ARGS
            case $GPU in
                a100*|v100*) ;;
                *) echo "EnCLAP's environment has torch 1.13, which has no kernels for $GPU cards: RECAP_GPU=a100" >&2; exit 1 ;;
            esac ;;
    esac
    export SCRATCH_RECAP ENCLAP_ROOT=${ENCLAP_ROOT:-$SCRATCH_RECAP/enclap}
    export FEATURES=${FEATURES:-$ENCLAP_ROOT/features} LM_ROOT=${LM_ROOT:-$ENCLAP_ROOT/lms}
    stage=enclap script=style_prior/phoenix_enclap.sbatch
    SHOWN="STAGE|SCRATCH_RECAP|ENCLAP_ROOT|FEATURES|CHECKPOINT|ENCLAP_ENV|AUDIO_DIR|AC_DATA|CLOTHO_DIR|CLOTHO_DATA"
    # EnCLAP-base or -large. Base keeps the folders it was first decoded into; large gets <checkpoint>-large.
    SIZE=${SIZE:-base}
    case $SIZE in base|large) ;; *) echo "SIZE is base or large (got $SIZE)" >&2; exit 1 ;; esac
    run_name=${CHECKPOINT:-}; [ "$SIZE" = base ] || run_name=${CHECKPOINT:-}-$SIZE
    case $job in
        enclap-features)
            [ -z "${CHECKPOINT:-}" ] || { echo "enclap-features makes the inputs of both checkpoints: CHECKPOINT does not apply" >&2; exit 1; }
            unset CHECKPOINT; export STAGE=features ;;
        enclap-repro)
            case ${CHECKPOINT:-} in audiocaps|clotho) ;; *) echo "set CHECKPOINT to audiocaps or clotho (got '${CHECKPOINT:-}')" >&2; exit 1 ;; esac
            export CHECKPOINT SIZE STAGE=repro; SHOWN+="|SIZE" ;;
        enclap-lms)
            [ -z "${CHECKPOINT:-}" ] || { echo "enclap-lms trains the LMs of both datasets: CHECKPOINT does not apply" >&2; exit 1; }
            unset CHECKPOINT; export STAGE=lms LM_EPOCHS=${LM_EPOCHS:-3}
            SHOWN+="|LM_ROOT|LM_EPOCHS|CONDA_ENV" ;;
        *)
            case ${CHECKPOINT:-} in audiocaps|clotho) ;; *) echo "set CHECKPOINT to audiocaps or clotho (got '${CHECKPOINT:-}')" >&2; exit 1 ;; esac
            case ${OUT_TAG:-} in
                *[!A-Za-z0-9_-]*) echo "OUT_TAG takes letters, digits, _ and - (got $OUT_TAG)" >&2; exit 1 ;;
            esac
            # The style wanted is the other dataset's; the prior is the LM of the checkpoint's own captions.
            if [ "$CHECKPOINT" = audiocaps ]; then
                DATASET=clotho data=${CLOTHO_DATA:-$SCRATCH_RECAP/clotho}
            else
                DATASET=audiocaps data=${AC_DATA:-data}
            fi
            unset TARGETS PRIORS A B PUSH
            case $job in
                enclap-tune) SPLIT=val ;;
                enclap-confirm) SPLIT=test ;;
                enclap-decode|enclap-fense|enclap-aac) SPLIT=${SPLIT:-test} ;;
            esac
            case $SPLIT in
                test) EVAL_SETS="evaluation:$data/test.csv:test" val='' ;;
                val) EVAL_SETS="validation:$data/val.csv:val" val=_val ;;
                *) echo "SPLIT is val or test (got $SPLIT)" >&2; exit 1 ;;
            esac
            export CHECKPOINT DATASET EVAL_SETS PRIOR_LM=$CHECKPOINT
            export SIZE DECODE_OUT=$ENCLAP_ROOT/$run_name/style_prior_$DATASET$val${OUT_TAG:+_$OUT_TAG}
            tuned_default=$ENCLAP_ROOT/${DATASET}_tuned_enclap-$SIZE.json
            # The rule of the plan (stage 2's bars, FENSE against plain decoding), fixed before any of this ran.
            export CONFIRM_ARGS="--go 0.03 --stop 0.015 --fense_against plain"
            SHOWN+="|DATASET|EVAL_SETS|DECODE_OUT|CONDA_ENV|LM_ROOT|PRIOR_LM"
            SHOWN+="|SIZE"
            f=$ENCLAP_ROOT/$run_name/repro/gate.json
            [ -f "$f" ] || [ "${DRY_RUN:-0}" = 1 ] || {
                echo "no $f: run CHECKPOINT=$CHECKPOINT SIZE=$SIZE style_prior/submit.sh enclap-repro first" >&2; exit 1; }
            case $job in
                enclap-decode)
                    export STAGE=decode; unset TUNED EOS_BIAS ;;
                enclap-tune)        # the plan's grid, both ways, as stage 4's
                    # A, B, PUSH and EOS_BIAS can be given, to widen the grid once where a pick sits on an edge.
                    export STAGE=decode TARGETS=$DATASET PRIORS="none lm" A="${A_GRID:-0.3 0.6 0.9}" \
                           B="${B_GRID:-0.3 0.6 0.9 1.2}" PUSH="${PUSH_GRID:-2 1 0 -1 -2 -3}" \
                           EOS_BIAS="${EOS_BIAS-2 1 -1 -2 -3 -4}" ALPHA=${ALPHA:-0.1}
                    unset TUNED
                    for name in $DATASET $CHECKPOINT; do
                        # With AFTER (the LM job), the job itself checks for them when it starts.
                        [ -f "$LM_ROOT/$name/style_lm.json" ] || [ "${DRY_RUN:-0}" = 1 ] || [ -n "${AFTER:-}" ] || {
                            echo "no $LM_ROOT/$name: run style_prior/submit.sh enclap-lms first (or give AFTER=<its job id>)" >&2; exit 1; }
                    done
                    SHOWN+="|TARGETS|PRIORS|A|B|PUSH|EOS_BIAS|ALPHA" ;;
                enclap-confirm)
                    export STAGE=confirm TUNED=${TUNED:-$tuned_default} EOS_BIAS=${EOS_BIAS-2 1 -1 -2 -3 -4} \
                           ALPHA=${ALPHA:-0.1} BY_STYLE=1 FENSE_DIR=${FENSE_DIR:-${STYLE_DIR:-$SCRATCH_RECAP/style_prior}/fense}
                    [ -f "$TUNED" ] || [ "${DRY_RUN:-0}" = 1 ] || {
                        echo "no $TUNED: pick the settings first (python -m style_prior.tune ${DECODE_OUT}_val --output $TUNED)" >&2; exit 1; }
                    SHOWN+="|TUNED|EOS_BIAS|ALPHA|FENSE_DIR|CONFIRM_ARGS" ;;
                enclap-fense)
                    export STAGE=fense FENSE_DIR=${FENSE_DIR:-${STYLE_DIR:-$SCRATCH_RECAP/style_prior}/fense}
                    unset TUNED EOS_BIAS
                    SHOWN+="|FENSE_DIR" ;;
                enclap-aac)
                    stage=aac script=style_prior/phoenix_aac.sbatch
                    export AAC_ENV=${AAC_ENV:-aacm}
                    unset EOS_BIAS
                    if [ "$SPLIT" = test ]; then export TUNED=${TUNED:-$tuned_default}; else unset TUNED; fi
                    SHOWN+="|AAC_ENV|TUNED|CONFIRM_ARGS" ;;
            esac
            if [ "$job" = enclap-fense ] || [ "$job" = enclap-aac ]; then
                [ -d "$DECODE_OUT" ] || [ "${DRY_RUN:-0}" = 1 ] || { echo "no $DECODE_OUT: nothing is decoded there yet" >&2; exit 1; }
            fi ;;
    esac
elif [[ $job == retrieval-* ]]; then
    # No run: the caches belong to a retriever, and every run of its family uses them.
    unset RUN RUN_DIR DATASET DATASET_FEAT_DIR HOME_CHECK DECODE_OUT BY_STYLE TUNED AAC_ENV DATASET_CACHE_DIR DATASTORE CONFIRM_ARGS
    export STAGE=${job#retrieval-} SCRATCH_RECAP
    stage=retrieval script=style_prior/phoenix_retrieval.sbatch
    SHOWN="STAGE|SCRATCH_RECAP|CLOTHO_DIR|CLOTHO_DATA|CACHE_LIKE|OUT_ROOT|FEATURES_DRCAP|DRCAP_DIR|AUDIO_DIR|AC_DATA|TRAIN_CACHES_ROOT|AC_RETRIEVAL_ROOT"
elif [ "$job" = clotho-train ]; then
    # A new run, trained by the main project's training job with the K0 recipe of an AudioCaps run.
    # Every setting that shapes training is set here, from that run's settings.txt or the job's
    # defaults, so nothing left in the shell can change it (style_prior/clotho_run.py, recipe).
    [[ ${SEED:-} =~ ^[0-9]+$ ]] || { echo "set SEED to a whole number (got '${SEED:-}')" >&2; exit 1; }
    unset RUN RUN_DIR DATASET DATASET_FEAT_DIR HOME_CHECK DECODE_OUT BY_STYLE TUNED AAC_ENV DATASET_CACHE_DIR DATASTORE CONFIRM_ARGS ENCODER_NAME
    RECIPE_FROM=${RECIPE_FROM:-c_paper_k0_beats-medium_s2}
    case $RECIPE_FROM in */*) ;; *) RECIPE_FROM=$RUNS_DIR/$RECIPE_FROM ;; esac
    CLOTHO_RUN_INPUTS=${CLOTHO_RUN_INPUTS:-$SCRATCH_RECAP/clotho_run_first10}
    CACHE_ARGS=()
    [ -z "${CLOTHO_CACHES:-}" ] || CACHE_ARGS=(--caches "$CLOTHO_CACHES")
    recipe=$(python3 -m style_prior.clotho_run recipe --from "$RECIPE_FROM" --inputs "$CLOTHO_RUN_INPUTS" \
             --seed "$SEED" --runs_dir "$RUNS_DIR" "${CACHE_ARGS[@]}") || exit 1
    eval "$recipe"
    for split in train val test; do
        for f in "$CLOTHO_RUN_INPUTS/$split.csv" "$CLOTHO_RUN_INPUTS/audiocaps_$split.hdf5" "$CLOTHO_RUN_INPUTS/empty_$split.json"; do
            [ -f "$f" ] || { echo "no $f: run style_prior/submit.sh clotho-trainset first" >&2; exit 1; }
        done
    done
    export RECAP_COMMIT=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
    stage=train script=scripts/phoenix_train.sbatch
    SHOWN="RUN_NAME|RUNS_DIR|K|CACHE_K|CACHE_VARIANT|DATA_DIR|FEAT_DIR|CACHE_DIR|EPOCHS|BATCH|LR|PROMPT_DROPOUT|PATIENCE|SEED|ENCODER_NAME|DECODER_NAME|XATTN|TRAIN_DECODER|ARCH|KEEP|LABELS|ZERO_AUDIO|EVAL_SETS|SKIP_SPICE"
    export SKIP_SPICE=${SKIP_SPICE:-0}
    echo "recipe from: $RECIPE_FROM"
    echo "the run's settings.txt will read:"
    python3 -m style_prior.clotho_run recipe --from "$RECIPE_FROM" --inputs "$CLOTHO_RUN_INPUTS" --seed "$SEED" \
        "${CACHE_ARGS[@]}" --settings | sed 's/^/  /'
else
: "${RUN:?set RUN to a finished run: its folder name under $RUNS_DIR, or a path}"
case $RUN in */*) RUN_DIR=${RUN%/} ;; *) RUN_DIR=$RUNS_DIR/$RUN ;; esac
for f in model.safetensors config.json settings.txt; do
    [ -f "$RUN_DIR/$f" ] || { echo "$RUN_DIR has no $f: not a finished run" >&2; exit 1; }
done
# K: how many retrieved captions the run was trained with (settings.txt: KEY=VALUE, one or several to
# a line). Every training job writes it; without it, 0. decode.py then still refuses a checkpoint
# trained with retrieved captions.
RUN_K=$(tr ' ' '\n' < "$RUN_DIR/settings.txt" | sed -n 's/^K=//p' | tail -1)
RUN_K=${RUN_K:-0}
[[ $RUN_K =~ ^[0-9]+$ ]] || { echo "$RUN_DIR/settings.txt says K=$RUN_K" >&2; exit 1; }

NUMBER='^([0-9]+\.?[0-9]*|\.[0-9]+)$'
check_numbers() {  # check_numbers <name> <pattern> <values...>
    local name=$1 pattern=$2 v; shift 2
    for v in "$@"; do
        [[ $v =~ $pattern ]] || { echo "$name must be numbers (got $v)" >&2; exit 1; }
    done
}
stage=$job
script=style_prior/phoenix_style_prior.sbatch
plain_only=0
SHOWN="STAGE|RUN_DIR|STYLE_DIR|EVAL_SETS|DECODE_FEAT_DIR|DECODE_CACHE_DIR|DECODE_LABELS_DIR|DECODE_TRAIN_CSV"
export CLOTHO_DATA=${CLOTHO_DATA:-$SCRATCH_RECAP/clotho}
export CLOTHO_FEAT_ROOT=${CLOTHO_FEAT_ROOT:-$SCRATCH_RECAP/features_beats_clotho}
case $job in
    clotho-prepare)
        stage=prepare script=style_prior/phoenix_clotho.sbatch
        : "${BEATS_CKPT:?set BEATS_CKPT to the BEATs checkpoint that made the features of the run}"
        [ -f "$BEATS_CKPT" ] || [ "${DRY_RUN:-0}" = 1 ] || { echo "BEATS_CKPT=$BEATS_CKPT not found" >&2; exit 1; }
        export BEATS_CKPT VARIANTS="${VARIANTS:-first10 windows}" SPLITS="val test"
        for variant in $VARIANTS; do
            case $variant in first10|windows) ;; *) echo "VARIANTS are first10 and windows (got $variant)" >&2; exit 1 ;; esac
        done
        SHOWN="STAGE|RUN_DIR|CLOTHO_DIR|CLOTHO_DATA|CLOTHO_FEAT_ROOT|BEATS_CKPT|VARIANTS|AUDIO_DIR" ;;
    clotho-trainset)
        stage=prepare script=style_prior/phoenix_clotho.sbatch
        : "${BEATS_CKPT:?set BEATS_CKPT to the BEATs checkpoint that made the features of the run}"
        [ -f "$BEATS_CKPT" ] || [ "${DRY_RUN:-0}" = 1 ] || { echo "BEATS_CKPT=$BEATS_CKPT not found" >&2; exit 1; }
        export BEATS_CKPT VARIANTS="${VARIANTS:-first10}" SPLITS="train val test" \
               RUN_INPUTS_ROOT=${RUN_INPUTS_ROOT:-$SCRATCH_RECAP/clotho_run}
        for variant in $VARIANTS; do
            case $variant in first10|windows) ;; *) echo "VARIANTS are first10 and windows (got $variant)" >&2; exit 1 ;; esac
        done
        SHOWN="STAGE|RUN_DIR|CLOTHO_DIR|CLOTHO_DATA|CLOTHO_FEAT_ROOT|BEATS_CKPT|VARIANTS|SPLITS|RUN_INPUTS_ROOT|CLOTHO_AUDIO_TRAIN|AUDIO_DIR" ;;
    ac-tune|ac-confirm|ac-fense|ac-aac|ac-decode)
        # A captioner trained on Clotho (clotho-train), decoded on AudioCaps.
        stage=decode
        run_feat=$(tr ' ' '\n' < "$RUN_DIR/settings.txt" | sed -n 's/^FEAT_DIR=//p' | tail -1)
        run_data=$(tr ' ' '\n' < "$RUN_DIR/settings.txt" | sed -n 's/^DATA_DIR=//p' | tail -1)
        [ -f "$run_feat/dataset.txt" ] && [ "$(awk '{print $1; exit}' "$run_feat/dataset.txt")" = clotho ] || {
            echo "$RUN_DIR was not trained on Clotho ($run_feat/dataset.txt does not say clotho): the ac-* jobs decode captioners trained on Clotho" >&2; exit 1; }
        ac_variant=$(tr ' ' '\n' < "$run_feat/dataset.txt" | sed -n 's/^variant=//p' | head -1)
        export DATASET=audiocaps DATASET_FEAT_DIR=${AC_FEAT_DIR:-$SCRATCH_RECAP/features_beats_full}
        export HOME_CHECK=val:$run_data/val.csv:val PRIOR_LM=clotho
        ds=''
        unset DATASET_CACHE_DIR
        if [ "$RUN_K" -gt 0 ]; then
            case ${RETRIEVER:-} in laion|drcap) ;; *) echo "$RUN_DIR was trained with K=$RUN_K retrieved captions: set RETRIEVER to laion or drcap (the one it was trained with)" >&2; exit 1 ;; esac
            case ${DATASTORE:-} in ac|clotho) ;; *) echo "$RUN_DIR was trained with K=$RUN_K retrieved captions: set DATASTORE to ac (the target) or clotho (the source)" >&2; exit 1 ;; esac
            export DATASTORE DATASET_CACHE_DIR=${AC_RETRIEVAL_ROOT:-$SCRATCH_RECAP/audiocaps_retrieval}_$RETRIEVER
            ds=_ds-$DATASTORE
            # Stage 3's rule, copied unchanged into stage 4's plan: +0.02 to stack, under +0.01 redundant,
            # and FENSE must not fall against the tuned length control.
            export CONFIRM_ARGS="--go 0.02 --stop 0.01 --fense_against length"
            if [ "$DATASTORE" = clotho ]; then
                case $job in ac-decode|ac-aac|ac-fense) ;; *) echo "DATASTORE=clotho is decoded plain only (ac-decode); tuning and confirming use DATASTORE=ac" >&2; exit 1 ;; esac
            elif [ "$job" = ac-decode ]; then
                echo "ac-decode is stage 4's arm C (DATASTORE=clotho); with DATASTORE=ac use ac-tune and ac-confirm" >&2; exit 1
            fi
        else
            [ -z "${RETRIEVER:-}${DATASTORE:-}" ] || { echo "$RUN_DIR was trained without retrieval: RETRIEVER and DATASTORE do not apply" >&2; exit 1; }
            [ "$job" != ac-decode ] || { echo "ac-decode is for runs with retrieval (arm C)" >&2; exit 1; }
            unset DATASTORE
            # Stage 2's rule, fixed in stage 4's plan before any of these runs existed.
            export CONFIRM_ARGS="--go 0.03 --stop 0.015 --fense_against plain"
        fi
        case ${OUT_TAG:-} in
            *[!A-Za-z0-9_-]*) echo "OUT_TAG takes letters, digits, _ and - (got $OUT_TAG)" >&2; exit 1 ;;
        esac
        tag=${OUT_TAG:+_$OUT_TAG}
        AC_DATA=${AC_DATA:-data}
        on_val() { export EVAL_SETS="validation:$AC_DATA/val.csv:val" DECODE_OUT=$RUN_DIR/style_prior_audiocaps${ds}_val$tag; }
        on_test() { export EVAL_SETS="evaluation:$AC_DATA/test.csv:test" DECODE_OUT=$RUN_DIR/style_prior_audiocaps$ds$tag; }
        tuned_default=${STYLE_DIR:-$SCRATCH_RECAP/style_prior}/audiocaps_tuned_${ac_variant:-first10}${RETRIEVER:+_kr-$RETRIEVER}.json
        unset BY_STYLE
        case $job in
            ac-tune)        # stage 4's grid, fixed in its plan: the push and the length control both ways
                SPLIT=val; on_val
                TARGETS=${TARGETS:-all} PRIORS=${PRIORS:-none lm} A=${A:-0.3 0.6 0.9} B=${B:-0.3 0.6 0.9 1.2}
                PUSH=${PUSH-2 1 0 -1 -2 -3} EOS_BIAS=${EOS_BIAS-2 1 -1 -2 -3 -4}
                # Longer prompts with retrieval: stage 3's grids took about twice as long per setting.
                if [ "$RUN_K" -gt 0 ]; then [[ " $* " == *" --time"* ]] || time=16:00:00; fi ;;
            ac-decode)      # stage 4's arm C: retrieval from the source captions, plain decoding only
                SPLIT=test; on_test; export BY_STYLE=1
                TARGETS='' PRIORS='' EOS_BIAS='' plain_only=1 ;;
            ac-confirm)
                stage=confirm SPLIT=test; on_test; export BY_STYLE=1
                export TUNED=${TUNED:-$tuned_default}
                [ -f "$TUNED" ] || [ "${DRY_RUN:-0}" = 1 ] || {
                    echo "no $TUNED: pick the settings first (python -m style_prior.tune <validation results of every run> --output $TUNED)" >&2; exit 1; }
                EOS_BIAS=${EOS_BIAS-2 1 -1 -2 -3 -4} ;;
            ac-fense)
                stage=fense SPLIT=${SPLIT:-test}
                case $SPLIT in val) on_val ;; test) on_test ;; *) echo "SPLIT is val or test (got $SPLIT)" >&2; exit 1 ;; esac ;;
            ac-aac)
                stage=aac script=style_prior/phoenix_aac.sbatch SPLIT=${SPLIT:-test}
                case $SPLIT in
                    val) on_val; unset TUNED
                         [[ " $* " == *" --time"* ]] || echo "note: a validation folder holds about 100 settings; SPICE needs minutes each, so give --time=10:00:00" ;;
                    test) on_test
                          if [ "${DATASTORE:-}" = clotho ]; then unset TUNED; else export TUNED=${TUNED:-$tuned_default}; fi ;;
                    *) echo "SPLIT is val or test (got $SPLIT)" >&2; exit 1 ;;
                esac
                export AAC_ENV=${AAC_ENV:-aacm} ;;
        esac
        for f in "$AC_DATA/$SPLIT.csv" "$DATASET_FEAT_DIR/audiocaps_$SPLIT.hdf5" "$run_data/val.csv"; do
            [ -f "$f" ] || [ "${DRY_RUN:-0}" = 1 ] || { echo "no $f" >&2; exit 1; }
        done
        if [ -n "${DATASET_CACHE_DIR:-}" ]; then
            f=$DATASET_CACHE_DIR/retrieved_top4_ds-${DATASTORE}_$SPLIT.json
            [ -f "$f" ] || [ "${DRY_RUN:-0}" = 1 ] || { echo "no $f: run style_prior/submit.sh retrieval-reverse-$RETRIEVER first" >&2; exit 1; }
            SHOWN+="|DATASET_CACHE_DIR|DATASTORE"
        fi
        SHOWN+="|DATASET|DATASET_FEAT_DIR|HOME_CHECK|DECODE_OUT|BY_STYLE|CONFIRM_ARGS"
        [ "$stage" != aac ] || SHOWN+="|AAC_ENV|TUNED"
        if [ "$stage" = confirm ] || [ "$stage" = fense ]; then
            export FENSE_DIR=${FENSE_DIR:-${STYLE_DIR:-$SCRATCH_RECAP/style_prior}/fense}
            SHOWN+="|FENSE_DIR|TUNED"
        fi
        if [ "$stage" = fense ] || [ "$stage" = aac ]; then
            [ -d "$DECODE_OUT" ] || [ "${DRY_RUN:-0}" = 1 ] || {
                echo "no $DECODE_OUT: nothing is decoded there yet" >&2; exit 1; }
        fi ;;
    clotho-lm)
        stage=lm script=style_prior/phoenix_clotho.sbatch
        export BASE_LM=${BASE_LM:-gpt2} LM_EPOCHS=${LM_EPOCHS:-3}
        [[ $LM_EPOCHS =~ ^[1-9][0-9]*$ ]] || { echo "LM_EPOCHS must be a whole number of 1 or more (got $LM_EPOCHS)" >&2; exit 1; }
        SHOWN="STAGE|RUN_DIR|STYLE_DIR|CLOTHO_DIR|CLOTHO_DATA|BASE_LM|LM_EPOCHS" ;;
    clotho-decode|clotho-tune|clotho-confirm|clotho-fense|clotho-aac)
        stage=decode
        VARIANT=${VARIANT:?set VARIANT to first10 or windows: the features to decode}
        case $VARIANT in first10|windows) ;; *) echo "VARIANT is first10 or windows (got $VARIANT)" >&2; exit 1 ;; esac
        export DATASET=clotho DATASET_FEAT_DIR=${CLOTHO_FEAT_ROOT}_$VARIANT
        export HOME_CHECK=${HOME_CHECK:-val:data/paper_split/val.csv:val}
        # A run with retrieved captions: its retriever's caches, one datastore per results folder.
        ds=''
        unset DATASET_CACHE_DIR CONFIRM_ARGS
        if [ "$RUN_K" -gt 0 ]; then
            case ${RETRIEVER:-} in laion|drcap) ;; *) echo "$RUN_DIR was trained with K=$RUN_K retrieved captions: set RETRIEVER to laion or drcap (the one it was trained with)" >&2; exit 1 ;; esac
            case ${DATASTORE:-} in clotho|ac) ;; *) echo "$RUN_DIR was trained with K=$RUN_K retrieved captions: set DATASTORE to clotho or ac" >&2; exit 1 ;; esac
            export DATASTORE DATASET_CACHE_DIR=${CLOTHO_RETRIEVAL_ROOT:-$SCRATCH_RECAP/clotho_retrieval}_$RETRIEVER
            ds=_ds-$DATASTORE
            # Stage 3's rule (fixed before any of these runs was decoded on Clotho): +0.02 to go on, under
            # +0.01 to stop, and FENSE must not fall against the tuned length control.
            export CONFIRM_ARGS="--go 0.02 --stop 0.01 --fense_against length"
            if [ "$DATASTORE" = ac ]; then
                case $job in clotho-tune|clotho-confirm) echo "DATASTORE=ac is decoded plain only (clotho-decode); tuning and confirming use DATASTORE=clotho" >&2; exit 1 ;; esac
            fi
        elif [ -n "${RETRIEVER:-}${DATASTORE:-}" ]; then
            echo "$RUN_DIR was trained without retrieval: RETRIEVER and DATASTORE do not apply" >&2; exit 1
        else
            unset DATASTORE
        fi
        # OUT_TAG: a second results folder for the same run, e.g. a copy run on another GPU type
        # (OUT_TAG=a100 -> style_prior_clotho_<VARIANT>_a100). Two jobs must never share a folder.
        case ${OUT_TAG:-} in
            *[!A-Za-z0-9_-]*) echo "OUT_TAG takes letters, digits, _ and - (got $OUT_TAG)" >&2; exit 1 ;;
        esac
        tag=${OUT_TAG:+_$OUT_TAG}
        on_val() { export EVAL_SETS="validation:$CLOTHO_DATA/val.csv:val" DECODE_OUT=$RUN_DIR/style_prior_clotho_${VARIANT}${ds}_val$tag; }
        on_test() { export EVAL_SETS="evaluation:$CLOTHO_DATA/test.csv:test" DECODE_OUT=$RUN_DIR/style_prior_clotho_$VARIANT$ds$tag; }
        tuned_default=${STYLE_DIR:-$SCRATCH_RECAP/style_prior}/clotho_tuned_$VARIANT${RETRIEVER:+_kr-$RETRIEVER}.json
        unset BY_STYLE
        case $job in
            clotho-tune)    # the grid the setting is picked from, on validation
                SPLIT=val; on_val
                if [ "$RUN_K" -gt 0 ]; then     # stage 3's grid, fixed in its plan (64 settings)
                    TARGETS=${TARGETS:-clotho} PRIORS=${PRIORS:-none lm} A=${A:-0.3 0.6 0.9} B=${B:-0.3 0.6 0.9 1.2}
                    PUSH=${PUSH-0 -1 -2 -3} EOS_BIAS=${EOS_BIAS--1 -2 -3 -4}
                    [[ " $* " == *" --time"* ]] || time=16:00:00
                else
                    TARGETS=${TARGETS:-clotho} PRIORS=${PRIORS:-none lm} A=${A:-0.3 0.6} B=${B:-0.3 0.6 0.9 1.2}
                    PUSH=${PUSH-0 -1 -2} EOS_BIAS=${EOS_BIAS--1 -2 -3 -4}
                fi ;;
            clotho-confirm) # the picks, on evaluation
                stage=confirm SPLIT=test; on_test; export BY_STYLE=1
                # A run with retrieval has nothing decoded on evaluation yet (stage 2's runs had plain decoding
                # and the length control there from stage 1), and longer prompts: about twice the work.
                if [ "$RUN_K" -gt 0 ]; then [[ " $* " == *" --time"* ]] || time=03:00:00; fi
                export TUNED=${TUNED:-$tuned_default}
                [ -f "$TUNED" ] || [ "${DRY_RUN:-0}" = 1 ] || {
                    echo "no $TUNED: pick the settings first (python -m style_prior.tune <validation results of every run> --output $TUNED)" >&2; exit 1; }
                EOS_BIAS=${EOS_BIAS--1 -2 -3 -4} ;;
            clotho-fense)
                stage=fense SPLIT=${SPLIT:-test}
                case $SPLIT in val) on_val ;; test) on_test ;; *) echo "SPLIT is val or test (got $SPLIT)" >&2; exit 1 ;; esac ;;
            clotho-aac)     # on CPU, in two environments: its own job script
                stage=aac script=style_prior/phoenix_aac.sbatch SPLIT=${SPLIT:-test}
                case $SPLIT in
                    val) on_val; unset TUNED
                         [[ " $* " == *" --time"* ]] || echo "note: a validation folder holds about 70 settings; SPICE needs about 5 minutes each, so give --time=08:00:00" ;;
                    test) on_test
                          if [ "${DATASTORE:-}" = ac ]; then unset TUNED; else export TUNED=${TUNED:-$tuned_default}; fi ;;
                    *) echo "SPLIT is val or test (got $SPLIT)" >&2; exit 1 ;;
                esac
                export AAC_ENV=${AAC_ENV:-aacm} ;;
            *)
                SPLIT=${SPLIT:-test}
                case $SPLIT in
                    val)    # plain decoding only: this is where the features to use are picked
                        on_val; TARGETS='' PRIORS='' EOS_BIAS='' plain_only=1 ;;
                    test)
                        on_test; export BY_STYLE=1
                        if [ "${DATASTORE:-}" = ac ]; then      # stage 3's arm C: plain decoding only
                            TARGETS='' PRIORS='' EOS_BIAS='' plain_only=1
                        else
                            TARGETS=${TARGETS:-clotho long} PRIORS=${PRIORS:-lm} EOS_BIAS=${EOS_BIAS--1 -2 -3 -4}
                        fi ;;
                    *) echo "SPLIT is val or test (got $SPLIT)" >&2; exit 1 ;;
                esac ;;
        esac
        for f in "$CLOTHO_DATA/$SPLIT.csv" "$DATASET_FEAT_DIR/clotho_$SPLIT.hdf5"; do
            [ -f "$f" ] || [ "${DRY_RUN:-0}" = 1 ] || { echo "no $f: run clotho-prepare first" >&2; exit 1; }
        done
        if [ -n "${DATASET_CACHE_DIR:-}" ]; then
            f=$DATASET_CACHE_DIR/retrieved_top4_ds-${DATASTORE}_$SPLIT.json
            [ -f "$f" ] || [ "${DRY_RUN:-0}" = 1 ] || { echo "no $f: run style_prior/submit.sh retrieval-$RETRIEVER first" >&2; exit 1; }
            SHOWN+="|DATASET_CACHE_DIR|DATASTORE|CONFIRM_ARGS"
        fi
        SHOWN+="|DATASET|DATASET_FEAT_DIR|HOME_CHECK|DECODE_OUT|BY_STYLE"
        [ "$stage" != aac ] || SHOWN+="|AAC_ENV|TUNED"
        if [ "$stage" = confirm ] || [ "$stage" = fense ]; then
            export FENSE_DIR=${FENSE_DIR:-${STYLE_DIR:-$SCRATCH_RECAP/style_prior}/fense}
            SHOWN+="|FENSE_DIR|TUNED"
        fi
        if [ "$stage" = fense ] || [ "$stage" = aac ]; then
            [ -d "$DECODE_OUT" ] || [ "${DRY_RUN:-0}" = 1 ] || {
                echo "no $DECODE_OUT: nothing is decoded there yet" >&2; exit 1; }
        fi ;;
esac
# Like FEAT_DIR, these are not taken from the shell: only the clotho jobs above set them.
case $job in
    clotho-decode|clotho-tune|clotho-confirm|clotho-fense|clotho-aac|ac-tune|ac-confirm|ac-fense|ac-aac|ac-decode) ;;
    *) unset DATASET DATASET_FEAT_DIR HOME_CHECK DECODE_OUT BY_STYLE DATASET_CACHE_DIR DATASTORE CONFIRM_ARGS ;;
esac
[ "$stage" = confirm ] || [ "$stage" = aac ] || unset TUNED
[ "$stage" = aac ] || unset AAC_ENV
export STAGE=$stage RUN_DIR SCRATCH_RECAP
fi
export EVAL_SETS="${EVAL_SETS:-val:data/paper_split/val.csv:val test:data/paper_split/test.csv:test}"
if [ "$job" = lms ]; then
    export LMS="${LMS:-short long all}" BASE_LM=${BASE_LM:-gpt2} LM_EPOCHS=${LM_EPOCHS:-3}
    [[ $LM_EPOCHS =~ ^[1-9][0-9]*$ ]] || { echo "LM_EPOCHS must be a whole number of 1 or more (got $LM_EPOCHS)" >&2; exit 1; }
    SHOWN+="|LMS|BASE_LM|LM_EPOCHS"
elif [ "$stage" = decode ]; then
    export TARGETS="${TARGETS-short long}" PRIORS="${PRIORS-none zero lm}" PRIOR_LM=${PRIOR_LM:-all} \
           A="${A:-0.3}" B="${B:-0.3 0.6}" ALPHA=${ALPHA:-0.1} EOS_BIAS="${EOS_BIAS--2 -1 1 2}" \
           PUSH="${PUSH:-0}" SKIP_SPICE=${SKIP_SPICE:-1}
    for prior in $PRIORS; do
        case $prior in none|zero|lm) ;; *) echo "PRIORS are none, zero and lm (got $prior)" >&2; exit 1 ;; esac
    done
    # shellcheck disable=SC2086
    { check_numbers A "$NUMBER" $A; check_numbers B "$NUMBER" $B; check_numbers ALPHA "$NUMBER" $ALPHA
      check_numbers EOS_BIAS "^-?${NUMBER:1}" $EOS_BIAS; check_numbers PUSH "^-?${NUMBER:1}" $PUSH; }
    [ -n "$TARGETS" ] || [ "$plain_only" = 1 ] || { echo "TARGETS is empty: name at least one language model" >&2; exit 1; }
    SHOWN+="|TARGETS|PRIORS|PRIOR_LM|A|B|ALPHA|EOS_BIAS|PUSH|SKIP_SPICE"
elif [ "$stage" = confirm ]; then
    # The settings come from TUNED; the rest is what the grid on evaluation was decoded with.
    export PRIOR_LM=${PRIOR_LM:-all} ALPHA=${ALPHA:-0.1} EOS_BIAS="${EOS_BIAS--1 -2 -3 -4}" SKIP_SPICE=${SKIP_SPICE:-1}
    # shellcheck disable=SC2086
    { check_numbers ALPHA "$NUMBER" $ALPHA; check_numbers EOS_BIAS "^-?${NUMBER:1}" $EOS_BIAS; }
    SHOWN+="|PRIOR_LM|ALPHA|EOS_BIAS|SKIP_SPICE"
fi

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
if [ "$stage" = aac ]; then     # no GPU: Java and two small models on CPU
    args=(--account="$RECAP_ACCOUNT" --qos="$QOS" --cpus-per-task=8 --mem=32G --time="$time"
          --job-name="recap-style-$job")
fi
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
