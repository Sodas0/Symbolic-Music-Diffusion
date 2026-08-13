#!/bin/bash
#SBATCH --job-name=music_test_suite
#SBATCH --output=logs/music_test_suite_%j.out
#SBATCH --error=logs/music_test_suite_%j.err
#SBATCH --partition=dgx2
#SBATCH --account=eecs
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=80G
#SBATCH --time=0-48:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=tassini@oregonstate.edu


# Run the WHOLE evaluation suite on ONE checkpoint, in succession:
#
#   1. eval_scripts/test.py              per-token reconstruction quality,
#                                        false-positive change rate, ins/del,
#                                        confusion matrices
#   2. eval_scripts/test_musicality.py   MGEval / MusPy per-sequence feature
#                                        change + Levenshtein, vs the paired
#                                        clean original
#   3. eval_scripts/test_distribution.py AR-verifier perplexity, token-entropy
#                                        diversity and the feature suite, as
#                                        POPULATIONS vs a reference set
#
# Usage: paste the checkpoint path into CKPT below, then run:
#   ./run_test_suite.sh           (locally, env already active)
#   sbatch  run_test_suite.sh     (on the cluster)
#
# Like run_test.sh, the corruptor is auto-detected from the checkpoint's
# directory name (layout: saved_models/<size>/<corruptor_label>/<ckpt>.pt) and
# --model_size is read from the path, so you only set the checkpoint. wandb
# logging is ON by default in all three scripts (their runs are named eval_*,
# musicality_eval_* and distribution_eval_*); pass --no_wandb in the EXTRA_ARGS
# below to disable it.
#
# Each script writes under eval_results/<ckpt_stem>/ (plus musicality/ and
# distribution/ subfolders), so the three sets of results sit together.
#
# A failing script does NOT stop the rest: every script runs, and the summary at
# the end reports which passed. The exit status is non-zero if any failed.
#
# PREREQUISITE: ./install_musicality_deps.sh must have been run in this
# environment (scripts 2 and 3 need muspy / rapidfuzz / the vendored MGEval).

# ----------------------------------------------------------------------------
# EDIT THESE:
# ----------------------------------------------------------------------------
# Checkpoint to evaluate (paste the path here). Recognized corruptor labels
# include the gaussian/mask/uniform kernels and the mistake-sim corruptor with
# its substitution-schedule variants, e.g.:
#   saved_models/tiny/MistakeSimCorruptionV2/<ckpt>.pt                    (V2 decoupled gated-Gaussian mixture)
#   saved_models/tiny/MistakeSimCorruptionV1_linear_transition/<ckpt>.pt  (DEFAULT: P(transition) ~= t)
#   saved_models/tiny/MaskingCorruption/<ckpt>.pt
CKPT="saved_models/tiny/MistakeSimCorruptionV2/DIT_epoch=20_val=1.2904_augs=pvt.pt"

# AR verifier LM for the perplexity in script 3 (trained by VerifierARModel/train.py).
VERIFIER="VerifierARModel/saved_models/textro-trained/ARLM_epoch=11_val=2.3118.pt"

# Reference population for script 3, in corrupt mode: it is corrupted to make the
# "raw inputs" and repaired to make the "model outputs".
#
# This is data/textro/test on purpose, NOT the aria set the other two scripts
# default to: the verifier was trained on data/textro/train, so textro/test is
# the split where its perplexities are both in-domain and unseen. Scoring the
# verifier's own training data would give an optimistically low reference
# perplexity and inflate every delta.
DIST_REFERENCE_DIR="data/textro/test"

# Optional: give script 3 three ready-made populations instead of corrupting.
# Set BOTH to switch it out of corrupt mode (--reference_dir is then used as-is,
# uncorrupted, as the reference). Leave both empty for the default corrupt mode.
DIST_RAW_DIR=""
DIST_PREDICTED_DIR=""

# Test set for scripts 1 and 2. Leave EMPTY to use each script's own default
# (<repo>/data/aria-packed/test.npy, the split the diffusion model was trained
# against). Set it to override both.
TEST_DIR=""

# Optional extra flags. COMMON_ARGS goes to all three scripts; the others are
# per-script and are appended after it.
COMMON_ARGS=()
# e.g. COMMON_ARGS=(--runs 5 --seed 0)          # logs to wandb by default
# e.g. COMMON_ARGS=(--no_wandb)                 # to skip wandb everywhere
TEST_EXTRA_ARGS=()
MUSICALITY_EXTRA_ARGS=()          # e.g. (--max_seqs 5000 --verify 32)
DISTRIBUTION_EXTRA_ARGS=()        # e.g. (--max_seqs 5000)
# NOTE: eval re-applies the checkpoint's training-time data augmentation by
# default (parsed from its `augs=` filename tag). Add --no_augment to score the
# raw, un-augmented set instead.
# NOTE: scripts 2 and 3 score a fixed random subset (--max_seqs, default 2000)
# because their per-sequence feature extraction is python-object work; script 1
# always scores the whole set.
# ----------------------------------------------------------------------------

# cd into the project + activate the conda env, but only on the cluster (these
# paths don't exist locally). Run locally with the env already active.
PROJECT_DIR="/nfs/guille/eecs_research/soundbendor/ianT/SymbolicMusicDiffusion/project"
CONDA_ACTIVATE="/nfs/guille/eecs_research/soundbendor/ianT/miniconda/bin/activate"
CONDA_ENV="/nfs/guille/eecs_research/soundbendor/ianT/miniconda/envs/sym_music_dif"
if [ -d "$PROJECT_DIR" ]; then
    cd "$PROJECT_DIR"
else
    cd "$(dirname "$0")"    # locally: the repo root, where this script lives
fi
[ -f "$CONDA_ACTIVATE" ] && source "$CONDA_ACTIVATE" "$CONDA_ENV"

mkdir -p logs

# --- Validate the inputs set above ---
if [ -z "$CKPT" ]; then
    echo "ERROR: CKPT is empty -- paste a checkpoint path into the script." >&2
    exit 1
fi
if [ ! -f "$CKPT" ]; then
    echo "ERROR: checkpoint not found: $CKPT" >&2
    exit 1
fi
if [ ! -f "$VERIFIER" ]; then
    echo "ERROR: AR verifier not found: $VERIFIER" >&2
    echo "       Train one with VerifierARModel/train.py, or point VERIFIER at an existing .pt." >&2
    exit 1
fi
if [ ! -e "$DIST_REFERENCE_DIR" ]; then
    echo "ERROR: reference set not found: $DIST_REFERENCE_DIR" >&2
    exit 1
fi
if { [ -n "$DIST_RAW_DIR" ] && [ -z "$DIST_PREDICTED_DIR" ]; } || \
   { [ -z "$DIST_RAW_DIR" ] && [ -n "$DIST_PREDICTED_DIR" ]; }; then
    echo "ERROR: set BOTH DIST_RAW_DIR and DIST_PREDICTED_DIR (three-dataset mode), or neither (corrupt mode)." >&2
    exit 1
fi

# --- Fail fast if the musicality backends are missing (scripts 2 and 3) ---
if ! python -c "import muspy, rapidfuzz" 2>/dev/null || [ ! -d "third_party/mgeval" ]; then
    echo "ERROR: the musicality backends are not installed in this environment." >&2
    echo "       Run ./install_musicality_deps.sh first (muspy + rapidfuzz + vendored MGEval)." >&2
    exit 1
fi

# --- Derive model size + corruptor from the path layout ---
#   saved_models/<size>/<corruptor_label>/<ckpt>.pt
MODEL_SIZE="$(basename "$(dirname "$(dirname "$CKPT")")")"
CORRUPTOR_LABEL="$(basename "$(dirname "$CKPT")")"
CKPT_STEM="$(basename "${CKPT%.pt}")"

# Pass --model_size only when the path yields a recognized preset; otherwise let
# the scripts fall back to their own default.
SIZE_ARGS=()
case "$MODEL_SIZE" in
    micro|tiny|small|medium)
        SIZE_ARGS=(--model_size "$MODEL_SIZE")
        SIZE_NOTE="$MODEL_SIZE (from path)" ;;
    *)
        SIZE_NOTE="unrecognized from path ('$MODEL_SIZE') -> using script default" ;;
esac

# --test_dir only when TEST_DIR was set above (scripts 1 and 2).
TEST_DIR_ARGS=()
[ -n "$TEST_DIR" ] && TEST_DIR_ARGS=(--test_dir "$TEST_DIR")

# Script 3: corrupt mode by default; three-dataset mode when both dirs are set.
DIST_MODE_ARGS=(--reference_dir "$DIST_REFERENCE_DIR")
if [ -n "$DIST_RAW_DIR" ]; then
    DIST_MODE_ARGS+=(--raw_dir "$DIST_RAW_DIR" --predicted_dir "$DIST_PREDICTED_DIR")
    DIST_MODE_NOTE="three datasets (no corruption)"
else
    DIST_MODE_NOTE="corrupt (reference -> corrupt -> repair)"
fi

echo "============================================================"
echo ">> EVALUATION SUITE"
echo ">> Checkpoint : $CKPT"
echo ">> Model size : $SIZE_NOTE"
echo ">> Corruptor  : auto-detected from '$CORRUPTOR_LABEL'"
echo ">> Test set   : ${TEST_DIR:-<script default: data/aria-packed/test.npy>}   (scripts 1-2)"
echo ">> Verifier   : $VERIFIER"
echo ">> Reference  : $DIST_REFERENCE_DIR   (script 3, $DIST_MODE_NOTE)"
echo ">> Results    : eval_results/$CKPT_STEM/"
echo "============================================================"

FAILED=()
run_step() {
    # run_step <step number> <human name> <script> [args...]
    local num="$1" name="$2"; shift 2
    local start=$SECONDS
    echo ""
    echo "============================================================"
    echo ">> [$num/3] $name"
    echo ">>       $*"
    echo "============================================================"
    if python -u "$@"; then
        echo ">> [$num/3] $name DONE in $(( (SECONDS - start) / 60 ))m $(( (SECONDS - start) % 60 ))s"
    else
        echo ">> [$num/3] $name FAILED (continuing with the rest of the suite)." >&2
        FAILED+=("$name")
    fi
}

run_step 1 "test.py (reconstruction / false positives / ins-del)" \
    eval_scripts/test.py --checkpoint "$CKPT" "${SIZE_ARGS[@]}" "${TEST_DIR_ARGS[@]}" \
    "${COMMON_ARGS[@]}" "${TEST_EXTRA_ARGS[@]}"

run_step 2 "test_musicality.py (MGEval / MusPy feature change)" \
    eval_scripts/test_musicality.py --checkpoint "$CKPT" "${SIZE_ARGS[@]}" "${TEST_DIR_ARGS[@]}" \
    "${COMMON_ARGS[@]}" "${MUSICALITY_EXTRA_ARGS[@]}"

run_step 3 "test_distribution.py (perplexity / diversity / distribution)" \
    eval_scripts/test_distribution.py --verifier "$VERIFIER" --checkpoint "$CKPT" \
    "${SIZE_ARGS[@]}" "${DIST_MODE_ARGS[@]}" \
    "${COMMON_ARGS[@]}" "${DISTRIBUTION_EXTRA_ARGS[@]}"

echo ""
echo "============================================================"
echo ">> SUITE COMPLETE in $(( SECONDS / 60 ))m $(( SECONDS % 60 ))s"
echo ">> Results in eval_results/$CKPT_STEM/"
if [ ${#FAILED[@]} -eq 0 ]; then
    echo ">> All 3 scripts succeeded."
    echo "============================================================"
else
    echo ">> ${#FAILED[@]} of 3 FAILED:"
    for f in "${FAILED[@]}"; do echo ">>   - $f"; done
    echo "============================================================"
    exit 1
fi
