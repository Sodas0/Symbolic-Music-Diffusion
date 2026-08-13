#!/bin/bash
#SBATCH --job-name=music_test
#SBATCH --output=logs/music_test_%j.out
#SBATCH --error=logs/music_test_%j.err
#SBATCH --partition=dgx2
#SBATCH --account=eecs
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=80G
#SBATCH --time=0-48:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=tassini@oregonstate.edu


# Run the single-step denoising eval (eval_scripts/test.py) on ONE checkpoint. 
# 
# Usage: paste the checkpoint path into CKPT below, then run:
#   ./run_test.sh           (locally, env already active)
#   sbatch  run_test.sh     (on the cluster) 
#
# The corruptor is auto-detected from the checkpoint's directory name by test.py
# (layout: saved_models/<size>/<corruptor_label>/<ckpt>.pt), so you only set the
# path -- the same forward process the model was trained on is applied.
# --model_size is likewise read from the path. wandb logging is ON by default
# (pass --no_wandb to disable). Add any other flags (--runs, --seed, --no_wandb,
# --output_dir, --corruptor, ...) in EXTRA_ARGS below.

# ----------------------------------------------------------------------------
# EDIT THESE:
# ----------------------------------------------------------------------------
# Checkpoint to evaluate (paste the path here). Recognized corruptor labels
# include the gaussian/mask/uniform kernels and the mistake-sim corruptor with
# its substitution-schedule variants, e.g.:
#   saved_models/tiny/MistakeSimCorruptionV2/<ckpt>.pt                    (V2 decoupled gated-Gaussian mixture)
#   saved_models/tiny/MistakeSimCorruptionV1_linear_transition/<ckpt>.pt  (DEFAULT: P(transition) ~= t)
#   saved_models/tiny/MistakeSimCorruptionV1_mask/<ckpt>.pt               (subs H-matched to masking)
#   saved_models/tiny/MistakeSimCorruptionV1_uniform/<ckpt>.pt            (subs H-matched to uniform)
#   saved_models/tiny/MistakeSimCorruptionV1/<ckpt>.pt                    (legacy raw linear-beta, match=None)
CKPT="saved_models/tiny/MistakeSimCorruptionV2/DIT_epoch=20_val=1.2904_augs=pvt.pt"

# Optional extra flags passed straight to test.py (leave empty for defaults):
EXTRA_ARGS=()
# e.g. EXTRA_ARGS=(--runs 5 --seed 0)        # logs to wandb by default
# e.g. EXTRA_ARGS=(--runs 5 --seed 0 --no_wandb)   # to skip wandb
# NOTE: eval now re-applies the checkpoint's training-time data augmentation by
# default (parsed from its `augs=` filename tag) so metrics/confusion matrices
# span the full usable note range. Add --no_augment to score the raw test set.
# ----------------------------------------------------------------------------

# cd into the project + activate the conda env, but only on the cluster (these
# paths don't exist locally). Run locally with the env already active.
PROJECT_DIR="/nfs/guille/eecs_research/soundbendor/ianT/SymbolicMusicDiffusion/project"
CONDA_ACTIVATE="/nfs/guille/eecs_research/soundbendor/ianT/miniconda/bin/activate"
CONDA_ENV="/nfs/guille/eecs_research/soundbendor/ianT/miniconda/envs/sym_music_dif"
[ -d "$PROJECT_DIR" ] && cd "$PROJECT_DIR"
[ -f "$CONDA_ACTIVATE" ] && source "$CONDA_ACTIVATE" "$CONDA_ENV"

mkdir -p logs

# --- Validate the checkpoint set above ---
if [ -z "$CKPT" ]; then
    echo "ERROR: CKPT is empty -- paste a checkpoint path into the script." >&2
    exit 1
fi
if [ ! -f "$CKPT" ]; then
    echo "ERROR: checkpoint not found: $CKPT" >&2
    exit 1
fi

# --- Derive model size + corruptor from the path layout ---
#   saved_models/<size>/<corruptor_label>/<ckpt>.pt
MODEL_SIZE="$(basename "$(dirname "$(dirname "$CKPT")")")"
CORRUPTOR_LABEL="$(basename "$(dirname "$CKPT")")"

# Pass --model_size only when the path yields a recognized preset; otherwise let
# test.py fall back to its own default (append --model_size <size> to be explicit).
TEST_ARGS=(--checkpoint "$CKPT")
case "$MODEL_SIZE" in
    micro|tiny|small|medium)
        TEST_ARGS+=(--model_size "$MODEL_SIZE")
        SIZE_NOTE="$MODEL_SIZE (from path)" ;;
    *)
        SIZE_NOTE="unrecognized from path ('$MODEL_SIZE') -> using test.py default" ;;
esac

echo ">> Checkpoint : $CKPT"
echo ">> Model size : $SIZE_NOTE"
echo ">> Corruptor  : auto-detected from '$CORRUPTOR_LABEL' by test.py"

python -u eval_scripts/test.py "${TEST_ARGS[@]}" "${EXTRA_ARGS[@]}"
