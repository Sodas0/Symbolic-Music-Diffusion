#!/bin/bash
#SBATCH --job-name=music_test
#SBATCH --output=logs/music_test_%j.out
#SBATCH --error=logs/music_test_%j.err
#SBATCH --partition=gpu
#SBATCH --account=eecs
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0-02:00:00

# Run the single-step denoising eval (test.py) on ONE checkpoint.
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
# Checkpoint to evaluate (paste the path here):
CKPT="saved_models/tiny/MelodicLogCorruption/DIT_epoch=63_val=3.5111.pt"

# Optional extra flags passed straight to test.py (leave empty for defaults):
EXTRA_ARGS=()
# e.g. EXTRA_ARGS=(--runs 5 --seed 0)        # logs to wandb by default
# e.g. EXTRA_ARGS=(--runs 5 --seed 0 --no_wandb)   # to skip wandb
# ----------------------------------------------------------------------------

# cd into the project + activate the conda env, but only on the cluster (these
# paths don't exist locally). Run locally with the env already active.
PROJECT_DIR="/nfs/stak/users/mccabepe/Homework/NLP/SymbolicMusicDiffusion/"
#CONDA_ACTIVATE="/nfs/guille/eecs_research/soundbendor/ianT/miniconda/bin/activate"
#CONDA_ENV="/nfs/guille/eecs_research/soundbendor/ianT/miniconda/envs/sym_music_dif"
#[ -d "$PROJECT_DIR" ] && cd "$PROJECT_DIR"
#[ -f "$CONDA_ACTIVATE" ] && source "$CONDA_ACTIVATE" "$CONDA_ENV"
cd PROJECT_DIR
source ~/hpc_share/envs/.nlp_class/bin/activate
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

python -u test.py "${TEST_ARGS[@]}" "${EXTRA_ARGS[@]}"
