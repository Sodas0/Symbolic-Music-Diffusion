#!/bin/bash
#SBATCH --job-name=music_test_batch
#SBATCH --output=logs/music_test_batch_%j.out
#SBATCH --error=logs/music_test_batch_%j.err
#SBATCH --partition=dgx2
#SBATCH --account=eecs
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=80G
#SBATCH --time=0-48:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=tassini@oregonstate.edu


# Batch version of run_test.sh: run the single-step denoising eval (eval_scripts/test.py) on
# SEVERAL checkpoints, one after another.
#
# Usage: paste the checkpoint paths into the CKPTS array below, then run:
#   ./run_test_batch.sh         (locally, env already active)
#   sbatch  run_test_batch.sh   (on the cluster)
#
# Each checkpoint is evaluated independently: the corruptor (incl. its D3PM
# match / dense variant) and --model_size are auto-detected from THAT path's
# directory layout (saved_models/<size>/<corruptor_label>/<ckpt>.pt), so the
# parameters change appropriately from one model to the next. wandb logging is
# ON by default (pass --no_wandb in EXTRA_ARGS to disable); EXTRA_ARGS is applied
# to every checkpoint in the list.

# ----------------------------------------------------------------------------
# EDIT THESE:
# ----------------------------------------------------------------------------
# Checkpoints to evaluate, one path per line (order = run order).
# Mistake-sim checkpoints are supported too, incl. the entropy-matched
# substitution variants -- uncomment / paste their paths once trained:
#     "saved_models/tiny/MistakeSimCorruptionV2/<ckpt>.pt"                    (V2 decoupled gated-Gaussian mixture)
#     "saved_models/tiny/MistakeSimCorruptionV1_linear_transition/<ckpt>.pt"  (DEFAULT: P(transition) ~= t)
#     "saved_models/tiny/MistakeSimCorruptionV1_mask/<ckpt>.pt"               (subs H-matched to masking)
#     "saved_models/tiny/MistakeSimCorruptionV1_uniform/<ckpt>.pt"            (subs H-matched to uniform)
#     "saved_models/tiny/MistakeSimCorruptionV1/<ckpt>.pt"                    (legacy raw linear-beta, match=None)
CKPTS=(
    "saved_models/tiny/D3PMGaussianCorruption/DIT_epoch=61_val=3.2756.pt"
    "saved_models/tiny/D3PMGaussianCorruption_mask/DIT_epoch=55_val=1.5371.pt"
    "saved_models/tiny/D3PMGaussianCorruption_uniform/DIT_epoch=53_val=1.8004.pt"
    "saved_models/tiny/GaussianCorruptionDenseBase_D1/DIT_epoch=56_val=1.1252.pt"
    "saved_models/tiny/GaussianCorruptionDenseBase_D2_mask/DIT_epoch=41_val=1.4513.pt"
    "saved_models/tiny/GaussianCorruptionDenseBase_D2_uniform/DIT_epoch=41_val=1.6655.pt"
    "saved_models/tiny/OGDiscreteGaussianCorruption/DIT_epoch=58_val=3.0012.pt"
)

# Optional extra flags passed straight to test.py for EVERY checkpoint:
EXTRA_ARGS=()
# e.g. EXTRA_ARGS=(--runs 5 --seed 0)        # logs to wandb by default
# e.g. EXTRA_ARGS=(--runs 5 --seed 0 --no_wandb)   # to skip wandb
# NOTE: eval now re-applies each checkpoint's training-time data augmentation by
# default (parsed per-path from its `augs=` tag). Add --no_augment to disable.
# ----------------------------------------------------------------------------

# cd into the project + activate the conda env, but only on the cluster (these
# paths don't exist locally). Run locally with the env already active.
PROJECT_DIR="/nfs/guille/eecs_research/soundbendor/ianT/SymbolicMusicDiffusion/project"
CONDA_ACTIVATE="/nfs/guille/eecs_research/soundbendor/ianT/miniconda/bin/activate"
CONDA_ENV="/nfs/guille/eecs_research/soundbendor/ianT/miniconda/envs/sym_music_dif"
[ -d "$PROJECT_DIR" ] && cd "$PROJECT_DIR"
[ -f "$CONDA_ACTIVATE" ] && source "$CONDA_ACTIVATE" "$CONDA_ENV"

mkdir -p logs

# --- Validate the whole list up front, so we don't run half a batch ---
if [ "${#CKPTS[@]}" -eq 0 ]; then
    echo "ERROR: CKPTS is empty -- paste at least one checkpoint path into the script." >&2
    exit 1
fi
missing=0
for ckpt in "${CKPTS[@]}"; do
    if [ ! -f "$ckpt" ]; then
        echo "ERROR: checkpoint not found: $ckpt" >&2
        missing=1
    fi
done
[ "$missing" -ne 0 ] && exit 1

# --- Run test.py on each checkpoint sequentially ---
N=${#CKPTS[@]}
declare -a FAILED=()
i=0
for CKPT in "${CKPTS[@]}"; do
    i=$((i + 1))

    # Derive model size + corruptor from THIS path: saved_models/<size>/<label>/<ckpt>.pt
    MODEL_SIZE="$(basename "$(dirname "$(dirname "$CKPT")")")"
    CORRUPTOR_LABEL="$(basename "$(dirname "$CKPT")")"

    # Pass --model_size only when the path yields a recognized preset; otherwise
    # let test.py fall back to its own default.
    TEST_ARGS=(--checkpoint "$CKPT")
    case "$MODEL_SIZE" in
        micro|tiny|small|medium)
            TEST_ARGS+=(--model_size "$MODEL_SIZE")
            SIZE_NOTE="$MODEL_SIZE (from path)" ;;
        *)
            SIZE_NOTE="unrecognized from path ('$MODEL_SIZE') -> using test.py default" ;;
    esac

    echo ""
    echo "============================================================"
    echo ">> [$i/$N] Checkpoint : $CKPT"
    echo ">>        Model size : $SIZE_NOTE"
    echo ">>        Corruptor  : auto-detected from '$CORRUPTOR_LABEL' by test.py"
    echo "============================================================"

    # Keep going on failure so one bad model doesn't abort the whole batch.
    if ! python -u eval_scripts/test.py "${TEST_ARGS[@]}" "${EXTRA_ARGS[@]}"; then
        echo ">> WARNING: test.py FAILED for $CKPT (continuing with the rest)." >&2
        FAILED+=("$CKPT")
    fi
done

# --- Summary ---
echo ""
echo "============================================================"
echo ">> Batch done: $((N - ${#FAILED[@]}))/$N succeeded."
if [ "${#FAILED[@]}" -ne 0 ]; then
    echo ">> Failed checkpoints:" >&2
    for f in "${FAILED[@]}"; do echo "     $f" >&2; done
    exit 1
fi
