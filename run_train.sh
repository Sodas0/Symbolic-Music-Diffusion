#!/bin/bash
#SBATCH --job-name=music_diff
# --chdir sets the job's working directory BEFORE Slurm opens the log files.
# Without it, the relative logs/ paths below are resolved against whatever
# directory you ran `sbatch` from; if that has no logs/ subfolder, Slurm can't
# create the .out/.err files and the job dies instantly with ZERO output. This
# pins it to the project dir (which has logs/), so the log paths always resolve.
#SBATCH --chdir=/nfs/guille/eecs_research/soundbendor/ianT/SymbolicMusicDiffusion/project
#SBATCH --output=logs/music_diff_%j.out
#SBATCH --error=logs/music_diff_%j.err
#SBATCH --partition=dgxh
#SBATCH --account=eecs
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=80G
#SBATCH --time=0-48:00:00 
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=tassini@oregonstate.edu 


cd /nfs/guille/eecs_research/soundbendor/ianT/SymbolicMusicDiffusion/project

mkdir -p logs

source /nfs/guille/eecs_research/soundbendor/ianT/miniconda/bin/activate /nfs/guille/eecs_research/soundbendor/ianT/miniconda/envs/sym_music_dif

# Pick which configuration to run:
#   1 = D3PM Gaussian (native linear-beta schedule, match=None)
#   2 = D3PM Gaussian, H-matched to masking
#   3 = D3PM Gaussian, H-matched to uniform
#   4 = OG DiscreteGaussian (add-and-clamp, sigma ~ U(0, width/2))
#   5 = Mistake-sim (insert/delete/substitute; linear-transition substitutions -- DEFAULT)
#   6 = Mistake-sim, substitutions H-matched to masking
#   7 = Mistake-sim, substitutions H-matched to uniform
#   8 = Mistake-sim V2 (decoupled gated-Gaussian: per-category prob + std, plus insert/delete)
# NOTE: D3PMGaussianCorruption has no --corruptor_variant (only the optional
#       --corruptor_sub_variant {mask,uniform}); do not pass --corruptor_variant.
# NOTE: for MistakeSimCorruptionV1 the sub-variant selects the SUBSTITUTION
#       schedule for the four kernels (pitch/vel/dur/shift, t_val dims 0-3): it
#       defaults to "linear_transition" (P(transition) ~= t_val; injected in
#       train.py), or mask/uniform to H-match. The insertion / deletion rates
#       (dims 4-5) are raw probabilities with no schedule to match. Trains a
#       corrupt_dims=6 model (automatic).
RUN=8

# ---------------------------------------------------------------------------
# Resume from a saved checkpoint (optional).
#   RESUME=1          -> load MODEL_CHECKPOINT's weights before training and
#                        continue the epoch counter from the epoch=N in its
#                        filename (make sure the RUN below matches the corruptor
#                        the checkpoint was trained with).
#   RESUME=0          -> train from scratch (default).
# Only the model weights are restored (checkpoints save a bare state_dict, so
# there are no optimizer moments to restore). Point MODEL_CHECKPOINT at a .pt
# under ./saved_models/... and set --epochs (below is the default 64) higher
# than the checkpoint's epoch to keep training.  
RESUME=1
MODEL_CHECKPOINT="/nfs/guille/eecs_research/soundbendor/ianT/SymbolicMusicDiffusion/project/saved_models/small/MistakeSimCorruptionV2/DIT_epoch=20_val=1.2070_augs=pvt.pt" 
# model must always matche what it loads. Presets: micro | tiny | small | medium.
MODEL_SIZE="small"


RESUME_ARGS=()
if [ "$RESUME" -eq 1 ]; then
    if [ ! -f "$MODEL_CHECKPOINT" ]; then
        # Print to BOTH stdout and stderr so it shows up whichever log you open,
        # and list the target directory so a filename typo (e.g. a different
        # val=... in the name) is obvious instead of a silent exit.
        echo "ERROR: RESUME=1 but MODEL_CHECKPOINT not found:"       | tee /dev/stderr
        echo "       $MODEL_CHECKPOINT"                              | tee /dev/stderr
        echo ">> Contents of $(dirname "$MODEL_CHECKPOINT"):"        | tee /dev/stderr
        ls -la "$(dirname "$MODEL_CHECKPOINT")" 2>&1 || echo "   (directory does not exist)"
        exit 1
    fi
    RESUME_ARGS=(--resume_from "$MODEL_CHECKPOINT")
    echo ">> Resuming training from checkpoint: $MODEL_CHECKPOINT"
    # Derive the architecture from the checkpoint's path layout
    # (saved_models/<size>/<corruptor>/<ckpt>.pt) and use THAT for --model_size,
    # so the resumed model always matches the checkpoint -- exactly the mismatch
    # that bit when the size was left to train.py's default ('small').
    CKPT_SIZE="$(basename "$(dirname "$(dirname "$MODEL_CHECKPOINT")")")"
    case "$CKPT_SIZE" in
        micro|tiny|small|medium)
            if [ "$CKPT_SIZE" != "$MODEL_SIZE" ]; then
                echo ">> NOTE: overriding MODEL_SIZE '$MODEL_SIZE' -> '$CKPT_SIZE' to match the checkpoint."
                MODEL_SIZE="$CKPT_SIZE"
            fi ;;
        *)
            echo ">> WARNING: could not derive a known model size from the checkpoint path"
            echo ">>          ('$CKPT_SIZE'); using MODEL_SIZE='$MODEL_SIZE' as-is. If load_state_dict"
            echo ">>          fails with size mismatches, set MODEL_SIZE to the checkpoint's preset." ;;
    esac
fi

# Select the corruptor-specific flags for the chosen RUN (see legend above).
# Building an array here (rather than a python call per branch) lets us echo the
# exact command once and report its exit status, so a failure is never silent.
case "$RUN" in
    1)  # D3PM Gaussian — native linear-beta schedule
        CORRUPTOR_ARGS=(--corruptor D3PMGaussianCorruption) ;;
    2)  # D3PM Gaussian — H-matched to masking
        CORRUPTOR_ARGS=(--corruptor D3PMGaussianCorruption --corruptor_sub_variant mask) ;;
    3)  # D3PM Gaussian — H-matched to uniform
        CORRUPTOR_ARGS=(--corruptor D3PMGaussianCorruption --corruptor_sub_variant uniform) ;;
    4)  # OG DiscreteGaussian — add-and-clamp gaussian, sigma ~ U(0, width/2)
        #   (takes no --corruptor_variant / --corruptor_sub_variant)
        CORRUPTOR_ARGS=(--corruptor OGDiscreteGaussianCorruption) ;;
    5)  # Mistake-sim — linear-transition substitution schedule (DEFAULT; train.py
        #   injects match="linear_transition" when no --corruptor_sub_variant given).
        CORRUPTOR_ARGS=(--corruptor MistakeSimCorruptionV1) ;;
    6)  # Mistake-sim — substitutions H-matched to masking
        CORRUPTOR_ARGS=(--corruptor MistakeSimCorruptionV1 --corruptor_sub_variant mask) ;;
    7)  # Mistake-sim — substitutions H-matched to uniform
        CORRUPTOR_ARGS=(--corruptor MistakeSimCorruptionV1 --corruptor_sub_variant uniform) ;;
    8)  # Mistake-sim V2 — decoupled gated-Gaussian subs (per-category prob + std)
        #   plus insert/delete. No sub-variant (nothing to H-match).
        CORRUPTOR_ARGS=(--corruptor MistakeSimCorruptionV2) ;;
    *)
        echo "ERROR: RUN must be 1-8 (got '$RUN')" >&2
        exit 1 ;;
esac

CMD=(python -u train.py --model_size "$MODEL_SIZE" "${CORRUPTOR_ARGS[@]}" "${RESUME_ARGS[@]}")
echo ">> RUN=$RUN  RESUME=$RESUME  MODEL_SIZE=$MODEL_SIZE"
echo ">> Launching: ${CMD[*]}"
"${CMD[@]}"
status=$?
echo ">> train.py exited with status $status"
exit $status

