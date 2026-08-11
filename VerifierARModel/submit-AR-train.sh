#!/bin/bash
#SBATCH --job-name=ar_train
# --chdir sets the job's working directory BEFORE Slurm opens the log files.
# Without it, the relative logs/ paths below are resolved against whatever
# directory you ran `sbatch` from; if that has no logs/ subfolder, Slurm can't
# create the .out/.err files and the job dies instantly with ZERO output. This
# pins it to the project root (which already has logs/), so the log paths always
# resolve. NOTE: this is the PROJECT ROOT, not VerifierARModel/ -- the AR
# train.py imports the shared project modules (tokenizer, dataloader,
# corruptors) and is __file__-anchored, so running it from the root as
# `VerifierARModel/train.py` finds both those modules and its own data/save dirs.
#SBATCH --chdir=/nfs/guille/eecs_research/soundbendor/ianT/SymbolicMusicDiffusion/project
#SBATCH --output=logs/ar_train_%j.out
#SBATCH --error=logs/ar_train_%j.err
#SBATCH --partition=dgx2
#SBATCH --account=eecs
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=tassini@oregonstate.edu


cd /nfs/guille/eecs_research/soundbendor/ianT/SymbolicMusicDiffusion/project

mkdir -p logs

source /nfs/guille/eecs_research/soundbendor/ianT/miniconda/bin/activate /nfs/guille/eecs_research/soundbendor/ianT/miniconda/envs/sym_music_dif

# ---------------------------------------------------------------------------
# Training knobs. The AR verifier LM (VerifierARModel/TransformerLM.py) trains
# as a plain causal LM on data/textro/train (via the shared diffusion
# dataloader + augmentations) to later score perplexity of diffusion outputs,
# corrupted inputs, and originals. Model size (dim/depth/n_heads/max_len) is set
# inside train.py from check_params.py DEFAULTS -- change it there, not here.
#   EPOCHS      - number of passes over data/textro/train
#   BATCH_SIZE  - sequences per step (AR model is small; raise if VRAM allows)
#   LR          - AdamW peak LR (linear warmup -> cosine decay inside train.py)
#   NUM_WORKERS - dataloader workers (keep <= --cpus-per-task above)
#   USE_WANDB   - 1 -> log to wandb project "symbolic-music-diffusion" (run
#                 "trainARModel"); 0 -> pass --no_wandb
#   AUGMENT     - 1 -> pitch/velocity/time augmentation (matches diffusion
#                 training); 0 -> pass --no_augment
# ---------------------------------------------------------------------------
EPOCHS=64
BATCH_SIZE=128
LR=3e-4
NUM_WORKERS=4
USE_WANDB=1
AUGMENT=1

# Assemble optional flags from the toggles above.
OPT_ARGS=()
if [ "$USE_WANDB" -ne 1 ]; then OPT_ARGS+=(--no_wandb);   fi
if [ "$AUGMENT"   -ne 1 ]; then OPT_ARGS+=(--no_augment); fi

# Build the command as an array so we can echo the exact invocation once and
# report its exit status -- a failure is then never silent.
CMD=(python -u VerifierARModel/train.py
     --epochs "$EPOCHS"
     --batch_size "$BATCH_SIZE"
     --lr "$LR"
     --num_workers "$NUM_WORKERS"
     "${OPT_ARGS[@]}")

echo ">> EPOCHS=$EPOCHS  BATCH_SIZE=$BATCH_SIZE  LR=$LR  USE_WANDB=$USE_WANDB  AUGMENT=$AUGMENT"
echo ">> Launching: ${CMD[*]}"
"${CMD[@]}"
status=$?
echo ">> train.py exited with status $status"
exit $status
