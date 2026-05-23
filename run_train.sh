#!/bin/bash
#SBATCH --job-name=msuic_diff
#SBATCH --output=logs/music_diff_%j.out
#SBATCH --error=logs/music_diff_%j.err
#SBATCH --partition=dgx2
#SBATCH --account=eecs
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=0-24:00:00

cd /nfs/guille/eecs_research/soundbendor/ianT/SymbolicMusicDiffusion/project

mkdir -p logs

source /nfs/guille/eecs_research/soundbendor/ianT/miniconda/bin/activate /nfs/guille/eecs_research/soundbendor/ianT/miniconda/envs/sym_music_dif

# Pick which configuration to run:
#   1 = D1
#   2 = D2 mask
#   3 = D2 uniform
RUN=1

if [ "$RUN" -eq 1 ]; then
    # D1
    python -u train.py \
        --corruptor GaussianCorruptionDenseBase \
        --corruptor_variant D1
elif [ "$RUN" -eq 2 ]; then
    # D2 mask
    python -u train.py \
        --corruptor GaussianCorruptionDenseBase \
        --corruptor_variant D2 \
        --corruptor_sub_variant mask
elif [ "$RUN" -eq 3 ]; then
    # D2 uniform
    python -u train.py \
        --corruptor GaussianCorruptionDenseBase \
        --corruptor_variant D2 \
        --corruptor_sub_variant uniform
else
    echo "ERROR: RUN must be 1, 2, or 3 (got '$RUN')" >&2
    exit 1
fi

