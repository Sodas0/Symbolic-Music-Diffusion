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
#   1 = D3PM Gaussian (native linear-beta schedule, match=None)
#   2 = D3PM Gaussian, H-matched to masking
#   3 = D3PM Gaussian, H-matched to uniform
#   4 = OG DiscreteGaussian (add-and-clamp, sigma ~ U(0, width/2))
# NOTE: D3PMGaussianCorruption has no --corruptor_variant (only the optional
#       --corruptor_sub_variant {mask,uniform}); do not pass --corruptor_variant.
RUN=1

if [ "$RUN" -eq 1 ]; then
    # D3PM Gaussian — native linear-beta schedule
    python -u train.py \
        --corruptor D3PMGaussianCorruption
elif [ "$RUN" -eq 2 ]; then
    # D3PM Gaussian — H-matched to masking
    python -u train.py \
        --corruptor D3PMGaussianCorruption \
        --corruptor_sub_variant mask
elif [ "$RUN" -eq 3 ]; then
    # D3PM Gaussian — H-matched to uniform
    python -u train.py \
        --corruptor D3PMGaussianCorruption \
        --corruptor_sub_variant uniform
elif [ "$RUN" -eq 4 ]; then
    # OG DiscreteGaussian — add-and-clamp gaussian, sigma ~ U(0, width/2)
    # (takes no --corruptor_variant / --corruptor_sub_variant)
    python -u train.py \
        --corruptor OGDiscreteGaussianCorruption
else
    echo "ERROR: RUN must be 1, 2, 3, or 4 (got '$RUN')" >&2
    exit 1
fi

