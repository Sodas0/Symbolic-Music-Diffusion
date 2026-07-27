#!/bin/bash
#SBATCH --job-name=msuic_diff
#SBATCH --output=logs/music_diff_%j.out
#SBATCH --error=logs/music_diff_%j.err
#SBATCH --partition=dgxh
#SBATCH --account=eecs
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=80G
#SBATCH --time=0-36:00:00 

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
elif [ "$RUN" -eq 5 ]; then
    # Mistake-sim — linear-transition substitution schedule (P(transition) ~= t).
    # DEFAULT: with no --corruptor_sub_variant, train.py sets
    # match="linear_transition" for MistakeSimCorruptionV1 (checkpoints tagged
    # ..._linear_transition). Add --corruptor_sub_variant mask/uniform to override.
    python -u train.py \
        --corruptor MistakeSimCorruptionV1
elif [ "$RUN" -eq 6 ]; then
    # Mistake-sim — substitutions H-matched to masking
    python -u train.py \
        --corruptor MistakeSimCorruptionV1 \
        --corruptor_sub_variant mask
elif [ "$RUN" -eq 7 ]; then
    # Mistake-sim — substitutions H-matched to uniform
    python -u train.py \
        --corruptor MistakeSimCorruptionV1 \
        --corruptor_sub_variant uniform
elif [ "$RUN" -eq 8 ]; then
    # Mistake-sim V2 — decoupled gated-Gaussian substitutions (per-category prob +
    # std) plus insert/delete. No sub-variant (nothing to H-match).
    python -u train.py \
        --corruptor MistakeSimCorruptionV2
else
    echo "ERROR: RUN must be 1-8 (got '$RUN')" >&2
    exit 1
fi

