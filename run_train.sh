#!/bin/bash
#SBATCH --job-name=music_diff
#SBATCH -p dgxh
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0-24:00:00


cd ~/Homework/NLP/Symbolic-Music-Diffusion

source ~/hpc_share/envs/.nlp_class/bin/activate

python train.py --corruptor MelodicLogCorruption

