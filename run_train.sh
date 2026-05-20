#!/bin/bash
#SBATCH -A eecs
#SBATCH -p eecs
#SBATCH --gres=gpu:1
#SBATCH -c 5
#SBATCH --exclude=cn-gpu3


cd /nfs/guille/eecs_research/soundbendor/ianT/SymbolicMusicDiffusion/project

source /nfs/guille/eecs_research/soundbendor/ianT/miniconda/bin/activate /nfs/guille/eecs_research/soundbendor/ianT/miniconda/envs/sym_music_dif

python train.py

