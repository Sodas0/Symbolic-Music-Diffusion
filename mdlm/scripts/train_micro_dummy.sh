#!/bin/bash
#SBATCH --job-name=mdlm-micro
#SBATCH --output=watch_folder/%x_%j.out
#SBATCH --error=watch_folder/%x_%j.err
#SBATCH --account=eecs
#SBATCH --partition=preempt
#SBATCH --constraint=a40
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:2
#SBATCH --time=0-2:00:00

# A40 (Ampere) required: dit.py has torch.cuda.amp.autocast(dtype=torch.bfloat16)
# hardcoded — V100 and RTX 8000 do not support bf16 and will fail.

NUM_GPUS=2

echo "=== MDLM micro smoke test ==="
echo "Host: $(hostname)   Date: $(date)   JobID: ${SLURM_JOB_ID:-n/a}"
echo "GPUs (${NUM_GPUS}):"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null || echo 'N/A'

export WANDB_API_KEY=YOUR_WANDB_API_KEY_HERE

#Change the path below to your local repo (or comment it out and run this script from "your/path/mdlm" folder)
cd /nfs/stak/users/aahada/hpc-share/nlp_project/mdlm

torchrun --nproc_per_node=${NUM_GPUS} main.py \
  model=micro \
  data=text8 \
  data.cache_dir=/nfs/stak/users/aahada/hpc-share/nlp_project/mdlm/data \
  parameterization=subs \
  model.length=256 \
  loader.global_batch_size=64 \
  trainer.max_steps=5000 \
  trainer.val_check_interval=500 \
  trainer.log_every_n_steps=50 \
  eval.compute_generative_perplexity=False \
  sampling.steps=128 \
  wandb.name=mdlm-micro-dummy

echo "Finished at $(date)"
