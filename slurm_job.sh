#!/bin/bash
# Example SLURM job (adapt partition, time and memory to your cluster).
#   Quick check (a few minutes):  QUICK=1 sbatch slurm_job.sh
#   Full experiment:              sbatch slurm_job.sh
# Every stage is resumable at fold level: if a job hits its time limit, submit it again.

#SBATCH --job-name=eeg-cnn-gru
#SBATCH --partition=workq          # change to your partition
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G                  # 4 parallel workers on one GPU; use WORKERS=1 with less memory
#SBATCH --output=logs/slurm_%j.txt

export PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p logs
echo "Job ${SLURM_JOB_ID:-local} on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null
source activate_env.sh
bash run_experiments.sh
