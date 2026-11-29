#!/usr/bin/env bash
#SBATCH --job-name=gd-train
#SBATCH --account=scholar
#SBATCH --partition=gpu
#SBATCH --constraint=A40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/dev/null
set -eu
source "${SLURM_SUBMIT_DIR:-$PWD}/scripts/gd_job_env.sh"
# Capture interpreter/startup failures as well as GPU and training output.
mkdir -p "$GARMENT_DIFFUSION_ROOT/checkpoints/job-logs"
exec >> "$GARMENT_DIFFUSION_ROOT/checkpoints/job-logs/train-${SLURM_JOB_ID:-local}.log" 2>&1
exec "$GD_PYTHON" -m vton3d.garment_diffusion.train "$@"
