#!/usr/bin/env bash
#SBATCH --job-name=gd-prep
#SBATCH --account=scholar
#SBATCH --partition=gpu
#SBATCH --constraint=A40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/dev/null
set -eu
source "${SLURM_SUBMIT_DIR:-$PWD}/scripts/gd_job_env.sh"
mkdir -p "$GARMENT_DIFFUSION_ROOT/logs"
exec >> "$GARMENT_DIFFUSION_ROOT/logs/prep-${SLURM_JOB_ID:-local}.log" 2>&1
exec "$GD_PYTHON" -m vton3d.garment_diffusion.preprocess "$@"
