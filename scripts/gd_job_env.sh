# Sourced by the offline GarmentDiffusion batch jobs.
set -euo pipefail
: "${SCRATCH:?Scholar scratch directory is required}"
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export GARMENT_DIFFUSION_ROOT="$SCRATCH/garment_diffusion"
export HF_HOME="$SCRATCH/.cache/huggingface"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export GD_PYTHON="${GD_PYTHON:-$SCRATCH/conda_envs/vton_body/bin/python}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
