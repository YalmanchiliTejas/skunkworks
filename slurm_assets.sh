#!/usr/bin/env bash
#SBATCH --job-name=vton-assets
#SBATCH --account=scholar
#SBATCH --partition=gpu
#SBATCH --constraint=A30-MIG
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1
export HF_HOME="${HF_HOME:-$SCRATCH/.cache/huggingface}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ -z ${VTON_STAGE1_PYTHON:-} && -x "$SCRATCH/conda_envs/vton_body/bin/python" ]]; then
    export VTON_STAGE1_PYTHON="$SCRATCH/conda_envs/vton_body/bin/python"
else
    export VTON_STAGE1_PYTHON="${VTON_STAGE1_PYTHON:-$HOME/.conda/envs/cent7/2024.02-py311/rl/bin/python}"
fi
export VTON_STAGE2_PYTHON="${VTON_STAGE2_PYTHON:-$SCRATCH/conda_envs/vton_sim/bin/python}"
export VTON_STAGE3_PYTHON="${VTON_STAGE3_PYTHON:-$SCRATCH/conda_envs/vton_sim/bin/python}"
if [[ -z ${VTON_DEPTH_PYTHON:-} && -x "$SCRATCH/conda_envs/vton_depth/bin/python" ]]; then
    export VTON_DEPTH_PYTHON="$SCRATCH/conda_envs/vton_depth/bin/python"
fi
exec "$VTON_STAGE3_PYTHON" -m vton3d.orchestrator --offline --stages stage1,stage2,stage3,stage4 "$@"
