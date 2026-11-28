#!/usr/bin/env bash
#SBATCH --job-name=biocore-lyo
#SBATCH --account=scholar
#SBATCH --partition=cpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:2
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --partition=gpu


module load anaconda
conda activate rl

export VTON_STAGE1_PYTHON="$(which python)"

python -m vton3d.orchestrator \
    --run-dir runs/gate1-dancing --seed 42 \
    --image third_party/sam-3d-body/notebook/images/dancing.jpg \
    --mask third_party/sam-3d-body/notebook/images/dancing_mask.png

python -m vton3d.stage1_body.verify_gate1 --run-dir runs/gate1-dancing
