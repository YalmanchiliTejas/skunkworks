#!/usr/bin/env bash
#SBATCH --account=scholar
#SBATCH --partition=gpu
#SBATCH --constraint=A40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --job-name=gd-personal-tryon
#SBATCH --output=/dev/null
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?submit from the skunkworks checkout}"
source scripts/gd_job_env.sh
export GD_PYTHON="$SCRATCH/conda_envs/vton_body/bin/python" VTON_STAGE1_PYTHON="$SCRATCH/conda_envs/vton_body/bin/python" VTON_STAGE3_PYTHON="$SCRATCH/conda_envs/vton_sim/bin/python" VTON_DEPTH_PYTHON="$SCRATCH/conda_envs/vton_depth/bin/python" OPENBLAS_NUM_THREADS=1
export WARP_CACHE_PATH="$GARMENT_DIFFUSION_ROOT/warp-cache"
input="${3:-$SCRATCH/tryon-inputs}"
old="$SCRATCH/skunkworks/runs/my-body-20261128-221635-496440"
run="$GARMENT_DIFFUSION_ROOT/tryons/polo-$SLURM_JOB_ID"
mkdir -p "$GARMENT_DIFFUSION_ROOT/tryons"
exec >> "$GARMENT_DIFFUSION_ROOT/tryons/full-$SLURM_JOB_ID.log" 2>&1
mkdir "$run"
for name in front.jpg profile.jpg garment-front.jpg garment-back.jpg; do
    [[ -r "$input/$name" ]] || { echo "Missing photo: $input/$name"; exit 1; }
done
body=(--person "$input/front.jpg" --person-profile "$input/profile.jpg")
if [[ -z "${3:-}" ]]; then
    # Preserve the original polo invocation with its previously prepared masks.
    body+=(--mask "$old/setup/front-mask.png" --profile-mask "$old/setup/profile-mask.png")
else
    # Stage 1 segments each new photo unless the caller supplies its mask.
    if [[ -f "$input/front-mask.png" ]]; then body+=(--mask "$input/front-mask.png"); fi
    if [[ -f "$input/profile-mask.png" ]]; then body+=(--profile-mask "$input/profile-mask.png"); fi
fi
# Optional fourth argument reuses the body fitted to these same person photos.
reuse_run="${4:-}"
if [[ -n "$reuse_run" ]]; then
    "$GD_PYTHON" - "$input" "$reuse_run/stage1" <<'CHECK_PHOTOS'
import sys
from pathlib import Path
from PIL import Image, ImageOps

photos, stage = map(Path, sys.argv[1:])
for photo, saved in (("front.jpg", "person.png"), ("profile.jpg", "person_profile.png")):
    with Image.open(photos / photo) as source, Image.open(stage / saved) as fitted:
        original = ImageOps.exif_transpose(source).convert("RGB")
        if original.size != fitted.size or original.tobytes() != fitted.convert("RGB").tobytes():
            raise ValueError(f"{photos / photo} differs from the body input {stage / saved}")
CHECK_PHOTOS
fi
cfg="${1:-2.0}"; steps="${2:-100}"
printf 'checkpoint=%s\ncfg=%s\nsteps=%s\nseed=42\n' "$GARMENT_DIFFUSION_ROOT/checkpoints/pilot-full/best.pt" "$cfg" "$steps" > "$run/sampling.txt"
echo "$run"
"$GD_PYTHON" -m vton3d.garment_diffusion.sample --checkpoint "$GARMENT_DIFFUSION_ROOT/checkpoints/pilot-full/best.pt" --run-dir "$run" --garment-front "$input/garment-front.jpg" --garment-back "$input/garment-back.jpg" --steps "$steps" --cfg-scale "$cfg" --seed 42
"$VTON_STAGE3_PYTHON" -m vton3d.stage2_garment.infer_material --run-dir "$run" --override-fabric cotton_jersey --seed 42
"$VTON_STAGE3_PYTHON" -m vton3d.stage2_garment.verify_gate2 --run-dir "$run"
if [[ -n "$reuse_run" ]]; then
    cp -RL "$reuse_run/stage1" "$run/stage1"
    echo "Reused Stage 1 from $reuse_run"
else
    "$GD_PYTHON" -m vton3d.orchestrator --run-dir "$run" --stages stage1 --backend garment_diffusion "${body[@]}" --offline
fi
"$VTON_STAGE3_PYTHON" -m vton3d.stage1_body.verify_gate1 --run-dir "$run"
"$VTON_STAGE3_PYTHON" -m vton3d.garment_diffusion.drape "$run"
"$VTON_STAGE3_PYTHON" -m vton3d.stage4_export.export_assets --run-dir "$run" --seed 42
"$VTON_STAGE3_PYTHON" -m vton3d.stage4_export.verify_gate4 --run-dir "$run"
"$VTON_STAGE3_PYTHON" scripts/gd_verify_polo.py "$run" "$input"
echo "Final GLB: $run/stage4/tryon_scene.glb"
