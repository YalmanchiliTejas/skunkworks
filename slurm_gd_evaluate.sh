#!/usr/bin/env bash
#SBATCH --job-name=gd-check
#SBATCH --account=scholar
#SBATCH --partition=gpu
#SBATCH --constraint=A40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=/dev/null
set -euo pipefail
source "${SLURM_SUBMIT_DIR:?submit from ~/skunkworks}/scripts/gd_job_env.sh"
out="$GARMENT_DIFFUSION_ROOT/evaluations/$SLURM_JOB_ID"
mkdir -p "$out"
exec > "$out/job.log" 2>&1
checkpoint="$GARMENT_DIFFUSION_ROOT/checkpoints/pilot-full/best.pt"
export PYTHONUNBUFFERED=1
# Match the CUDA libraries to the installed PyTorch wheel, even on module-loaded login shells.
nvidia_libs=$("$GD_PYTHON" - <<'PY'
from importlib.metadata import PackageNotFoundError, distribution
for name in ("nvidia-cudnn-cu13", "nvidia-cudnn-cu12"):
    try:
        base = distribution(name).locate_file("nvidia")
    except PackageNotFoundError:
        continue
    print(":".join(str(p) for p in (base / "cudnn/lib", base / "cu13/lib") if p.is_dir()))
    break
PY
)
if [[ -n "$nvidia_libs" ]]; then export LD_LIBRARY_PATH="$nvidia_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; fi
case "${1:-}" in
test)
    "$GD_PYTHON" - "$checkpoint" "$out" <<'PY'
import hashlib, json, sys
from pathlib import Path
import torch
from vton3d.garment_diffusion.diffusion import load_sampler
from vton3d.garment_diffusion.metrics import overfit_metrics
from vton3d.garment_diffusion.storage import root, scratch_path
from vton3d.garment_diffusion.train import TrainingSet

checkpoint, output = map(Path, sys.argv[1:])
shards = scratch_path(root() / "shards")
data = (shards / "manifest.json").read_bytes()
state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
if hashlib.sha256(data).hexdigest() != state["manifest_sha256"]:
    raise ValueError("Checkpoint and test shard manifest differ")
epoch = state["epoch"]
order = state["run_config"]["panel_order"]
seed = state["run_config"]["seed"]
del state
entries = json.loads(data)["splits"]["test"]
if any(not (shards / e["file"]).resolve().is_relative_to(shards / "test") for e in entries):
    raise ValueError("Unexpected shard outside the test directory")
dataset = TrainingSet(shards, entries, 0, seed)
rows = [row for i in range(len(entries)) for row in dataset.load(i)]
if len(set(r["id"] for r in rows)) != dataset.count:
    raise ValueError("Unexpected duplicate test garments")
(output / "test_ids.json").write_text(json.dumps([r["id"] for r in rows]))
model, stats = load_sampler(checkpoint, "cuda")
print(f"Testing epoch {epoch} on {len(rows)} official test garments")
scores = overfit_metrics(model, rows, stats, output, epoch, 8, seed, order)
report = dict(checkpoint=str(checkpoint), epoch=epoch, split="test", seed=seed, **scores)
(output / "test_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
print(json.dumps(report))
PY
    ;;
photo)
    shift
    if (( $# < 1 || $# > 2 )); then echo "Usage: photo FRONT [BACK]" >&2; exit 2; fi
    photos=(--garment-front "$1")
    if (( $# == 2 )); then photos+=(--garment-back "$2"); fi
    "$GD_PYTHON" -m vton3d.garment_diffusion.sample --checkpoint "$checkpoint" \
        --run-dir "$out" "${photos[@]}" --steps 50 --cfg-scale 1 --seed "${GD_SEED:-42}"
    "$GD_PYTHON" - "$out" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
import trimesh
from PIL import Image
from vton3d.garment_diffusion.preprocess import render_views
from vton3d.garment_diffusion.sample import white_square
from vton3d.garment_diffusion.stage2_adapter import build_placed_panels, validate_topology

out = Path(sys.argv[1])
stage = out / "stage2"
spec = json.loads((stage / "garment_specification.json").read_text())
validate_topology(spec)
mesh, xyz = build_placed_panels(spec)
asset = trimesh.Trimesh(vertices=xyz, faces=mesh.faces, process=False)
asset.export(out / "placed-panels.glb")
scene = trimesh.load(out / "placed-panels.glb", force="scene")
assert sum(len(m.faces) for m in scene.geometry.values()) == len(mesh.faces)
colors = np.tile([90, 131, 180], (len(mesh.faces), 1))
front, back = render_views(xyz, mesh.faces, colors)
preview = Image.new("RGB", (448, 448), "white")
for index, name in enumerate(("garment_rgba.png", "garment_back_rgba.png")):
    if (stage / name).exists():
        with Image.open(stage / name) as photo:
            preview.paste(white_square(photo.convert("RGBA")), (224 * index, 0))
preview.paste(front, (0, 224))
preview.paste(back, (224, 224))
preview.save(out / "comparison.png")
print(json.dumps(dict(panels=len(spec["pattern"]["panels"]), seams=len(spec["pattern"]["stitches"]), triangles=len(mesh.faces))))
PY
    ;;
*) echo "Usage: sbatch slurm_gd_evaluate.sh test | photo FRONT [BACK]" >&2; exit 2 ;;
esac
