#!/usr/bin/env bash
#SBATCH --job-name=gd-polo-sweep
#SBATCH --output=/dev/null
#SBATCH --account=scholar
#SBATCH --partition=gpu
#SBATCH --constraint=A40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:45:00
set -euo pipefail
umask 077
source "$SLURM_SUBMIT_DIR/scripts/gd_job_env.sh"
CKPT="$GARMENT_DIFFUSION_ROOT/checkpoints/pilot-full/best.pt"
FRONT="$SCRATCH/tryon-inputs/garment-front.jpg"
BACK="$SCRATCH/tryon-inputs/garment-back.jpg"
OUT="$GARMENT_DIFFUSION_ROOT/debug_polo_sweep"
mkdir -p "$OUT"
exec >> "$OUT/sweep-$SLURM_JOB_ID.log" 2>&1
for path in "$CKPT" "$FRONT" "$BACK"; do test -r "$path"; done
exec 9>"$OUT/.sweep.lock"
flock -n 9 || { echo 'Another sweep owns this directory'; exit 1; }
export PYTHONUNBUFFERED=1
"$GD_PYTHON" - "$FRONT" "$BACK" "$OUT" <<'PY'
import pathlib, sys
import numpy as np
from PIL import Image, ImageOps

out = pathlib.Path(sys.argv[3])
for tag, src in [("front", sys.argv[1]), ("back", sys.argv[2])]:
    im = Image.open(src).convert("RGB")
    arr = np.asarray(im, dtype=np.float32)
    fg = arr.mean(axis=2) < 235
    if fg.any():
        lo, hi = np.percentile(arr[fg], [2, 98])
        lifted = np.clip((arr - lo) / max(hi - lo, 1.0), 0.0, 1.0)
        lifted = 85.0 + lifted * 130.0
        arr[fg] = lifted[fg]
    Image.fromarray(arr.astype(np.uint8)).save(out / f"{tag}_lifted.png")
print("Saved contrast-lifted inputs in", out)
PY
for MODE in orig lifted; do
  if [ "$MODE" = "orig" ]; then
    F="$FRONT"; B="$BACK"
  else
    F="$OUT/front_lifted.png"; B="$OUT/back_lifted.png"
  fi
  for CFG in 1.0 2.0 3.0 4.5 6.0; do
    RUN="$OUT/${MODE}_cfg_${CFG}"
    mkdir -p "$RUN"
    echo "Sampling $MODE CFG $CFG at $(date -Is)"
    rc=0
    "$GD_PYTHON" -m vton3d.garment_diffusion.sample --run-dir "$RUN" --checkpoint "$CKPT" --garment-front "$F" --garment-back "$B" --steps 100 --cfg-scale "$CFG" --seed 42 --device cuda >"$RUN/sampler-$SLURM_JOB_ID.log" 2>&1 || rc=$?
    echo "$MODE $CFG exit=$rc" | tee -a "$OUT/status-$SLURM_JOB_ID.txt"
    if (( rc != 0 )); then tail -4 "$RUN/sampler-$SLURM_JOB_ID.log"; fi
  done
done
"$GD_PYTHON" - "$OUT" "$OUT/status-$SLURM_JOB_ID.txt" <<'PY' | tee "$OUT/summary-$SLURM_JOB_ID.txt"
import json, pathlib, sys
import numpy as np

out = pathlib.Path(sys.argv[1])
print(f"{'Run':18s} | {'Panels':>6s} | {'Panel W x H (cm) sorted by Y desc'}")
print("-" * 95)
statuses = [line.split() for line in pathlib.Path(sys.argv[2]).read_text().splitlines()]
for mode, cfg, status in sorted(statuses):
    d = out / f"{mode}_cfg_{cfg}"
    if status != "exit=0":
        print(f"{d.name:18s} | FAILED ({status})")
        continue
    sp = d / "stage2/pattern_spec.json"
    if not sp.exists():
        sp = d / "pattern_spec.json"
    if not sp.exists():
        print(f"{d.name:18s} | MISSING SPEC")
        continue
    pat = json.loads(sp.read_text())
    panels = pat.get("pattern", pat).get("panels", {})
    rows = []
    for k, p in panels.items():
        v = np.asarray(p.get("vertices", []), dtype=float)
        y = p.get("translation", [0, 0, 0])[1]
        if len(v):
            rows.append((y, np.ptp(v[:, 0]), np.ptp(v[:, 1]), len(p.get("edges", []))))
    rows.sort(key=lambda r: -r[0])
    desc = ", ".join(f"{w:.0f}x{h:.0f}" for _, w, h, _ in rows)
    print(f"{d.name:18s} | {len(rows):6d} | {desc}")
PY
