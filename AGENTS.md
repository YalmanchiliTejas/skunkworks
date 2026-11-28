# AGENTS.md — 3D Physics-Grounded Virtual Try-On (`skunkworks`)

## Mission
Build a reproducible, end-to-end 3D Virtual Try-On research prototype:
Single Person Photo + Single Garment Photo -> Exact 3D Body (SAM 3D Body / MHR)
+ Simulation-Ready Garment Panels & VLM Material Priors
+ NVIDIA Warp Cloth Draping -> Camera-Locked Photorealistic Composite.

## Hard Engineering Rules (Non-Negotiable)
1. **No Mocked Pipelines:** Never return fake meshes, hardcoded dummy images, or skipped simulation outputs to make tests pass. Every stage must execute real geometry/model inference or fail loudly with an actionable traceback.
2. **Strict Schema Contracts:** All stage inputs and outputs MUST validate through Pydantic models in `src/vton3d/schemas.py`. Every stage CLI accepts `--run-dir <path>` and reads/writes strictly under `runs/{run_id}/stageX/`.
3. **Environment Isolation:** Do NOT install all dependencies into one venv. Respect `configs/envs.yaml`. The orchestrator invokes stage scripts via `subprocess.run([stage_python, "-m", ...], check=True)`.
4. **Deterministic Research Code:** Accept `--seed` on every stage. Log wall-clock `latency_sec` and key quantitative metrics to JSON at every stage boundary.
5. **Coordinate System Discipline:** Standardize all exported meshes in meters, Y-up right-handed world space, and document any OpenCV (+Y down, +Z forward) camera conversions explicitly in `camera.json` and `rasterize.py`.
6. **Kill-Switch Protocol:** In Stage 2, implement `vlm_garmentcode_fallback` cleanly behind the same `GarmentPatternArtifact` interface so the pipeline runs end-to-end immediately even while ChatGarment weights/env are being debugged.

## Verification Gates (Must Pass Before Moving to Next Phase)
- **Gate 1 (Stage 1):** `body_posed.obj` and `body_apose.obj` have identical vertex counts and face topology. `debug_overlay.png` visually aligns with `person.png` (silhouette IoU > 0.78).
- **Gate 2 (Stage 2):** `pattern_spec.json` triangulates into valid non-empty 2D panels with valid stitch pairs; `fabric_physics.json` validates against `WarpMaterialParams`.
- **Gate 3 (Stage 3):** `pytest tests/test_material_sensitivity.py` passes — draping the exact same pattern on the exact same body with `silk_chiffon` vs `denim_14oz` yields a statistically measurable difference in `mean_dihedral_curvature`, and `interpenetration_rate <= 0.02`.
- **Gate 4 (Stage 4):** `pytest tests/test_occlusion_mask.py` passes (foreground limbs occlude garment via Z-buffer), and `final_composite.png` preserves exact input resolution and unaltered background pixels outside the feathered garment mask.

## Phased Build Order
1. Phase 1: Scaffold `schemas.py`, `material_library.py`, `orchestrator.py`, and `tests/test_schemas.py`.
2. Phase 2: Implement `stage1_body` (SAM 3D Body wrapper + MHR A-pose/posed export + camera overlay + `refine_shape.py`).
3. Phase 3: Implement `stage2_garment` (`infer_material.py` + `vlm_garmentcode_fallback` first so E2E unblocks fast, then wire `ChatGarment` backend).
4. Phase 4: Implement `stage3_drape` (GarmentCode panel builder + NVIDIA Warp 3-phase stitch/pose-interpolate/relax solver + UV projection + metrics).
5. Phase 5: Implement `stage4_composite` (exact-camera depth/normal/albedo rasterizer + Z-buffer occlusion mask + Depth/Normal ControlNet + IP-Adapter refinement).
6. Phase 6: Implement `eval/run_ablations.py` and `eval/viewer_app.py`.