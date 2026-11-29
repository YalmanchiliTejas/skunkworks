# Garment extraction and draping

Run from the skunkworks repository root. On Scholar, use a GPU allocation compatible with the scratch Warp build. Warp 1.19.0 in vton_sim uses CUDA 13.4 and requires compute capability 7.5 or newer for its CUDA kernels. The A30 and A40 satisfy this requirement. Use `--device cpu` for a CPU replay in the same environment.

```sh
export VTON_STAGE2_PYTHON=/scratch/scholar/tyalaman/conda_envs/vton_sim/bin/python
export VTON_STAGE3_PYTHON="$VTON_STAGE2_PYTHON"
export PYTHONNOUSERSITE=1 PYTHONPATH="$PWD/src"
RUN=runs/gate1-dancing
GARMENT=/path/to/garment.png

"$VTON_STAGE2_PYTHON" -m vton3d.orchestrator \
    --run-dir "$RUN" --stages stage2,stage3 --seed 42 \
    --garment "$GARMENT" --template t_shirt --override-fabric cotton_jersey

"$VTON_STAGE2_PYTHON" -m vton3d.stage2_garment.verify_gate2 --run-dir "$RUN"
"$VTON_STAGE3_PYTHON" -m vton3d.stage3_drape.verify_gate3 --run-dir "$RUN" --device cuda
"$VTON_STAGE3_PYTHON" -m pytest -q -s tests/test_material_sensitivity.py --run-dir "$RUN" --device cuda
```

The integration test copies the saved pattern for both ablations and reads the existing refined body. To run it against a Stage 1-only directory, add `--garment "$GARMENT"`. Add `--garment-mask PATH` for an external foreground mask. The offline workflow requires both the template and fabric selections. Omit either flag to request the corresponding image-based estimate. Set `VLM_API_KEY` or `OPENAI_API_KEY` and optionally `VLM_BASE_URL` and `VLM_MODEL` for a compatible vision endpoint. Stage 3 only reads local artifacts. A Stage 3-only replay uses `--stages stage3`.

## Geometry and measurements

The four templates use GarmentCode's centimeter panel polygons, oriented edges and panel/edge stitch pairs, inspected at revision `d449629979028123a5c4dc9e732a2ec19b7fce31`. The encoder scales chest width and torso length before meshing. The scratch environment lacks the optional CGAL/OpenMesh dependencies used by GarmentCode's BoxMesh. The panel builder triangulates the supported straight-edge subset with ear clipping and SciPy, matching boundary subdivisions across stitched edges.

The Warp solver uses a moving triangle collider and per-element XPBD constraints. Temporary shoulder and cuff guides stabilize dressing and pose transport. All guides are released for the final relaxation. Materials are reproducible simulation priors. Validating a specific textile's physical calibration requires measurements from that textile.

Gate 3 reloads the OBJ and textured GLB, checks their world geometry and UVs, checks mesh distance and shoulder alignment on the posed body, and verifies the input hashes. The recorded penetration rates are fractions of cloth vertices, before and after one closest-surface correction by the fabric thickness. Mean dihedral curvature is the mean unsigned angle in radians over interior triangle edges. The sensitivity test requires both a difference greater than 0.0001 radians and corresponding vertex RMS displacement greater than 1 mm. These thresholds test repeatable numerical sensitivity on the chosen inputs.
