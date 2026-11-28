# Stage 1 single-image verification

Run from the skunkworks root. The integration was developed against these upstream commits. For a fresh checkout:

```sh
git clone https://github.com/facebookresearch/sam-3d-body.git third_party/sam-3d-body
git -C third_party/sam-3d-body checkout --detach b5c765a0d89d789985e186d396315e7590887b94
git clone https://github.com/facebookresearch/MHR.git third_party/MHR
git -C third_party/MHR checkout --detach 137525d1f27011afe65e475b9b3071518d43f954
```

## Environments and weights

Set up an isolated CUDA Python 3.11 environment following [SAM 3D Body's installation instructions](third_party/sam-3d-body/INSTALL.md). Its estimator explicitly moves the input batch to CUDA. The sample below uses the released TorchScript MHR rig and the notebook's independent person mask. This sample needs neither PyMomentum nor an external detector or segmentor.

Activate that environment. With approved Hugging Face access to `facebook/sam-3d-body-dinov3` and an authenticated local session, run:

```sh
export VTON_STAGE1_PYTHON="$(python -c 'import sys; print(sys.executable)')"
"$VTON_STAGE1_PYTHON" -m pip install -e .
"$VTON_STAGE1_PYTHON" -c 'import torch; assert torch.cuda.is_available(), "Stage 1 requires a CUDA GPU"'
"$VTON_STAGE1_PYTHON" -c 'from huggingface_hub import snapshot_download; snapshot_download("facebook/sam-3d-body-dinov3", local_dir="checkpoints/sam-3d-body-dinov3", allow_patterns=["model.ckpt","model_config.yaml","assets/mhr_model.pt"])'
```

The default checkpoint locations are `checkpoints/sam-3d-body-dinov3/model.ckpt` and `checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt`. For an existing installation, set `SAM3D_CHECKPOINT_PATH` and `SAM3D_MHR_PATH`. The upstream loader reads `model_config.yaml` next to the checkpoint or one directory above it.

## Run Gate 1

The control environment can run the tests and verify the exported artifacts on CPU. Use a fresh run directory for each image.

```sh
python3.11 -m venv .venvs/control
.venvs/control/bin/python -m pip install -e '.[test]'
.venvs/control/bin/python -m pytest -q tests
.venvs/control/bin/python -m vton3d.orchestrator --run-dir runs/gate1-dancing --seed 42 \
    --image third_party/sam-3d-body/notebook/images/dancing.jpg \
    --mask third_party/sam-3d-body/notebook/images/dancing_mask.png
.venvs/control/bin/python -m vton3d.stage1_body.verify_gate1 --run-dir runs/gate1-dancing
```

Inspect `runs/gate1-dancing/stage1/refined/debug_overlay.png` alongside `stage1/person.png`. Yellow outlines the projected mesh. Magenta outlines the reference mask. Gate 1 requires visual agreement, matching posed/A-pose topology, and a refined full-resolution silhouette IoU strictly above 0.78. The verifier rerenders the OBJ, checks the overlay pixels, and compares recomputed IoUs with the logs. An IoU below threshold gives a nonzero exit status.

For a single-person photo without a mask, install SAM2 in the body environment, set `SAM3D_SEGMENTOR_PATH` to its source checkout containing `checkpoints/sam2.1_hiera_large.pt`, and omit `--mask`. This uses SAM2 with a full-image box to get the foreground, then the foreground bounding box to condition SAM 3D Body. Inspect the exported mask, particularly for cluttered photos.

## Artifacts and replay

`stage1/raw/` and `stage1/refined/` each contain `body_posed.obj`, `body_apose.obj`, `camera.json`, `person_mask.png`, `debug_overlay.png`, `mhr.json`, `body.json`, and `metrics.json`. The exported OBJ coordinates are right-handed MHR world meters. The camera applies a 180-degree X rotation and adds SAM's OpenCV translation before perspective division. Refinement searches only identity coefficients. The objective is one minus full-resolution IoU plus an L2 penalty on mean squared displacement from the inferred identity. The two search radii in the default config evaluate 180 candidates for one person.

If a stage fails, its inputs and any completed raw export remain available. Retry the failed module after correcting the error:

```sh
"$VTON_STAGE1_PYTHON" -m vton3d.stage1_body.run_sam3d --run-dir runs/gate1-dancing --seed 42
"$VTON_STAGE1_PYTHON" -m vton3d.stage1_body.refine_shape --run-dir runs/gate1-dancing --seed 42
```

