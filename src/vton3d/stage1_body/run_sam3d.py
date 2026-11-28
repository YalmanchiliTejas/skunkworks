"""Export a single masked subject from the pinned SAM 3D Body estimator."""

import os
import random
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

from vton3d.schemas import BodyInput, Camera, RawMetrics, RigState

from .artifacts import (
    export_body,
    parser,
    read_contract,
    read_image,
    rig_mesh,
    validate_mask,
    write_contract,
)
from .rasterize import project, silhouette_iou


def rig_path():
    return Path(
        os.environ.get(
            "SAM3D_MHR_PATH", "checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt"
        )
    ).resolve()


def run(run_dir, seed):
    import torch

    started = perf_counter()
    stage = run_dir / "stage1"
    dest = stage / "raw"
    if dest.exists():
        raise FileExistsError(f"Raw export already exists: {dest}")
    inputs = read_contract(stage / "input.json", BodyInput)
    image = read_image(stage / inputs.image)
    if not torch.cuda.is_available():
        raise RuntimeError(
            "SAM3DBodyEstimator.process_one_image moves batches to CUDA. Use the CUDA Stage 1 environment."
        )
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    source = Path("third_party/sam-3d-body").resolve()
    if not (source / "sam_3d_body/sam_3d_body_estimator.py").is_file():
        raise FileNotFoundError(f"Expected the SAM 3D Body checkout at {source}")
    checkpoint = Path(
        os.environ.get(
            "SAM3D_CHECKPOINT_PATH", "checkpoints/sam-3d-body-dinov3/model.ckpt"
        )
    )
    for path in (checkpoint, rig_path()):
        if not path.is_file():
            raise FileNotFoundError(f"Missing Stage 1 model asset: {path}")
    # Upstream tests presence (not truthiness) to select its released TorchScript rig.
    os.environ["MOMENTUM_ENABLED"] = "0"
    sys.path.insert(0, str(source))
    from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height, width = image.shape[:2]
    if inputs.mask is None:
        from tools.build_sam import HumanSegmentor

        sam2 = os.environ.get("SAM3D_SEGMENTOR_PATH")
        if not sam2:
            raise ValueError(
                "For photo-only input set SAM3D_SEGMENTOR_PATH to the SAM2 checkout with its SAM2.1 large checkpoint, or supply --mask."
            )
        segmentor = HumanSegmentor(name="sam2", device="cuda", path=sam2)
        masks, _ = segmentor.run_sam(rgb, np.array([[0, 0, width, height]], np.float32))
        mask = validate_mask(masks[0], image)
        del segmentor
    else:
        mask = validate_mask(
            read_image(stage / inputs.mask, cv2.IMREAD_GRAYSCALE), image
        )
    x, y, w, h = cv2.boundingRect(mask)
    bbox = np.array([[x, y, x + w, y + h]], dtype=np.float32)
    model, cfg = load_sam_3d_body(
        str(checkpoint), device="cuda", mhr_path=str(rig_path())
    )
    estimator = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg)
    people = estimator.process_one_image(
        rgb, bboxes=bbox, masks=(mask != 0).astype(np.uint8)
    )
    if len(people) != 1:
        raise ValueError(
            f"Expected one SAM body for the person mask, got {len(people)}"
        )
    result = people[0]
    state = RigState(
        identity_coeffs=result["shape_params"].tolist(),
        model_parameters=result["mhr_model_params"].tolist(),
        face_expr_coeffs=result["expr_params"].tolist(),
    )
    camera = Camera(
        width=width,
        height=height,
        focal_length_px=result["focal_length"].item(),
        translation_m=result["pred_cam_t"].tolist(),
    )
    # Cross-check both conventions against this inference before publishing geometry.
    axes = np.array([1, -1, -1], np.float32)
    posed = rig_mesh(model.head_pose.mhr, state, "cuda")
    np.testing.assert_allclose(
        posed * axes, result["pred_vertices"], atol=2e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        project(result["pred_keypoints_3d"] * axes, camera),
        result["pred_keypoints_2d"],
        atol=0.01,
        rtol=1e-5,
    )
    apose = rig_mesh(model.head_pose.mhr, state, "cuda", apose=True)
    with TemporaryDirectory(dir=stage) as tmp:
        output = Path(tmp) / "raw"
        output.mkdir()
        rendered = export_body(
            output, posed, apose, estimator.faces, camera, image, mask, state
        )
        metrics = RawMetrics(
            seed=seed,
            latency_sec=perf_counter() - started,
            silhouette_iou_raw=silhouette_iou(rendered, mask),
            mask_source=inputs.mask or "sam2",
        )
        write_contract(output / "metrics.json", metrics)
        output.rename(dest)
    print(metrics.model_dump_json())


def main():
    args = parser(__doc__).parse_args()
    run(args.run_dir.resolve(), args.seed)


if __name__ == "__main__":
    main()
