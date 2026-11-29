"""Export a single masked subject from the pinned SAM 3D Body estimator."""

import os
import random
import sys
from contextlib import contextmanager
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


@contextmanager
def sam_hub_sources():
    """Resolve the upstream DINOv3 Hub entrypoint from a local checkout."""
    import torch

    offline = os.environ.get("HF_HUB_OFFLINE", "").lower() in {"1", "true", "yes", "on"}
    candidates = []
    if configured := os.environ.get("SAM3D_DINOV3_PATH"):
        candidates.append(Path(configured).expanduser())
    candidates.extend(
        [
            Path("third_party/dinov3"),
            Path(torch.hub.get_dir()) / "facebookresearch_dinov3_main",
            Path.home() / ".cache/torch/hub/facebookresearch_dinov3_main",
        ]
    )
    original = torch.hub.load

    def load(repo_or_dir, model, *args, source="github", **kwargs):
        if (
            source == "github"
            and repo_or_dir.split(":")[0] == "facebookresearch/dinov3"
        ):
            for checkout in candidates:
                if (checkout / "hubconf.py").is_file():
                    return original(
                        str(checkout.resolve()), model, *args, source="local", **kwargs
                    )
            if offline:
                raise RuntimeError(
                    "Offline SAM 3D Body needs a DINOv3 code checkout; set SAM3D_DINOV3_PATH "
                    "or populate TORCH_HOME/hub/facebookresearch_dinov3_main on a login node."
                )
        if offline and source != "local":
            raise RuntimeError(
                f"Remote torch.hub source {repo_or_dir} is unavailable offline"
            )
        return original(repo_or_dir, model, *args, source=source, **kwargs)

    # The pinned SAM backbone passes literal source="github" to torch.hub;
    # even cached Hub calls may contact GitHub to resolve the default branch.
    torch.hub.load = load
    try:
        yield
    finally:
        torch.hub.load = original


def run(run_dir, seed):
    import torch

    started = perf_counter()
    stage = run_dir / "stage1"
    dest = stage / "raw"
    if dest.exists():
        raise FileExistsError(f"Raw export already exists: {dest}")
    inputs = read_contract(stage / "input.json", BodyInput)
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

    views = [("front", inputs.image, inputs.mask)]
    if inputs.profile:
        views.append(("profile", inputs.profile, inputs.profile_mask))
    # Segment before loading the estimator so SAM2 and SAM3D do not share VRAM.
    observations = []
    for view, filename, mask_path in views:
        image = read_image(stage / filename)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if mask_path:
            mask = validate_mask(
                read_image(stage / mask_path, cv2.IMREAD_GRAYSCALE), image
            )
            mask_source = mask_path
        else:
            mask, mask_source = segment(rgb, image, seed)
        observations.append((view, image, rgb, mask, mask_source))
    torch.cuda.empty_cache()
    with sam_hub_sources():
        model, cfg = load_sam_3d_body(
            str(checkpoint), device="cuda", mhr_path=str(rig_path())
        )
    estimator = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg)
    with TemporaryDirectory(dir=stage) as tmp:
        output = Path(tmp) / "raw"
        for view, image, rgb, mask, mask_source in observations:
            folder = output if view == "front" else output / view
            folder.mkdir()
            metrics = infer_view(
                folder, image, rgb, mask, mask_source, estimator, model, seed
            )
            if view == "front":
                front_metrics = metrics
        front_metrics = front_metrics.model_copy(
            update={"latency_sec": perf_counter() - started}
        )
        write_contract(output / "metrics.json", front_metrics)
        output.rename(dest)
    print(front_metrics.model_dump_json())


def segment(rgb, image, seed):
    height, width = image.shape[:2]
    sam2 = os.environ.get("SAM3D_SEGMENTOR_PATH")
    if sam2:
        from tools.build_sam import HumanSegmentor

        segmentor = HumanSegmentor(name="sam2", device="cuda", path=sam2)
        masks, _ = segmentor.run_sam(rgb, np.array([[0, 0, width, height]], np.float32))
        return validate_mask(masks[0], image), "sam2"

    # Independent photo foreground for a single centered subject, without a
    # segmentation checkpoint. A supplied binary mask takes precedence.
    if min(width, height) < 8:
        raise ValueError("Person image is too small for automatic segmentation")
    labels = np.zeros((height, width), np.uint8)
    cv2.setRNGSeed(seed % (2**31 - 1))
    cv2.grabCut(
        image,
        labels,
        (1, 1, width - 2, height - 2),
        None,
        None,
        5,
        cv2.GC_INIT_WITH_RECT,
    )
    n, components, stats, _ = cv2.connectedComponentsWithStats(
        (labels % 2).astype(np.uint8)
    )
    if n < 2:
        raise ValueError(
            "GrabCut found no person foreground. Supply a binary person mask."
        )
    mask = components == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return validate_mask(mask.astype(np.uint8), image), "grabcut"


def infer_view(output, image, rgb, mask, mask_source, estimator, model, seed):
    started = perf_counter()
    height, width = image.shape[:2]
    x, y, w, h = cv2.boundingRect(mask)
    bbox = np.array([[x, y, x + w, y + h]], dtype=np.float32)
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
    rendered = export_body(
        output, posed, apose, estimator.faces, camera, image, mask, state
    )
    metrics = RawMetrics(
        seed=seed,
        latency_sec=perf_counter() - started,
        silhouette_iou_raw=silhouette_iou(rendered, mask),
        mask_source=mask_source,
    )
    write_contract(output / "metrics.json", metrics)
    return metrics


def main():
    args = parser(__doc__).parse_args()
    run(args.run_dir.resolve(), args.seed)


if __name__ == "__main__":
    main()
