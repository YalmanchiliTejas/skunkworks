"""Fit MHR identity against an independent person mask using rasterized silhouette IoU."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

from vton3d.schemas import (
    BodyArtifact,
    Camera,
    PipelineConfig,
    RawMetrics,
    RigState,
    ShapeMetrics,
)

from .artifacts import (
    export_body,
    parser,
    person_image,
    read_contract,
    read_image,
    read_obj,
    rig_mesh,
    validate_mask,
    write_contract,
)
from .rasterize import silhouette, silhouette_iou
from .run_sam3d import rig_path


def search_identity(initial, score, settings, seed):
    """Pattern search on the hard-mask objective, retaining the best regularized fit."""
    current = initial.copy()
    raw = current_iou = score(current)
    objective = 1 - raw
    rng = np.random.default_rng(seed % 2**32)
    for step in settings.steps:
        for dim in rng.permutation(len(initial)):
            origin = current[dim]
            best_value = origin
            for value in (origin - step, origin + step):
                current[dim] = value
                iou = score(current)
                loss = 1 - iou + settings.l2_weight * np.mean((current - initial) ** 2)
                if loss < objective:
                    best_value, current_iou, objective = value, iou, loss
            current[dim] = best_value
    return current, raw, current_iou


def refine(run_dir, seed):
    import torch

    started = perf_counter()
    stage = run_dir / "stage1"
    raw_dir, dest = stage / "raw", stage / "refined"
    if dest.exists():
        raise FileExistsError(f"Refined export already exists: {dest}")
    settings = read_contract(stage / "pipeline.json", PipelineConfig).refinement
    body = read_contract(raw_dir / "body.json", BodyArtifact)
    raw_metrics = read_contract(raw_dir / "metrics.json", RawMetrics)
    state = read_contract(raw_dir / "mhr.json", RigState)
    camera = read_contract(raw_dir / body.camera, Camera)
    image = person_image(stage)
    target = validate_mask(
        read_image(raw_dir / body.person_mask, cv2.IMREAD_GRAYSCALE), image
    )
    vertices, faces = read_obj(raw_dir / body.body_posed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rig = torch.jit.load(str(rig_path()), map_location=device).eval()
    np.testing.assert_allclose(
        rig_mesh(rig, state, device), vertices, atol=2e-5, rtol=1e-5
    )
    initial = np.array(state.identity_coeffs, dtype=np.float32)

    def evaluate(identity):
        candidate = state.model_copy(
            update={"identity_coeffs": tuple(identity.tolist())}
        )
        mesh = rig_mesh(rig, candidate, device)
        return silhouette_iou(silhouette(mesh, faces, camera), target)

    identity, raw, final = search_identity(initial, evaluate, settings, seed)
    if abs(raw - raw_metrics.silhouette_iou_raw) > 1e-4:
        raise ValueError(
            "Raw silhouette IoU does not reproduce with this rig and target"
        )
    fitted = state.model_copy(update={"identity_coeffs": tuple(identity.tolist())})
    posed = rig_mesh(rig, fitted, device)
    apose = rig_mesh(rig, fitted, device, apose=True)
    with TemporaryDirectory(dir=stage) as tmp:
        output = Path(tmp) / "refined"
        output.mkdir()
        rendered = export_body(
            output, posed, apose, faces, camera, image, target, fitted
        )
        exported_iou = silhouette_iou(rendered, target)
        if abs(exported_iou - final) > 1e-4:
            raise ValueError(
                "Refined export does not reproduce the optimizer's silhouette IoU"
            )
        metrics = ShapeMetrics(
            seed=seed,
            refinement=settings,
            latency_sec=perf_counter() - started,
            silhouette_iou_raw=raw,
            silhouette_iou_refined=exported_iou,
        )
        write_contract(output / "metrics.json", metrics)
        output.rename(dest)
    print(metrics.model_dump_json())


def main():
    args = parser(__doc__).parse_args()
    refine(args.run_dir.resolve(), args.seed)


if __name__ == "__main__":
    main()
