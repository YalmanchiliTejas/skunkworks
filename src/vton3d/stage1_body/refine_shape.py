"""Fit MHR identity against an independent person mask using rasterized silhouette IoU."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

from vton3d.schemas import (
    BodyArtifact,
    BodyInput,
    BodyViewMetrics,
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
    write_png,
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


def refine(run_dir, seed, depth_model=None, no_depth_pro2=False, offline=False):
    import torch

    started = perf_counter()
    stage = run_dir / "stage1"
    raw_dir, dest = stage / "raw", stage / "refined"
    if dest.exists():
        raise FileExistsError(f"Refined export already exists: {dest}")
    inputs = read_contract(stage / "input.json", BodyInput)
    if inputs.profile or not no_depth_pro2:
        return joint_refinement(
            stage, inputs, seed, depth_model, no_depth_pro2, offline, started
        )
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
            views={
                "front": BodyViewMetrics(
                    silhouette_iou_raw=raw,
                    silhouette_iou_refined=exported_iou,
                    median_depth_error_mm=None,
                    depth_focal_px=None,
                    depth_model=None,
                )
            },
            latency_sec=perf_counter() - started,
            silhouette_iou_raw=raw,
            silhouette_iou_refined=exported_iou,
        )
        write_contract(output / "metrics.json", metrics)
        output.rename(dest)
    print(metrics.model_dump_json())


def joint_refinement(stage, inputs, seed, depth_model, no_depth_pro2, offline, started):
    import torch

    from .depth_pro2 import predict_for_refinement
    from .joint_fit import View, camera_depth, depth_residual, eroded_foreground, fit

    settings = read_contract(stage / "pipeline.json", PipelineConfig).refinement
    paths = {"front": stage / inputs.image}
    if inputs.profile:
        paths["profile"] = stage / inputs.profile
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id, predictions = None, {}
    if not no_depth_pro2:
        model_id, predictions = predict_for_refinement(
            stage, paths, device, depth_model, offline, seed
        )
        if device == "cuda":
            torch.cuda.empty_cache()
    rig = torch.jit.load(str(rig_path()), map_location=device).eval()
    views, faces = [], None
    for name, path in paths.items():
        raw = stage / "raw"
        if name == "profile":
            raw = raw / name
        body = read_contract(raw / "body.json", BodyArtifact)
        state = read_contract(raw / "mhr.json", RigState)
        camera = read_contract(raw / body.camera, Camera)
        image = read_image(path)
        target = validate_mask(
            read_image(raw / body.person_mask, cv2.IMREAD_GRAYSCALE), image
        )
        vertices, topology = read_obj(raw / body.body_posed)
        if faces is not None and not np.array_equal(faces, topology):
            raise ValueError(
                "Front and profile SAM exports must use identical MHR topology"
            )
        faces = topology
        np.testing.assert_allclose(
            rig_mesh(rig, state, device), vertices, atol=2e-5, rtol=1e-5
        )
        raw_iou = silhouette_iou(silhouette(vertices, faces, camera), target)
        raw_metrics = read_contract(raw / "metrics.json", RawMetrics)
        if abs(raw_metrics.silhouette_iou_raw - raw_iou) > 1e-5:
            raise ValueError(f"Raw {name} silhouette does not reproduce")
        depth, focal = predictions.get(name, (None, None))
        if depth is not None and depth.shape != target.shape:
            raise ValueError(
                f"Depth and person mask use different {name} image dimensions"
            )
        views.append(View(name, state, camera, image, target, raw_iou, depth, focal))

    results = fit(views, faces, rig, device, settings, seed)
    with TemporaryDirectory(dir=stage) as temp:
        output = Path(temp) / "refined"
        measurements = {}
        for view, (state, camera) in zip(views, results, strict=True):
            folder = output if view.name == "front" else output / view.name
            folder.mkdir()
            posed = rig_mesh(rig, state, device)
            apose = rig_mesh(rig, state, device, apose=True)
            rendered = export_body(
                folder, posed, apose, faces, camera, view.image, view.target, state
            )
            median_mm = None
            if view.depth_mm is not None:
                write_png(output / f"depth_{view.name}.png", view.depth_mm)
                z = camera_depth(posed, faces, camera)
                _, median_mm = depth_residual(
                    z,
                    view.depth_mm.astype(float) / 1000.0,
                    eroded_foreground(view.target),
                    0.0,
                )
                if not np.isfinite(median_mm):
                    raise ValueError(f"No valid metric foreground depth in {view.name}")
            measurements[view.name] = BodyViewMetrics(
                silhouette_iou_raw=view.raw_iou,
                silhouette_iou_refined=silhouette_iou(rendered, view.target),
                median_depth_error_mm=median_mm,
                depth_focal_px=view.focal,
                depth_model=model_id,
            )
        front = measurements["front"]
        metrics = ShapeMetrics(
            seed=seed,
            refinement=settings,
            latency_sec=perf_counter() - started,
            silhouette_iou_raw=front.silhouette_iou_raw,
            silhouette_iou_refined=front.silhouette_iou_refined,
            views=measurements,
        )
        write_contract(output / "metrics.json", metrics)
        output.rename(stage / "refined")
    print(metrics.model_dump_json())


def main():
    cli = parser(__doc__)
    cli.add_argument(
        "--depth-model", help="Depth Pro 2 Hugging Face repository or local snapshot"
    )
    cli.add_argument("--offline", action="store_true")
    cli.add_argument(
        "--no-depth-pro2", action="store_true", help="Refine with silhouettes only"
    )
    args = cli.parse_args()
    refine(
        args.run_dir.resolve(),
        args.seed,
        args.depth_model,
        args.no_depth_pro2,
        args.offline,
    )


if __name__ == "__main__":
    main()
