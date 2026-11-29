"""Reproject every saved view, check its metrics and verify shared MHR morphology."""

import cv2
import numpy as np

from vton3d.schemas import (
    BodyArtifact,
    BodyInput,
    Camera,
    RawMetrics,
    RigState,
    ShapeMetrics,
)

from .artifacts import parser, read_contract, read_image, read_obj, validate_mask
from .joint_fit import camera_depth, depth_residual, eroded_foreground
from .rasterize import overlay, silhouette, silhouette_iou


def verify(stage):
    inputs = read_contract(stage / "input.json", BodyInput)
    fit = read_contract(stage / "refined/metrics.json", ShapeMetrics)
    views = [("front", inputs.image, inputs.mask)]
    if inputs.profile:
        views.append(("profile", inputs.profile, inputs.profile_mask))
    if fit.views is not None and set(fit.views) != {v[0] for v in views}:
        raise ValueError("Reported fit views do not match the input photographs")
    front_state = None
    for name, image_path, mask_path in views:
        image = read_image(stage / image_path)
        target = (
            validate_mask(read_image(stage / mask_path, cv2.IMREAD_GRAYSCALE), image)
            if mask_path
            else None
        )
        reported = fit.views[name] if fit.views else None
        for phase in ("raw", "refined"):
            path = stage / phase
            if name == "profile":
                path = path / name
            body = read_contract(path / "body.json", BodyArtifact)
            camera = read_contract(path / body.camera, Camera)
            state = read_contract(path / "mhr.json", RigState)
            if image.shape[:2] != (camera.height, camera.width):
                raise ValueError(f"{name} camera has incorrect image dimensions")
            vertices, faces = read_obj(path / body.body_posed)
            apose, a_faces = read_obj(path / body.body_apose)
            if vertices.shape != apose.shape or not np.array_equal(faces, a_faces):
                raise ValueError(f"{phase} {name}: posed and A-pose topology differ")
            mask = validate_mask(
                read_image(path / body.person_mask, cv2.IMREAD_GRAYSCALE), image
            )
            if target is None:
                target = mask
            elif not np.array_equal(mask, target):
                raise ValueError(f"{phase} {name}: person mask differs from reference")
            rendered = silhouette(vertices, faces, camera)
            if not np.array_equal(
                overlay(image, rendered, mask), read_image(path / body.debug_overlay)
            ):
                raise ValueError(
                    f"{name} {phase}: overlay differs from reprojected OBJ"
                )
            iou = silhouette_iou(rendered, mask)
            if phase == "raw":
                raw_faces, raw_state, raw_camera = faces, state, camera
                raw_metrics = read_contract(path / "metrics.json", RawMetrics)
                np.testing.assert_allclose(
                    iou, raw_metrics.silhouette_iou_raw, rtol=0, atol=1e-5
                )
            else:
                if (
                    not np.array_equal(raw_faces, faces)
                    or raw_state.face_expr_coeffs != state.face_expr_coeffs
                ):
                    raise ValueError(
                        f"Refinement changed topology or expression in {name}"
                    )
                if name == "front":
                    front_state, front_faces = state, faces
                    if raw_state.model_parameters[136:] != state.model_parameters[136:]:
                        raise ValueError("Front anatomical scales changed")
                elif (
                    front_state.identity_coeffs != state.identity_coeffs
                    or front_state.model_parameters[136:]
                    != state.model_parameters[136:]
                    or not np.array_equal(front_faces, faces)
                ):
                    raise ValueError(
                        "Front and profile do not share body shape and topology"
                    )
                if (
                    len(views) == 1
                    and (reported is None or reported.depth_model is None)
                    and (
                        raw_camera != camera
                        or raw_state.model_parameters != state.model_parameters
                    )
                ):
                    raise ValueError(
                        "Single-view silhouette refinement changed camera or pose"
                    )
                if reported and reported.depth_model:
                    encoded = read_image(
                        stage / "refined" / f"depth_{name}.png", cv2.IMREAD_UNCHANGED
                    )
                    if (
                        encoded.dtype != np.uint16
                        or encoded.shape != mask.shape
                        or reported.depth_focal_px != camera.focal_length_px
                    ):
                        raise ValueError(
                            f"Invalid metric depth or camera focal length for {name}"
                        )
                    _, error = depth_residual(
                        camera_depth(vertices, faces, camera),
                        encoded.astype(float) / 1000.0,
                        eroded_foreground(mask),
                        0.0,
                    )
                    np.testing.assert_allclose(
                        error, reported.median_depth_error_mm, atol=0.1, rtol=0
                    )
            if reported:
                expected = (
                    reported.silhouette_iou_raw
                    if phase == "raw"
                    else reported.silhouette_iou_refined
                )
                np.testing.assert_allclose(expected, iou, atol=1e-5, rtol=0)
            if name == "front":
                expected = (
                    fit.silhouette_iou_raw
                    if phase == "raw"
                    else fit.silhouette_iou_refined
                )
                np.testing.assert_allclose(expected, iou, atol=1e-5, rtol=0)
        print(f"{name} silhouette_iou_refined={iou:.6f}")
        if name == "front" and iou <= 0.78:
            raise ValueError("Gate 1 requires front silhouette_iou_refined > 0.78")


def main():
    args = parser(__doc__).parse_args()
    verify(args.run_dir / "stage1")


if __name__ == "__main__":
    main()
