"""Reproject the saved meshes, verify topology, overlay and measured Gate 1 IoU."""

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

from .artifacts import (
    parser,
    person_image,
    read_contract,
    read_image,
    read_obj,
    validate_mask,
)
from .rasterize import overlay, silhouette, silhouette_iou


def verify(stage):
    image = person_image(stage)
    inputs = read_contract(stage / "input.json", BodyInput)
    target = None
    if inputs.mask:
        target = validate_mask(
            read_image(stage / inputs.mask, cv2.IMREAD_GRAYSCALE), image
        )
    raw_faces = raw_camera = raw_state = None
    scores = {}
    for phase in ("raw", "refined"):
        path = stage / phase
        body = read_contract(path / "body.json", BodyArtifact)
        camera = read_contract(path / body.camera, Camera)
        state = read_contract(path / "mhr.json", RigState)
        if image.shape[:2] != (camera.height, camera.width):
            raise ValueError("Camera dimensions do not match person.png")
        posed, faces = read_obj(path / body.body_posed)
        apose, a_faces = read_obj(path / body.body_apose)
        if posed.shape != apose.shape or not np.array_equal(faces, a_faces):
            raise ValueError(f"{phase}: posed and A-pose topology differ")
        mask = validate_mask(
            read_image(path / body.person_mask, cv2.IMREAD_GRAYSCALE), image
        )
        if target is not None and not np.array_equal(mask, target):
            raise ValueError(f"{phase}: person mask differs from the reference")
        if phase == "raw":
            target, raw_faces, raw_camera, raw_state = mask, faces, camera, state
        elif (
            not np.array_equal(raw_faces, faces)
            or raw_camera != camera
            or raw_state.model_parameters != state.model_parameters
            or raw_state.face_expr_coeffs != state.face_expr_coeffs
        ):
            raise ValueError(
                "Refinement changed topology, camera, pose, scale or expression"
            )
        rendered = silhouette(posed, faces, camera)
        expected = overlay(image, rendered, mask)
        actual = read_image(path / body.debug_overlay)
        if not np.array_equal(actual, expected):
            raise ValueError(f"{phase}: debug overlay differs from reprojected OBJ")
        scores[phase] = silhouette_iou(rendered, mask)
    raw = read_contract(stage / "raw/metrics.json", RawMetrics)
    fit = read_contract(stage / "refined/metrics.json", ShapeMetrics)
    np.testing.assert_allclose(
        [scores["raw"], scores["raw"], scores["refined"]],
        [raw.silhouette_iou_raw, fit.silhouette_iou_raw, fit.silhouette_iou_refined],
        atol=1e-5,
        rtol=0,
    )
    print(
        f"silhouette_iou_raw={scores['raw']:.6f} silhouette_iou_refined={scores['refined']:.6f}"
    )
    if scores["refined"] <= 0.78:
        raise ValueError("Gate 1 requires silhouette_iou_refined > 0.78")
    print(
        f"Topology, overlay reproduction and IoU passed. Inspect alignment in {stage / 'refined/debug_overlay.png'}"
    )


def main():
    args = parser(__doc__).parse_args()
    verify(args.run_dir / "stage1")


if __name__ == "__main__":
    main()
