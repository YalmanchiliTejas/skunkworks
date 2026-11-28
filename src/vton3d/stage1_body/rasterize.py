"""Binary triangle coverage in original-photo pixels. MHR world is RH Y-up in meters."""

import cv2
import numpy as np

from vton3d.schemas import Camera


def project(vertices, camera: Camera):
    # Row-vector form of OpenCV Xc = R Xworld + t. Never add t to the OBJ.
    xyz = (
        vertices @ np.asarray(camera.rotation_world_to_camera).T + camera.translation_m
    )
    if not np.isfinite(xyz).all() or np.any(xyz[:, 2] <= 0):
        raise ValueError("Mesh has non-finite coordinates or nonpositive camera depth")
    return xyz[:, :2] / xyz[:, 2:] * camera.focal_length_px + (camera.cx, camera.cy)


def silhouette(vertices, faces, camera):
    pixels = project(vertices, camera)
    # Subpixel fixed point. Draw each triangle as a union; fillPoly on the
    # whole triangle list applies an even/odd rule to overlapping triangles.
    fixed = np.rint(pixels * 16)
    if np.max(np.abs(fixed)) >= 2**30:
        raise ValueError("Projection exceeds rasterizer coordinate range")
    triangles = fixed.astype(np.int32)[faces]
    mask = np.zeros((camera.height, camera.width), np.uint8)
    for triangle in triangles:
        cv2.fillConvexPoly(mask, triangle, 255, shift=4)
    return mask


def silhouette_iou(rendered, target):
    if rendered.shape != target.shape:
        raise ValueError("IoU needs masks of the same size")
    union = np.count_nonzero(np.logical_or(rendered, target))
    if not union:
        raise ValueError("IoU requires a nonempty union")
    return np.count_nonzero(np.logical_and(rendered, target)) / union


def overlay(image, rendered, target):
    result = image.copy()
    interior = rendered != 0
    result[interior] = 0.8 * image[interior] + 0.2 * np.array([0, 200, 255])
    for mask, color in ((target, (255, 0, 255)), (rendered, (0, 255, 255))):
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(result, contours, -1, color, 1, cv2.LINE_AA)
    return result
