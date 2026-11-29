"""Shared-identity multiview coordinate search with metric Z and per-view articulation."""

from dataclasses import dataclass
from functools import partial

import cv2
import numpy as np

from vton3d.schemas import Camera, RigState

from .artifacts import rig_mesh
from .rasterize import project, silhouette_iou


def camera_depth(vertices, faces, camera, max_side=None):
    """Perspective-correct nearest camera Z at integer OpenCV pixel centers."""
    w, h = camera.width, camera.height
    scale = min(1.0, max_side / max(w, h)) if max_side else 1.0
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    # Map pixel centers under the same half-pixel resize convention as OpenCV.
    xy = (project(vertices, camera) + 0.5) * [width / w, height / h] - 0.5
    z = (
        vertices @ np.array(camera.rotation_world_to_camera)[2]
        + camera.translation_m[2]
    )
    points = xy[faces]
    lo = np.maximum(np.ceil(points.min(axis=1)).astype(int), 0)
    hi = np.minimum(np.floor(points.max(axis=1)).astype(int), [width - 1, height - 1])
    size = np.maximum(0, hi - lo + 1)
    counts = np.prod(size, axis=1)
    offsets = np.r_[0, np.cumsum(counts)]
    flat = np.full(width * height, np.inf, np.float32)
    for start in range(0, offsets[-1], 150000):
        linear = np.arange(start, min(start + 150000, offsets[-1]))
        ids = np.searchsorted(offsets, linear, side="right") - 1
        within = linear - offsets[ids]
        x = lo[ids, 0] + within % size[ids, 0]
        y = lo[ids, 1] + within // size[ids, 0]
        a, b, c = points[ids].transpose(1, 0, 2)
        bx, by = (b - a).T
        cx, cy = (c - a).T
        px, py = x - a[:, 0], y - a[:, 1]
        det = bx * cy - by * cx
        stable = np.abs(det) > 1e-12
        safe = np.where(stable, det, 1.0)
        v = (px * cy - py * cx) / safe
        q = (bx * py - by * px) / safe
        u = 1.0 - v - q
        keep = stable & (u >= -1e-8) & (v >= -1e-8) & (q >= -1e-8)
        invz = 1 / z[faces[ids[keep]]]
        depth = 1 / (u[keep] * invz[:, 0] + v[keep] * invz[:, 1] + q[keep] * invz[:, 2])
        np.minimum.at(flat, y[keep] * width + x[keep], depth)
    return flat.reshape(height, width)


def depth_residual(rendered, predicted, interior, offset_limit):
    valid = np.isfinite(rendered) & np.isfinite(predicted) & (predicted > 0) & interior
    if not np.any(valid):
        return float("inf"), float("inf")
    difference = predicted[valid] - rendered[valid]
    # The offset is a nuisance variable only in warm-up. Its admissible
    # interval closes to zero; final errors are absolute metric camera Z.
    dz = np.clip(np.median(difference), -offset_limit, offset_limit)
    error = np.abs(difference - dz)
    delta = 0.05
    huber = np.where(error < delta, 0.5 * error**2 / delta, error - 0.5 * delta)
    return float(np.mean(huber)), float(1000 * np.median(np.abs(difference)))


@dataclass
class View:
    name: str
    state: RigState
    camera: Camera
    image: np.ndarray
    target: np.ndarray
    raw_iou: float
    depth_mm: np.ndarray | None
    focal: float | None


def eroded_foreground(mask):
    radius = max(1, round(min(mask.shape) * 0.004))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
    )
    return cv2.erode(mask, kernel) != 0


def fitted_state(view, beta, theta, scales):
    # MHR packs root translation (cm), body/hand articulation (radians), then
    # anatomical log-scales. Both views use the same subject's scales.
    params = np.r_[view.state.model_parameters[:3], theta, scales]
    return view.state.model_copy(
        update={"identity_coeffs": tuple(beta), "model_parameters": tuple(params)}
    )


def fit(views, faces, rig, device, settings, seed):
    """Minimize sum of data terms with shared beta and independent theta and t."""
    rng = np.random.default_rng(seed % 2**32)
    beta0 = np.mean([v.state.identity_coeffs for v in views], axis=0)
    beta = beta0.copy()
    scales = np.array(views[0].state.model_parameters[136:])
    theta0 = np.array([v.state.model_parameters[3:136] for v in views])
    theta = theta0.copy()
    trans = np.array([v.camera.translation_m for v in views])
    cams, targets, interiors, depths = [], [], [], []
    max_side = 256
    for i, view in enumerate(views):
        cam = view.camera
        if view.focal:
            # Keep the projected subject size approximately fixed while changing
            # from SAM's default focal length to EXIF/the independent FOV head.
            verts = rig_mesh(rig, fitted_state(view, beta, theta[i], scales), device)
            center_z = np.median(verts @ np.array(cam.rotation_world_to_camera)[2])
            trans[i, 2] = (
                trans[i, 2] + center_z
            ) * view.focal / cam.focal_length_px - center_z
            cam = cam.model_copy(update={"focal_length_px": view.focal})
        cams.append(cam)
        scale = min(1.0, max_side / max(cam.width, cam.height))
        dims = (max(1, round(cam.width * scale)), max(1, round(cam.height * scale)))
        targets.append(cv2.resize(view.target, dims, interpolation=cv2.INTER_NEAREST))
        interiors.append(
            cv2.resize(
                eroded_foreground(view.target).astype(np.uint8),
                dims,
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        )
        depths.append(
            None
            if view.depth_mm is None
            else cv2.resize(
                view.depth_mm, dims, interpolation=cv2.INTER_NEAREST
            ).astype(float)
            / 1000.0
        )

    def loss(i, offset_limit):
        view = views[i]
        state = fitted_state(view, beta, theta[i], scales)
        mesh = rig_mesh(rig, state, device)
        cam = cams[i].model_copy(update={"translation_m": tuple(trans[i])})
        if (
            np.min(mesh @ np.array(cam.rotation_world_to_camera)[2] + trans[i, 2])
            <= 0.001
        ):
            return float("inf")
        z = camera_depth(mesh, faces, cam, max_side)
        cost = 1 - silhouette_iou(np.isfinite(z), targets[i])
        if depths[i] is not None:
            metric, _ = depth_residual(z, depths[i], interiors[i], offset_limit)
            cost += 0.4 * metric
        return cost + 0.5 * np.mean((theta[i] - theta0[i]) ** 2)

    def search(x, dim, step, evaluate, best):
        origin = x[dim]
        winner = origin
        for sign in (-1, 1):
            x[dim] = origin + sign * step
            score = evaluate()
            if score < best:
                best, winner = score, x[dim]
        x[dim] = winner
        return best

    # Warm up per-view translation against absolute metric depth before
    # releasing shape and articulation. Accept a shift only on joint loss.
    for i, view in enumerate(views):
        if depths[i] is None:
            continue
        mesh = rig_mesh(rig, fitted_state(view, beta, theta[i], scales), device)
        cam = cams[i].model_copy(update={"translation_m": tuple(trans[i])})
        z = camera_depth(mesh, faces, cam, max_side)
        valid = np.isfinite(z) & (depths[i] > 0) & interiors[i]
        if not np.any(valid):
            raise ValueError(
                f"No person/depth overlap in {view.name} after focal alignment"
            )
        shift = np.median(depths[i][valid] - z[valid])
        original = trans[i].copy()
        winner = original
        best = loss(i, 0.20)
        for fraction in (0.25, 0.5, 0.75, 1.0):
            candidate = original.copy()
            candidate[2] += shift * fraction
            trans[i] = candidate
            score = loss(i, 0.20)
            if score < best:
                best, winner = score, candidate.copy()
        trans[i] = winner

    def shape_cost(offset):
        return sum(
            loss(i, offset) for i in range(len(views))
        ) + settings.l2_weight * np.mean((beta - beta0) ** 2)

    for level, step in enumerate(settings.steps):
        offset = (
            0.20 * (1 - level / max(len(settings.steps) - 1, 1))
            if level + 1 < len(settings.steps)
            else 0.0
        )

        evaluate_shape = partial(shape_cost, offset)
        best = evaluate_shape()
        for dim in rng.permutation(len(beta)):
            best = search(beta, dim, step, evaluate_shape, best)
        for i in range(len(views)):
            evaluate = partial(loss, i, offset)
            best = evaluate()
            for dim in (2, 0, 1):
                best = search(
                    trans[i], dim, step * (0.12 if dim == 2 else 0.045), evaluate, best
                )
            for dim in rng.permutation(theta.shape[1]):
                best = search(theta[i], dim, step * 0.08, evaluate, best)
    return [
        (
            fitted_state(view, beta, theta[i], scales),
            cams[i].model_copy(update={"translation_m": tuple(trans[i])}),
        )
        for i, view in enumerate(views)
    ]
