"""World-space mesh measurements. Mean absolute interior dihedral angle is in radians."""

import hashlib
from pathlib import Path
from typing import Annotated

import numpy as np
from pydantic import Field

from vton3d.schemas import BodyArtifact, DrapeMetrics, GarmentPatternArtifact, IoU
from vton3d.stage1_body.artifacts import read_obj


class GeometryMetrics(DrapeMetrics):
    """Additional measurements from the posed mesh in Stage 3."""

    face_centroid_interpenetration_rate: IoU
    median_shoulder_tracking_error_m: Annotated[float, Field(ge=0)]
    max_face_penetration_mm: Annotated[float, Field(ge=0)]
    max_edge_length_mm: Annotated[float, Field(gt=0)]
    collision_offset_m: Annotated[float, Field(gt=0)]
    contact_static_friction: Annotated[float, Field(ge=0)]
    contact_kinetic_friction: Annotated[float, Field(ge=0)]
    p95_strain_pct: float | None = None
    hem_stretch_pct: float | None = None
    uv_outside_mask_rate: IoU | None = None
    near_white_bg_bleed_rate: IoU | None = None
    mean_ease_mm: float | None = None
    tight_area_fraction: IoU | None = None
    phase_c_duration_sec: Annotated[float, Field(gt=0)]


def load_bodies(run_dir):
    refined = Path(run_dir) / "stage1/refined"
    body = BodyArtifact.model_validate_json((refined / "body.json").read_text())
    apose, faces = read_obj(refined / body.body_apose)
    posed, posed_faces = read_obj(refined / body.body_posed)
    if apose.shape != posed.shape or not np.array_equal(faces, posed_faces):
        raise ValueError(
            "Pose transfer requires identical vertex and triangle topology"
        )
    return apose, posed, faces


def fingerprint_inputs(run_dir):
    paths = (
        "stage1/refined/body_apose.obj",
        "stage1/refined/body_posed.obj",
        "stage2/pattern_spec.json",
        "stage2/fabric_physics.json",
        "stage2/garment_rgba.png",
    )
    stage2 = Path(run_dir) / "stage2"
    artifact = GarmentPatternArtifact.model_validate_json(
        (stage2 / "garment.json").read_text()
    )
    for name in ("keypoints_front.json", "keypoints_back.json"):
        if (stage2 / name).is_file():
            paths += ("stage2/" + name,)
    if artifact.garment_back_rgba:
        paths += ("stage2/" + artifact.garment_back_rgba,)
    return {
        name: hashlib.sha256((Path(run_dir) / name).read_bytes()).hexdigest()
        for name in paths
    }


def mean_dihedral_curvature(vertices, faces):
    triangles = np.asarray(vertices, dtype=np.float64)[faces]
    normals = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    lengths = np.linalg.norm(normals, axis=1)
    if np.any(lengths <= 1e-14):
        raise ValueError("Collapsed triangle in draped garment")
    normals /= lengths[:, None]
    # Each shared topological edge contributes one angle. Open boundaries are excluded.
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    order = np.lexsort(edges.T)
    adjacent = np.all(edges[order[1:]] == edges[order[:-1]], axis=1)
    if not adjacent.any() or np.any(adjacent[:-1] & adjacent[1:]):
        raise ValueError("Expected a manifold garment with interior edges")
    first = normals[order[:-1][adjacent] // 3]
    second = normals[order[1:][adjacent] // 3]
    return float(
        np.arctan2(
            np.linalg.norm(np.cross(first, second), axis=1),
            (first * second).sum(axis=1),
        ).mean()
    )


def shoulder_reference(panels, apose, posed, body_faces):
    """Map the original flat-placed shoulder seam samples through body vertex IDs."""
    from scipy.spatial import cKDTree

    from .build_panels import place_panels

    a, b = panels.stitches.T
    labels = panels.labels
    bodice = ((labels[a] == "front") & (labels[b] == "back")) | (
        (labels[a] == "back") & (labels[b] == "front")
    )
    torso_y = panels.rest_xy[labels == "front", 1]
    upper = panels.rest_xy[a, 1] >= torso_y.max() - 0.10 * np.ptp(torso_y)
    ids = np.unique(panels.stitches[bodice & upper])
    if not ids.size:
        raise ValueError("Shoulder audit requires sewn upper front/back panels")
    start = place_panels(panels, apose, body_faces)
    nearest = cKDTree(apose).query(start[ids])[1]
    return ids, posed[nearest]


def median_shoulder_tracking_error(panels, apose, posed, body_faces, vertices):
    ids, reference = shoulder_reference(panels, apose, posed, body_faces)
    return float(np.median(np.linalg.norm(vertices[ids] - reference, axis=1)))


def penetration_metrics(
    vertices, faces, posed, body_faces, device, *, return_vertex_distances=False
):
    """Measure vertices and face centers independently against the same posed BVH."""
    from .warp_sim import inspect_body

    triangles = np.asarray(vertices, dtype=np.float64)[faces]
    centroids = triangles.mean(axis=1)
    edges = np.roll(triangles, -1, axis=1) - triangles
    samples = np.concatenate((vertices, centroids))
    distance, _, _ = inspect_body(samples, posed, body_faces, device)
    vertex_distance, centroid_distance = np.split(distance, [len(vertices)])
    result = {
        "interpenetration_rate": float(np.mean(vertex_distance < 0)),
        "face_centroid_interpenetration_rate": float(np.mean(centroid_distance < 0)),
        "max_face_penetration_mm": float(1000 * max(0.0, -centroid_distance.min())),
        "max_edge_length_mm": float(1000 * np.linalg.norm(edges, axis=2).max()),
        "median_surface_distance_m": float(np.median(np.abs(vertex_distance))),
        "minimum_signed_vertex_distance_m": float(vertex_distance.min()),
    }

    if return_vertex_distances:
        return result, vertex_distance
    return result


def push_out_to_clearance(vertices, posed, body_faces, clearance, device):
    """Project stray vertices onto the exterior collision shell in posed world space."""
    from .warp_sim import inspect_body

    vertices = np.array(vertices, dtype=np.float32, copy=True)
    signed, closest, outward = inspect_body(vertices, posed, body_faces, device)
    pre_rate = float(np.mean(signed < 0))
    ids = np.flatnonzero(signed < clearance)
    if not ids.size:
        return vertices, pre_rate

    # Float32 BVH queries can round a point exactly on the shell back below it.
    target = clearance + 1e-5
    original = vertices.copy()
    depth = np.maximum(0, -signed)
    for _ in range(4):
        vertices[ids] = closest[ids] + target * outward[ids]
        signed[ids], closest[ids], outward[ids] = inspect_body(
            vertices[ids], posed, body_faces, device
        )
        ids = ids[signed[ids] < clearance]
        if not ids.size:
            return vertices, pre_rate

    # Adjacent limbs can form a narrow gap with no feasible nearest-normal step.
    # Search locally from the simulated positions; accept only reclassified
    # exterior samples, using the smallest admissible displacement first.
    grid = np.indices((3, 3, 3)).reshape(3, -1).T - 1
    directions = grid[np.any(grid != 0, axis=1)]
    directions = directions / np.linalg.norm(directions, axis=1, keepdims=True)
    for steps in (1, 2, 3, 4, 6, 8):
        radius = depth[ids] + target * steps
        candidates = original[ids, None] + radius[:, None, None] * directions
        distances = inspect_body(candidates.reshape(-1, 3), posed, body_faces, device)[
            0
        ].reshape(len(ids), -1)
        best = distances.argmax(axis=1)
        valid = distances[np.arange(len(ids)), best] >= target
        vertices[ids[valid]] = candidates[valid, best[valid]]
        ids = ids[~valid]
        if not ids.size:
            return vertices, pre_rate

    raise ValueError(
        f"No exterior collision clearance for {len(ids)} cloth vertices in bounded push-out"
    )
