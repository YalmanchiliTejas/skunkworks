"""Orthographic MHR geometry audit with a shared, per-pixel body/cloth depth buffer."""

import numpy as np
from PIL import Image


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _rasterize(
    projected, faces, colors, vertex_light, width, height, *, background=(246, 246, 246)
):
    """Resolve nearest interpolated Z at pixel centers; larger Z is nearer."""
    image = np.full((height * width, 3), background, dtype=np.uint8)
    depth = np.full(height * width, -np.inf)
    winner = np.full(height * width, np.iinfo(np.int64).max, dtype=np.int64)
    tri = projected[faces]
    xy = tri[:, :, :2]
    start = np.maximum(np.ceil(xy.min(axis=1) - 0.5).astype(int), 0)
    end = np.minimum(
        np.floor(xy.max(axis=1) - 0.5).astype(int), (width - 1, height - 1)
    )
    extent = np.maximum(0, end - start + 1)

    ab = xy[:, 1] - xy[:, 0]
    ac = xy[:, 2] - xy[:, 0]
    det = _cross(ab, ac)
    areas = extent.prod(axis=1)
    areas[np.abs(det) < 1e-12] = 0
    offsets = np.r_[0, np.cumsum(areas)]
    # Vertex IDs are stable under changes in triangle submission order. Use a
    # fixed face rank only for exact depth ties (including coincident surfaces).
    rank = np.empty(len(faces), dtype=np.int64)
    rank[np.lexsort(np.sort(faces, axis=1).T[::-1])] = np.arange(len(faces))

    # Chunk by projected bounding-box area. Even a single near-camera triangle
    # requires at most one viewport of temporary samples.
    lo = 0
    while lo < len(faces):
        hi = max(lo + 1, offsets.searchsorted(offsets[lo] + 100_000, side="right") - 1)
        face = np.repeat(np.arange(lo, hi), areas[lo:hi])
        local = np.arange(offsets[lo], offsets[hi]) - offsets[face]
        lo = hi
        if not len(face):
            continue
        x = start[face, 0] + local % extent[face, 0]
        y = start[face, 1] + local // extent[face, 0]
        ap = np.column_stack((x + 0.5, y + 0.5)) - xy[face, 0]
        u = _cross(ap, ac[face]) / det[face]
        v = _cross(ab[face], ap) / det[face]
        w = 1 - u - v
        hit = (u >= -1e-12) & (v >= -1e-12) & (w >= -1e-12)
        if not hit.any():
            continue
        face = face[hit]
        pixel = y[hit] * width + x[hit]
        bary = np.column_stack((w[hit], u[hit], v[hit]))
        z = np.einsum("ij,ij->i", bary, tri[face, :, 2])

        # Resolve duplicate pixel indices within the batch before updating the
        # shared Z buffer. This handles triangle overlap and self-occlusion.
        order = np.lexsort((rank[face], -z, pixel))
        nearest = order[np.r_[True, np.diff(pixel[order]) != 0]]
        dst = pixel[nearest]
        nearer = (z[nearest] > depth[dst]) | (
            (z[nearest] == depth[dst]) & (rank[face[nearest]] < winner[dst])
        )
        nearest = nearest[nearer]
        dst = pixel[nearest]
        visible = face[nearest]
        depth[dst] = z[nearest]
        winner[dst] = rank[visible]
        light = np.einsum("ij,ij->i", bary[nearest], vertex_light[faces[visible]])
        image[dst] = np.clip(np.rint(colors[visible] * light[:, None]), 0, 255)
    return image.reshape(height, width, 3)


def render_audit(body_vertices, body_faces, garment_vertices, garment_faces):
    """Return an RGB image of the final body and garment in four MHR world views."""
    import cv2

    width, height, title_height, margin = 420, 600, 32, 12
    vertices = np.vstack((body_vertices, garment_vertices)).astype(np.float64)
    faces = np.vstack((body_faces, np.asarray(garment_faces) + len(body_vertices)))
    colors = np.vstack(
        (
            np.tile([194, 202, 209], (len(body_faces), 1)),
            np.tile([245, 140, 42], (len(garment_faces), 1)),
        )
    )
    tri = vertices[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals = np.zeros_like(vertices)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], normal)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    center = (lo + hi) / 2
    extent = np.maximum(hi - lo, 1e-12)
    scale = min(
        (width - 2 * margin) / max(extent[0], extent[2]),
        (height - title_height - 2 * margin) / extent[1],
    )
    points = vertices - center
    views = []
    up = np.array([0, 1, 0])
    # Front is +Z in MHR. Right and left are anatomical sides (-X and +X)
    # of the A-pose, matching the orientation of the original four-view audit.
    for label, toward_eye in (
        ("Front", [0, 0, 1]),
        ("Right", [-1, 0, 0]),
        ("Back", [0, 0, -1]),
        ("Left", [1, 0, 0]),
    ):
        toward_eye = np.asarray(toward_eye)
        right = np.cross(up, toward_eye)
        projected = np.column_stack(
            (
                width / 2 + scale * (points @ right),
                (height + title_height) / 2 - scale * points[:, 1],
                points @ toward_eye,
            )
        )
        light_dir = -0.30 * right + 0.56 * up + 0.77 * toward_eye
        light_dir /= np.linalg.norm(light_dir)
        facing = np.where(normals @ toward_eye >= 0, 1, -1)
        light = 0.49 + 0.51 * np.clip((normals @ light_dir) * facing, 0, 1)
        view = _rasterize(projected, faces, colors, light, width, height)
        cv2.putText(
            view,
            label,
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.67,
            (38, 43, 49),
            1,
            cv2.LINE_AA,
        )
        views.append(view)
    return Image.fromarray(np.concatenate(views, axis=1))
