"""One-to-one face-frame transfer of a sewn garment between static body meshes."""

from itertools import pairwise

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from trimesh.triangles import closest_point


def _frames(triangles):
    edge = triangles[:, 1] - triangles[:, 0]
    normal = np.cross(edge, triangles[:, 2] - triangles[:, 0])
    length = np.linalg.norm(edge, axis=1)
    area = np.linalg.norm(normal, axis=1)
    valid = (length >= 1e-8) & (area >= 1e-8)
    tangent = edge / np.maximum(length[:, None], 1e-8)
    normal /= np.maximum(area[:, None], 1e-8)
    return np.stack((tangent, np.cross(normal, tangent), normal), axis=-1), valid


def _nearest_four(
    points, triangles, cloth_normals=None, body_normals=None, rotations=None
):
    """Select nearby skin frames with compatible A-to-posed rotations."""
    centers = triangles.mean(axis=1)
    radii = np.linalg.norm(triangles - centers[:, None], axis=2).max(axis=1)
    tree = cKDTree(centers)
    # Each centroid distance bounds its triangle's surface distance. Use a
    # wider first query at joints so a distinct second surface can be rejected.
    initial = min(16 if rotations is not None else 4, len(triangles))
    bounds = (
        tree.query(points, k=initial)[0].reshape(len(points), initial)[:, -1] + 1e-9
    )
    ids_out = np.empty((len(points), 4), dtype=int)
    dist_out = np.empty((len(points), 4))
    min_trace = 1 + 2 * np.cos(np.deg2rad(25.0))
    for start in range(0, len(points), 128):
        pending = np.arange(start, min(start + 128, len(points)))
        while len(pending):
            pts = points[pending]
            nearby = tree.query_ball_point(pts, bounds[pending] + radii.max())
            rows = np.repeat(np.arange(len(pts)), [len(v) for v in nearby])
            ids = np.concatenate(nearby)
            keep = np.linalg.norm(centers[ids] - pts[rows], axis=1) <= (
                bounds[pending[rows]] + radii[ids]
            )
            ids, rows = ids[keep], rows[keep]
            feet = closest_point(triangles[ids], pts[rows])
            distance = np.linalg.norm(feet - pts[rows], axis=1)
            order = np.lexsort((ids, distance, rows))
            ids, rows, distance = ids[order], rows[order], distance[order]
            offsets = np.r_[0, np.bincount(rows, minlength=len(pts)).cumsum()]
            retry = []
            for row, point_id in enumerate(pending):
                sl = slice(offsets[row], offsets[row + 1])
                ids_i, dist_i = ids[sl], distance[sl]
                eligible = np.ones(len(ids_i), dtype=bool)
                if cloth_normals is not None and np.any(cloth_normals[point_id]):
                    eligible = body_normals[ids_i] @ cloth_normals[point_id] > 0
                    if not eligible.any() and len(ids_i) < len(triangles):
                        bounds[point_id] = max(2 * bounds[point_id], 0.01)
                        retry.append(point_id)
                        continue
                    if not eligible.any():
                        raise ValueError(
                            "No outward-facing skin triangle for cloth transport"
                        )
                anchor = np.flatnonzero(eligible)[0]
                if rotations is not None:
                    # Orientation identifies the binding surface. The other
                    # three faces only need to share that local rigid motion.
                    # tr(R_anchor.T @ R_face) = 1 + 2 cos(relative angle).
                    trace = np.einsum(
                        "ij,kij->k", rotations[ids_i[anchor]], rotations[ids_i]
                    )
                    eligible = trace > min_trace + 1e-12
                neighbors = np.flatnonzero(eligible & (np.arange(len(ids_i)) != anchor))
                selected = np.r_[anchor, neighbors[:3]]
                needs_more = (
                    len(selected) < 4 or dist_i[selected].max() > bounds[point_id]
                )
                if needs_more and len(ids_i) < len(triangles):
                    bounds[point_id] = max(2 * bounds[point_id], 0.01)
                    retry.append(point_id)
                    continue
                # A severely distorted anchor can have fewer than three
                # compatible neighbors even over the whole body. Use every
                # available compatible frame; missing slots carry zero weight.
                missing = 4 - len(selected)
                ids_out[point_id] = np.pad(ids_i[selected], (0, missing), mode="edge")
                dist_out[point_id] = np.pad(
                    dist_i[selected], (0, missing), constant_values=np.inf
                )
            pending = np.asarray(retry, dtype=int)
    return ids_out, dist_out


def _body_regions(vertices, faces):
    """Identify left arm, torso, right arm and their shared shoulder transition."""
    x, y = vertices[:, 0], vertices[:, 1]
    height = np.ptp(y)
    unknown = np.full(len(faces), 2, dtype=np.int8)
    if height <= 0:
        return unknown
    center = np.median(x)
    core = np.argmin((x - center) ** 2 + (y - y.min() - 0.45 * height) ** 2)
    sides = [int(x.argmin()), int(x.argmax())]
    if core in sides:
        return unknown
    edges = np.unique(
        np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0
    )
    length = np.linalg.norm(vertices[edges[:, 1]] - vertices[edges[:, 0]], axis=1)
    upper = y[edges].max(axis=1)

    def graph(keep):
        return csr_matrix(
            (length[keep], edges[keep].T), shape=(len(vertices), len(vertices))
        )

    def components(below):
        return connected_components(graph(upper <= below), directed=False)[1]

    # The largest horizontal sublevel set below both axillae separates each
    # hand/arm from the component containing the pelvis.
    low, high = max(y[core], y[sides].max()), y.max()
    bottom = components(low)
    if any(bottom[seed] == bottom[core] for seed in sides):
        return unknown
    whole = components(high)
    if any(whole[seed] != whole[core] for seed in sides):
        return unknown
    for _ in range(12):
        middle = (low + high) / 2
        groups = components(middle)
        if any(groups[seed] == groups[core] for seed in sides):
            high = middle
        else:
            low = middle
    groups = components(low - 0.002 * height)
    # Extend those anatomical seeds over the upper chest and deltoids by
    # distance along the skin. Euclidean distance crosses the axillary gap.
    full = graph(np.ones(len(edges), bool))
    seeds = [
        groups == groups[sides[0]],
        (groups == groups[core]) | (abs(x - center) < 0.045 * height),
        groups == groups[sides[1]],
    ]
    dist = np.column_stack(
        [
            dijkstra(full, indices=np.flatnonzero(seed), directed=False, min_only=True)
            for seed in seeds
        ]
    )
    order = np.argsort(dist, axis=1)
    tags = np.array([-1, 0, 1], dtype=np.int8)[order[:, 0]]
    ranked = np.take_along_axis(dist, order, axis=1)
    finite = np.isfinite(ranked[:, 1])
    tags[~np.isfinite(ranked[:, 0])] = 2
    transition = np.flatnonzero(finite)
    tags[transition[ranked[transition, 1] - ranked[transition, 0] < 0.01 * height]] = 2
    regions = tags[faces]
    return np.where(np.all(regions == regions[:, :1], axis=1), regions[:, 0], 2)


def transport(
    points, cloth_faces, sleeve_mask, apose, posed, body_faces, seam_groups=None
):
    points = np.asarray(points, dtype=np.float64)
    rest_body = np.asarray(apose, dtype=np.float64)
    tri_a = rest_body[body_faces]
    tri_p = np.asarray(posed, dtype=np.float64)[body_faces]
    frame_a, valid_a = _frames(tri_a)
    frame_p, valid_p = _frames(tri_p)
    valid = valid_a & valid_p
    if np.count_nonzero(valid) < 4:
        raise ValueError(
            "Transport requires four nondegenerate corresponding body faces"
        )
    tris = points[cloth_faces]
    normals = np.zeros_like(points)
    area_normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    np.add.at(normals, cloth_faces.ravel(), np.repeat(area_normals, 3, axis=0))
    if np.shape(sleeve_mask) != (len(points),):
        raise ValueError("Expected one garment region label per cloth vertex")
    garment_region = np.where(
        sleeve_mask, np.sign(points[:, 0] - np.median(rest_body[:, 0])), 0
    )
    if seam_groups is not None:
        # Both UV-chart copies describe a single sewn material point.
        offsets, members = seam_groups
        for first, last in pairwise(offsets):
            group = members[first:last]
            normals[group] = normals[group].sum(axis=0)
            # The duplicated cap/armscye vertex must have one binding.
            garment_region[group] = garment_region[
                group[np.argmax(abs(garment_region[group]))]
            ]
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    rotations = frame_p[valid] @ frame_a[valid].transpose(0, 2, 1)
    face_region = _body_regions(rest_body, body_faces)[valid]
    ids = np.empty((len(points), 4), dtype=int)
    distance = np.empty((len(points), 4))
    valid_faces = np.flatnonzero(valid)
    for region in np.unique(garment_region):
        cloth = garment_region == region
        allowed = (face_region == region) | (face_region == 2)
        chosen, dist = _nearest_four(
            points[cloth],
            tri_a[valid][allowed],
            normals[cloth],
            frame_a[valid, :, 2][allowed],
            rotations[allowed],
        )
        ids[cloth] = valid_faces[allowed][chosen]
        distance[cloth] = dist
    a, p = frame_a[ids], frame_p[ids]
    center_a = tri_a.mean(axis=1)[ids]
    local = np.einsum("nkji,nkj->nki", a, points[:, None] - center_a)
    reconstructed = center_a + np.einsum("nkij,nkj->nki", a, local)
    if np.max(np.linalg.norm(reconstructed - points[:, None], axis=2)) > 1e-5:
        raise ValueError(
            "Body tangent frames failed the 10 micrometer round-trip tolerance"
        )

    weights = 1.0 / np.maximum(distance, 1e-8)
    weights /= weights.sum(axis=1, keepdims=True)
    targets = tri_p.mean(axis=1)[ids] + np.einsum("nkij,nkj->nki", p, local)
    return np.einsum("nk,nki->ni", weights, targets)
