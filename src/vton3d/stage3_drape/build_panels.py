"""Discretize straight GarmentCode panels with matching samples along sewn edges.

GarmentCode's BoxMesh uses CGAL and OpenMesh. These templates only need simple
polygons. Ear clipping supplies interior constraints, and SciPy triangulates
each convex ear with a shared sequence of samples on each edge.
"""

from dataclasses import dataclass
from itertools import pairwise

import cv2
import numpy as np
from scipy.spatial import ConvexHull, Delaunay, cKDTree

from vton3d.schemas import PatternSpec


@dataclass(frozen=True)
class Panels:
    rest_xy: np.ndarray
    faces: np.ndarray
    uv: np.ndarray
    labels: np.ndarray
    stitches: np.ndarray


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _ears(xy, loop):
    """Cut simple polygons into CCW ears without crossing a re-entrant corner."""
    area = _cross(xy[loop], np.roll(xy[loop], -1, axis=0)).sum()
    if abs(area) < 1e-10:
        raise ValueError("Panel has zero signed area")
    ring = list(loop if area > 0 else loop[::-1])
    triangles = []
    while len(ring) > 3:
        candidates = []
        for i, b in enumerate(ring):
            a, c = ring[i - 1], ring[(i + 1) % len(ring)]
            tri = xy[[a, b, c]]
            sides = np.roll(tri, -1, axis=0) - tri
            double_area = _cross(sides[0], -sides[2])
            if double_area <= 1e-12:
                continue
            others = xy[[j for j in ring if j not in (a, b, c)]]
            if np.any(
                np.all(_cross(sides, others[:, None, :] - tri) >= -1e-12, axis=1)
            ):
                continue
            quality = double_area / (sides * sides).sum()
            candidates.append((quality, i, (a, b, c)))
        if not candidates:
            raise ValueError("Panel has self-intersecting or degenerate edges")
        _, i, triangle = max(candidates)
        triangles.append(triangle)
        ring.pop(i)
    triangles.append(tuple(ring))
    return triangles, area < 0


def _panel_mesh(xy, panel, counts, spacing):
    edges = [edge.endpoints for edge in panel.edges]
    ears, reverse = _ears(xy, [a for a, _ in edges])
    vertices = list(xy)
    paths = {}

    def sample_edge(a, b, n):
        if (a, b) not in paths:
            indices = list(range(len(vertices), len(vertices) + n - 1))
            vertices.extend(np.linspace(xy[a], xy[b], n + 1)[1:-1])
            paths[a, b] = [a, *indices, b]
            paths[b, a] = paths[a, b][::-1]
        return paths[a, b]

    perimeter = [sample_edge(a, b, n) for (a, b), n in zip(edges, counts)]
    faces = []
    for ear in ears:
        tri = xy[list(ear)]
        sides = np.roll(tri, -1, axis=0) - tri
        lengths = np.linalg.norm(sides, axis=1)
        boundary = []
        for k, a in enumerate(ear):
            b = ear[(k + 1) % 3]
            boundary.extend(
                sample_edge(a, b, max(1, int(np.ceil(lengths[k] / spacing))))[:-1]
            )
        # Equilateral lattice clipped inside the ear with clearance from its boundaries.
        lower, upper = tri.min(axis=0), tri.max(axis=0)
        yy, xx = np.mgrid[
            lower[1] : upper[1] : spacing * np.sqrt(0.75), lower[0] : upper[0] : spacing
        ]
        xx[1::2] += spacing / 2
        candidates = np.column_stack((xx.ravel(), yy.ravel()))
        distances = _cross(sides, candidates[:, None, :] - tri) / lengths
        interior = candidates[(distances > 0.45 * spacing).all(axis=1)]
        local = np.asarray(
            boundary + list(range(len(vertices), len(vertices) + len(interior)))
        )
        vertices.extend(interior)
        triangulation = Delaunay(np.asarray(vertices)[local])
        if len(triangulation.coplanar):
            raise ValueError("Triangulation omitted a boundary or interior sample")
        faces.extend(local[triangulation.simplices])
    faces = np.asarray(faces, dtype=np.int32)
    if reverse:
        faces = faces[:, ::-1]
    vertices = np.asarray(vertices)
    tris = vertices[faces]
    areas = _cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    # Qhull can return zero-area simplices along nearly collinear hull samples.
    faces = faces[np.abs(areas) > 1e-12]
    if np.any(areas * (-1 if reverse else 1) < -1e-12):
        raise ValueError("Panel contains an inverted triangle")
    edges, counts = np.unique(
        np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1),
        axis=0,
        return_counts=True,
    )
    expected = {tuple(sorted(pair)) for path in perimeter for pair in pairwise(path)}
    if np.any(counts > 2) or set(map(tuple, edges[counts == 1])) != expected:
        raise ValueError(
            "Panel triangulation lost a boundary segment or has a non-manifold edge"
        )
    return vertices, faces, perimeter


def triangulate_panels(spec: PatternSpec, spacing: float = 0.013) -> Panels:
    spec = PatternSpec.model_validate(spec)
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Panel spacing must be positive and finite")
    pattern = spec.pattern
    corners, counts = {}, {}
    for name, panel in pattern.panels.items():
        corners[name] = np.asarray(panel.vertices) / spec.properties.units_in_meter
        counts[name] = [
            max(
                1,
                int(
                    np.ceil(
                        np.linalg.norm(corners[name][a] - corners[name][b]) / spacing
                    )
                ),
            )
            for a, b in (edge.endpoints for edge in panel.edges)
        ]
    for a, b in pattern.stitches:
        n = max(counts[a.panel][a.edge], counts[b.panel][b.edge])
        counts[a.panel][a.edge] = counts[b.panel][b.edge] = n
    vertices, faces, uvs, labels = [], [], [], []
    offset = 0
    boundary_ids = {}
    for name in pattern.panel_order:
        xy, tris, boundary = _panel_mesh(
            corners[name], pattern.panels[name], counts[name], spacing
        )
        vertices.append(xy)
        faces.append(tris + offset)
        uvs.append((xy - xy.min(axis=0)) / np.ptp(xy, axis=0))
        labels.extend([name] * len(xy))
        for edge, path in enumerate(boundary):
            boundary_ids[name, edge] = np.asarray(path, dtype=np.int32) + offset
        offset += len(xy)
    stitches = []
    for a, b in pattern.stitches:
        opposite = boundary_ids[b.panel, b.edge]
        if not (a.same_direction or b.same_direction):
            opposite = opposite[::-1]
        pair = np.column_stack((boundary_ids[a.panel, a.edge], opposite))
        # A dart can share its apex vertex before sewing. Warp only needs distinct pairs.
        stitches.extend(pair[pair[:, 0] != pair[:, 1]])
    if not len(stitches):
        raise ValueError("Pattern has no distinct sewable vertex pairs")
    stitches = np.unique(np.sort(stitches, axis=1), axis=0)
    return Panels(
        np.vstack(vertices),
        np.vstack(faces),
        np.vstack(uvs),
        np.asarray(labels),
        stitches,
    )


def _torso_width(body, faces, y, center):
    """Find the projected cross-section containing the spine, excluding the arms."""
    triangles = body[faces]
    triangles = triangles[
        (triangles[:, :, 1].min(axis=1) <= y) & (triangles[:, :, 1].max(axis=1) > y)
    ]
    segments = []
    for tri in triangles:
        ends = np.roll(tri, -1, axis=0)
        crossed = (tri[:, 1] <= y) != (ends[:, 1] <= y)
        start, end = tri[crossed], ends[crossed]
        x = start[:, 0] + (end[:, 0] - start[:, 0]) * (y - start[:, 1]) / (
            end[:, 1] - start[:, 1]
        )
        segments.append((x.min(), x.max()))
    components = []
    for lo, hi in sorted(segments):
        if components and lo <= components[-1][1] + 1e-6:
            components[-1][1] = max(components[-1][1], hi)
        else:
            components.append([lo, hi])
    for left, right in components:
        if left <= center <= right:
            return right - left
    raise ValueError("Body A-pose lacks a central torso cross-section")


def _upper_outline(xy, faces, x):
    """Top of a triangular mesh silhouette sampled at regular vertical cuts."""
    edges = np.unique(
        np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0
    )
    a, b = xy[edges[:, 0]], xy[edges[:, 1]]
    lo, hi = np.minimum(a[:, 0], b[:, 0]), np.maximum(a[:, 0], b[:, 0])
    y = np.full(len(x), np.nan)
    for i, s in enumerate(x):
        hit = (lo <= s) & (s <= hi) & (hi - lo > 1e-10)
        if np.any(hit):
            t = (s - a[hit, 0]) / (b[hit, 0] - a[hit, 0])
            y[i] = np.max(a[hit, 1] + t * (b[hit, 1] - a[hit, 1]))
    valid = np.isfinite(y)
    return np.interp(x, x[valid], y[valid])


def _enclose_projected_faces(xy, front, faces, body, body_faces, clearance):
    """Conservative triangle-level clearance in Z, including vertical body faces.

    For every projected cloth triangle, bound Z over every body triangle with
    an overlapping XY bounding box. Requiring all three cloth corners beyond
    that bound keeps the complete linear triangle on the exterior.
    """
    triangles = body[body_faces]
    lo, hi = triangles.min(axis=1), triangles.max(axis=1)
    centers = (lo[:, :2] + hi[:, :2]) / 2
    radii = np.linalg.norm(hi[:, :2] - centers, axis=1)
    tree = cKDTree(centers)
    # Just outside the silhouette, opposing seam vertices share a side surface
    # depth estimate. This keeps the loose edges within reach of the stitch solve.
    nearest = cKDTree(body[:, :2]).query(xy, k=min(len(body), 12))[1]
    middle = np.median(body[nearest, 2], axis=1)
    z = middle + np.where(front, clearance, -clearance)
    cloth_xy = xy[faces]
    cloth_lo, cloth_hi = cloth_xy.min(axis=1), cloth_xy.max(axis=1)
    cloth_centers = (cloth_lo + cloth_hi) / 2
    query_radius = np.linalg.norm(cloth_hi - cloth_centers, axis=1) + radii.max() + 1e-8
    nearby = tree.query_ball_point(cloth_centers, query_radius)
    for index, candidate in enumerate(nearby):
        if not candidate:
            continue
        ids = np.asarray(candidate)
        intersects = np.all(hi[ids, :2] >= cloth_lo[index], axis=1) & np.all(
            lo[ids, :2] <= cloth_hi[index], axis=1
        )
        ids = ids[intersects]
        if len(ids):
            face = faces[index]
            if front[face[0]]:
                z[face] = np.maximum(z[face], hi[ids, 2].max() + clearance)
            else:
                z[face] = np.minimum(z[face], lo[ids, 2].min() - clearance)
    return z


def _arm_slices(body, faces, mid_x, side, height):
    """Highest connected arm section in planes perpendicular to world X."""
    tri = body[faces]
    lo, hi = tri[..., 0].min(axis=1), tri[..., 0].max(axis=1)
    lateral = (side * (body[:, 0] - mid_x)).max()
    samples = []
    for r in np.arange(0.085 * height, lateral - 0.005 * height, 0.006 * height):
        x = mid_x + side * r
        cut = tri[(lo < x) & (hi >= x)]
        nxt = np.roll(cut, -1, axis=1)
        cross = (cut[..., 0] < x) != (nxt[..., 0] < x)
        a, b = cut[cross], nxt[cross]
        if not len(a):
            continue
        t = (x - a[:, 0]) / (b[:, 0] - a[:, 0])
        yz = (a[:, 1:] + t[:, None] * (b[:, 1:] - a[:, 1:])).reshape(-1, 2, 2)
        ymax, ymin = yz[..., 0].max(axis=1), yz[..., 0].min(axis=1)
        top = bottom = ymax.max()
        for idx in np.argsort(-ymax):
            if ymax[idx] < bottom - 1e-6:
                break
            bottom = min(bottom, ymin[idx])
        # Medial cuts intersect the trunk. Only the separated arm supplies
        # the radius and centerline used to dress its sleeve.
        if top - bottom > 0.17 * height or bottom < body[:, 1].min() + 0.35 * height:
            continue
        ring = yz[ymax >= bottom - 1e-6].reshape(-1, 2)
        center = (ring.min(axis=0) + ring.max(axis=0)) * 0.5
        radii = np.maximum((ring.max(axis=0) - ring.min(axis=0)) * 0.5, 0.001)
        # Circumscribe the measured skin contour, including noncircular sections.
        radii *= np.linalg.norm((ring - center) / radii, axis=1).max()
        samples.append([r, *center, *radii])
    if len(samples) < 3:
        raise ValueError(
            "Cannot locate separated arm cross sections in the supplied A-pose"
        )
    samples = np.array(samples)
    # Medial cuts through the axilla can appear as a narrow column even
    # when their lower endpoint is still on the flank. The arm centerline
    # descends from its highest section toward the hand on both sides.
    arm = samples[np.argmax(samples[:, 1]) :]
    if len(arm) < 2:
        raise ValueError("A-pose arm centerline does not extend beyond the shoulder")
    return arm


def _wrap_sleeves(panels, placed, body, faces, mid_x, height, clearance):
    labels, rest = panels.labels, panels.rest_xy
    for side_name, side in (("left", -1), ("right", 1)):
        front_label = f"sleeve_{side_name}_front"
        front_ids = np.flatnonzero(labels == front_label)
        if not len(front_ids):
            continue
        # The supported two-piece sleeves have four corners. Recover cap
        # versus cuff from the actual armhole stitches and their 2D endpoints.
        a, b = panels.stitches.T
        sleeve_end = np.r_[
            b[(labels[a] == "front") & (labels[b] == front_label)],
            a[(labels[b] == "front") & (labels[a] == front_label)],
        ]
        cap = rest[sleeve_end]
        upper, lower = cap[cap[:, 1].argmax()], cap[cap[:, 1].argmin()]
        sewn = np.char.startswith(labels, f"sleeve_{side_name}_")
        # The remaining two corners of each straight-sided panel delimit its cuff.
        corners = front_ids[ConvexHull(rest[front_ids]).vertices]
        cuff = rest[corners[~np.isin(corners, sleeve_end)]]
        if len(cuff) != 2:
            raise ValueError(f"Expected two open-cuff endpoints on {front_label}")
        cuff_upper, cuff_lower = cuff[cuff[:, 1].argmax()], cuff[cuff[:, 1].argmin()]
        ids = np.flatnonzero(sewn)
        xy = rest[ids]
        along = cuff_upper - upper
        across = lower - upper
        twist = cuff_lower - cuff_upper - across
        uv = np.linalg.solve(np.column_stack((along, across)), (xy - upper).T).T
        for _ in range(5):
            u, v = uv.T
            residual = xy - (
                upper
                + u[:, None] * along
                + v[:, None] * across
                + (u * v)[:, None] * twist
            )
            jac = np.stack(
                (along + v[:, None] * twist, across + u[:, None] * twist), axis=-1
            )
            uv += np.linalg.solve(jac, residual[..., None])[..., 0]
        u, v = uv.clip(0, 1).T
        sections = _arm_slices(body, faces, mid_x, side, height)
        centerline = sections[:, :3]
        s = np.r_[0.0, np.linalg.norm(np.diff(centerline, axis=0), axis=1).cumsum()]
        sleeve_length = 0.5 * (
            np.linalg.norm(along) + np.linalg.norm(cuff_lower - lower)
        )
        # The root ring starts where the upper arm separates from the torso.
        # Tilt distal rings partway toward the arm-normal plane to retain
        # enclosure across the oblique cut of the cuff.
        d = np.minimum(u * sleeve_length, s[-1])
        r, cy, cz, ry, rz = (np.interp(d, s, col) for col in sections.T)
        tangent = np.gradient(centerline[:, :2], s, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        dx, dy = (np.interp(d, s, col) for col in tangent.T)
        dx = np.maximum(dx, 0.25)
        radius = ry * dx + clearance + 0.002
        theta = np.pi * v
        front_sign = np.where(labels[ids] == front_label, 1.0, -1.0)
        tilt = 0.35 * np.minimum(u * 3.0, 1.0)
        offset = radius * np.cos(theta)
        placed[ids] = np.column_stack(
            (
                mid_x + side * (r - tilt * dy * offset),
                cy + (tilt * dx + (1 - tilt) / dx) * offset,
                cz + (rz + clearance + 0.002) * np.sin(theta) * front_sign,
            )
        )
        # Carry each cap's displacement smoothly into its bodice chart. The
        # sewn boundary starts coincident, without a jump in adjacent edges.
        for bodice, sleeve_label in (
            ("front", front_label),
            ("back", f"sleeve_{side_name}_back"),
        ):
            pairs = np.vstack(
                (
                    panels.stitches[
                        (labels[a] == bodice) & (labels[b] == sleeve_label)
                    ],
                    panels.stitches[
                        (labels[b] == bodice) & (labels[a] == sleeve_label)
                    ][:, ::-1],
                )
            )
            root_ids, arm_ids = pairs.T
            bodice_ids = np.flatnonzero(labels == bodice)
            unit = lower - upper
            tau = np.clip((rest[bodice_ids] - upper) @ unit / (unit @ unit), 0, 1)
            distance = np.linalg.norm(
                rest[bodice_ids] - upper - tau[:, None] * unit, axis=1
            )
            root_t = (rest[root_ids] - upper) @ unit / (unit @ unit)
            order = np.argsort(root_t)
            shift = placed[arm_ids] - placed[root_ids]
            delta = np.column_stack(
                [np.interp(tau, root_t[order], col[order]) for col in shift.T]
            )
            weight = np.clip(1 - distance / (0.045 * height), 0, 1)
            placed[bodice_ids] += delta * (weight**2 * (3 - 2 * weight))[:, None]
    return placed


def place_panels(panels, body_vertices, body_faces, clearance=0.004):
    """Fit the flat-lay initialization to the A-pose without altering rest lengths.

    The upper silhouette locates the shoulders. Measured arm cross-sections
    locate each sleeve, with its two half-panels joined around the arm.
    """
    body = np.asarray(body_vertices, dtype=float)
    body_faces = np.asarray(body_faces, dtype=np.int32)
    if body.ndim != 2 or body.shape[1] != 3 or not np.all(np.isfinite(body)):
        raise ValueError("A-pose vertices must be finite xyz coordinates")
    if clearance <= 0 or not np.isfinite(clearance):
        raise ValueError("Placement clearance must be positive and finite")
    height = np.ptp(body[:, 1])
    mid_x = np.median(body[body[:, 1] > body[:, 1].max() - height * 0.08, 0])
    waist = _torso_width(body, body_faces, body[:, 1].min() + 0.56 * height, mid_x)
    rest = panels.rest_xy
    front = np.char.endswith(panels.labels.astype(str), "front")
    torso = rest[panels.labels == "front"]
    if not len(torso):
        raise ValueError("Placement requires a front bodice in flat-lay coordinates")
    a, b = panels.stitches.T
    bodice_stitch = ((panels.labels[a] == "front") & (panels.labels[b] == "back")) | (
        (panels.labels[a] == "back") & (panels.labels[b] == "front")
    )
    shoulder_height = torso[:, 1].max() - 0.13 * np.ptp(torso[:, 1])
    shoulder_stitch = bodice_stitch & (rest[a, 1] >= shoulder_height)
    sides = rest[a[bodice_stitch & ~shoulder_stitch]]
    if not len(sides):
        raise ValueError("Both side seams are needed for bodice placement")
    flat_half_chest = abs(sides[sides[:, 1] == sides[:, 1].max(), 0]).max()
    x_scale = (waist / 2 + 0.032 * height) / min(0.25, flat_half_chest)
    x = rest[:, 0] * x_scale + mid_x
    cuts = np.linspace(body[:, 0].min(), body[:, 0].max(), 221)
    body_top = _upper_outline(body[:, :2], body_faces, cuts)
    neck = 0.064 * height
    # The column through the head would put the neckline on the scalp.
    # Interpolate between the two trapezius contours across that column.
    shoulder = abs(cuts - mid_x) >= neck
    shoulder_points = rest[a[shoulder_stitch]]
    if len(shoulder_points) < 4:
        raise ValueError("Both shoulder seams are needed for A-pose placement")
    reference = list(shoulder_points)
    for side in ("left", "right"):
        sleeve = rest[panels.labels == f"sleeve_{side}_front"]
        if len(sleeve):
            reference.append(sleeve[np.argmax(abs(sleeve[:, 0]))])
    reference = np.asarray(sorted(reference, key=lambda v: v[0]))
    top_flat = np.interp(rest[:, 0], reference[:, 0], reference[:, 1])
    # Ignore armholes, hem and cuff when following the upper arm contour.
    # Their cut edges can reach much farther laterally than the shoulders.
    sample_x = np.clip(rest[:, 0], reference[0, 0], reference[-1, 0]) * x_scale + mid_x
    top = np.interp(sample_x, cuts[shoulder], body_top[shoulder])
    depth = (top_flat - rest[:, 1]) * height / 1.70
    y = top + 0.020 * height - depth
    # Front-to-back seams must close around the silhouette, including the
    # underside of both arms. Open extra room in the cut only during placement.
    # This leaves the material rest mesh and all its target lengths intact.
    pixel = height / 600
    origin = body[:, :2].min(axis=0) - 4 * pixel
    extent = np.ceil((body[:, :2].max(axis=0) - origin) / pixel).astype(int) + 5
    silhouette = np.zeros(tuple(extent[::-1]), dtype=np.uint8)
    pixels = np.rint((body[:, :2] - origin) / pixel).astype(np.int32)
    for triangle in pixels[body_faces]:
        cv2.fillConvexPoly(silhouette, triangle, 1)
    silhouette = cv2.dilate(silhouette, np.ones((5, 5), dtype=np.uint8))
    seams = a[front[a] != front[b]]
    allowance = np.minimum(depth, 0.135 * height)
    best, best_count = y, len(seams) + 1
    for ease in np.linspace(0.0, 1.0, 21):
        candidate = y - ease * allowance
        pts = np.column_stack((x[seams], candidate[seams]))
        col, row = np.rint((pts - origin) / pixel).astype(int).T
        valid = (col >= 0) & (col < extent[0]) & (row >= 0) & (row < extent[1])
        count = int(silhouette[row[valid], col[valid]].sum())
        if count < best_count:
            best, best_count = candidate, count
        if count == 0:
            break
    xy = np.column_stack((x, best))
    z = _enclose_projected_faces(xy, front, panels.faces, body, body_faces, clearance)
    # Adjacent pieces on the same side share a conservative depth at the armhole.
    for a, b in panels.stitches:
        if front[a] == front[b]:
            z[a] = z[b] = max(z[a], z[b]) if front[a] else min(z[a], z[b])
    return _wrap_sleeves(
        panels, np.column_stack((xy, z)), body, body_faces, mid_x, height, clearance
    )
