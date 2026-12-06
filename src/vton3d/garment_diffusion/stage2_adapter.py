"""Convert native GarmentCode curves and oriented seams to Stage 3's polygon schema."""

from collections import Counter
from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation

from vton3d.schemas import PatternSpec
from vton3d.stage3_drape.build_panels import triangulate_panels

from .tokenizer import native_edge_length, sample_edge


def _check_coordinates(points):
    if not np.isfinite(points).all() or np.any(np.abs(points) > 2.5):
        raise ValueError("Garment panel coordinates exceed the finite ±2.5 m domain")


class BoundaryCrossing(ValueError):
    def __init__(self, panel, edge_pair):
        self.panel = panel
        self.edge_pair = edge_pair
        super().__init__(
            f"Panel contains intersecting boundary segments: {panel}, edges {edge_pair}"
        )


def _reject_crossings(vertices, panel, owners):
    """Reject strict crossings before Stage 3 ear clipping on the same polygon."""
    xy = np.asarray(vertices)
    ends = np.roll(xy, -1, axis=0)
    delta = ends - xy

    def orient(dx, vec):
        return dx[..., 0] * vec[..., 1] - dx[..., 1] * vec[..., 0]

    # In typical invalid predictions this exits on the first chunk. Chunking also
    # bounds memory for curved panels with hundreds of polygon segments.
    index = np.arange(len(xy))
    for start in range(0, len(xy), 64):
        i = index[start : start + 64, None]
        j = index[None, :]
        valid = (j > i + 1) & ((i != 0) | (j != len(xy) - 1))
        a, b, d = xy[i], ends[i], delta[i]
        ab1, ab2 = orient(d, xy - a), orient(d, ends - a)
        cd1, cd2 = orient(delta, a - xy), orient(delta, b - xy)
        hit = valid & (ab1 * ab2 < 0) & (cd1 * cd2 < 0)
        if hit.any():
            left, right = np.unravel_index(hit.argmax(), hit.shape)
            raise BoundaryCrossing(panel, (owners[start + left], owners[right]))


def _edge_path(panel, index, units, tolerance, enforce_bounds=True):
    """Return a polyline lookup and a segment count with bounded sampled chord error."""
    if "curvature" not in panel["edges"][index]:
        points = sample_edge(panel, index, units, [0, 1])
        return points, np.array([0.0, 1.0]), 1
    points = sample_edge(panel, index, units, np.linspace(0, 1, 257))
    if enforce_bounds:
        _check_coordinates(points)
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if not np.isfinite(distance[-1]) or distance[-1] <= 0:
        raise ValueError("Degenerate curve length")
    distance /= distance[-1]
    for count in (2, 4, 8, 16, 32, 64, 128, 256):
        u = np.linspace(0.0, 1.0, count + 1)
        interp = np.column_stack(
            [np.interp(distance, u, np.interp(u, distance, col)) for col in points.T]
        )
        if np.linalg.norm(interp - points, axis=1).max() <= tolerance:
            return points, distance, count
    raise ValueError("Curve exceeds the requested polygon approximation tolerance")


def _polygonize(spec, tolerance_m, *, enforce_bounds=True):
    """Tessellate native edges at matching arc-length fractions and retain their ownership."""
    pattern = spec["pattern"]
    units = spec["properties"]["units_in_meter"]
    if not np.isfinite(units) or units <= 0:
        raise ValueError("units_in_meter must be finite and positive")
    if enforce_bounds:
        for panel in pattern["panels"].values():
            _check_coordinates(np.asarray(panel["vertices"], dtype=float) / units)
        if not pattern["stitches"]:
            raise ValueError("Pattern has no sewable edges")
    paths, counts, segments, panels = {}, {}, {}, {}
    for name, panel in pattern["panels"].items():
        for j in range(len(panel["edges"])):
            pts, u, n = _edge_path(panel, j, units, tolerance_m, enforce_bounds)
            paths[name, j] = pts, u
            counts[name, j] = n
    seams = []
    for seam in pattern["stitches"]:
        a, b = [(p["panel"], p["edge"]) for p in seam[:2]]
        if len(seam) != 2 and not (len(seam) == 3 and seam[2] == "right_wrong"):
            raise ValueError(f"Unsupported seam orientation {seam}")
        counts[a] = counts[b] = max(counts[a], counts[b])
        seams.append((a, b, len(seam) == 2))
    for name, panel in pattern["panels"].items():
        vertices, owners = [], []
        for j in range(len(panel["edges"])):
            key = name, j
            pts, distance = paths[key]
            n = counts[key]
            owners.extend([j] * n)
            u = np.arange(n) / n
            segments[key] = range(len(vertices), len(vertices) + n)
            vertices.extend(
                (
                    100
                    * np.column_stack([np.interp(u, distance, col) for col in pts.T])
                ).tolist()
            )
        _reject_crossings(vertices, name, owners)
        panels[name] = {
            "vertices": vertices,
            "edges": [
                {"endpoints": [j, (j + 1) % len(vertices)]}
                for j in range(len(vertices))
            ],
            "translation": (np.asarray(panel["translation"]) * 100 / units).tolist(),
            "rotation": panel["rotation"],
        }
    stitches = []
    for a, b, reverse in seams:
        opposite = segments[b][::-1] if reverse else segments[b]
        for i, j in zip(segments[a], opposite, strict=True):
            target = {"panel": b[0], "edge": j}
            if not reverse:
                target["same_direction"] = True
            stitches.append([{"panel": a[0], "edge": i}, target])
    return panels, stitches


def to_stage3_spec(spec, tolerance_m=0.001):
    """Tessellate matched boundaries at common arc-length fractions, preserving placement."""
    panels, stitches = _polygonize(spec, tolerance_m)
    pattern = spec["pattern"]
    return PatternSpec.model_validate(
        {
            "pattern": {
                "panels": panels,
                "stitches": stitches,
                "panel_order": pattern.get("panel_order") or list(panels),
            },
            "properties": {},
            "parameter_order": [],
            "parameters": {},
        }
    )


def repair_predicted_spec(spec, crossing=None):
    """Damp only handles implicated by a Stage 3 boundary crossing; preserve vertices and seams."""
    result = spec
    changes = Counter()
    while True:
        if crossing is None:
            try:
                _polygonize(result, 0.001, enforce_bounds=False)
                break
            except BoundaryCrossing as exc:
                crossing = exc
        if result is spec:
            result = deepcopy(spec)
        edges = result["pattern"]["panels"][crossing.panel]["edges"]
        changed = False
        for j in sorted(set(crossing.edge_pair)):
            key = crossing.panel, j
            curve = edges[j].get("curvature", {})
            if curve.get("type") not in ("quadratic", "cubic"):
                continue
            # Four local halvings retain at least 1/16 of the original handle
            # displacement. Bound total work on badly tangled predictions.
            if changes[key] >= 4 or sum(changes.values()) >= 16:
                raise crossing
            handles = np.array(curve["params"])
            chord = np.zeros_like(handles)
            chord[:, 0] = np.arange(1, len(handles) + 1) / (len(handles) + 1)
            curve["params"] = ((handles + chord) * 0.5).tolist()
            changes[key] += 1
            changed = True
        if not changed:
            raise crossing
        crossing = None

    if changes:
        # The matcher accepted the original curved lengths. A repair must still
        # satisfy its ratio test without removing or reassigning predicted seams.
        units = result["properties"]["units_in_meter"]
        panels = result["pattern"]["panels"]
        for a, b, *_ in result["pattern"]["stitches"]:
            keys = [(end["panel"], end["edge"]) for end in (a, b)]
            if not any(key in changes for key in keys):
                continue
            la, lb = [native_edge_length(panels[name], j, units) for name, j in keys]
            if not 0.75 <= la / lb <= 1.33:
                raise ValueError(
                    "Bezier repair violates the predicted seam length ratio"
                )
    return result


def validate_topology(spec):
    """Run the production Stage 3 triangulation and seam builder; raise on invalid geometry."""
    pattern = spec if isinstance(spec, PatternSpec) else to_stage3_spec(spec)
    mesh = triangulate_panels(pattern)
    if (
        not len(mesh.faces)
        or not len(mesh.stitches)
        or not np.isfinite(mesh.rest_xy).all()
    ):
        raise ValueError("Empty or nonfinite Stage 3 topology")
    return mesh


def build_placed_panels(spec):
    """Return Stage 3 connectivity and learned initial XYZ in the garment's Y-up metre frame.

    Body registration and XPBD anchoring belong to the downstream draping stage.
    """
    pattern = to_stage3_spec(spec)
    mesh = triangulate_panels(pattern)
    xyz = np.column_stack([mesh.rest_xy, np.zeros(len(mesh.rest_xy))])
    for name, panel in pattern.pattern.panels.items():
        select = mesh.labels == name
        rotation = Rotation.from_euler("XYZ", panel.rotation, degrees=True)
        xyz[select] = rotation.apply(xyz[select]) + np.asarray(panel.translation) / 100
    return mesh, xyz
