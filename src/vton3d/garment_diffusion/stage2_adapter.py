"""Convert native GarmentCode curves and oriented seams to Stage 3's polygon schema."""

import numpy as np
from scipy.spatial.transform import Rotation

from vton3d.schemas import PatternSpec
from vton3d.stage3_drape.build_panels import triangulate_panels

from .tokenizer import sample_edge


def _edge_path(panel, index, units, tolerance):
    """Return a polyline lookup and a segment count with bounded sampled chord error."""
    if "curvature" not in panel["edges"][index]:
        points = sample_edge(panel, index, units, [0, 1])
        return points, np.array([0.0, 1.0]), 1
    points = sample_edge(panel, index, units, np.linspace(0, 1, 257))
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    distance /= distance[-1]
    for count in (2, 4, 8, 16, 32, 64, 128, 256):
        u = np.linspace(0.0, 1.0, count + 1)
        interp = np.column_stack(
            [np.interp(distance, u, np.interp(u, distance, col)) for col in points.T]
        )
        if np.linalg.norm(interp - points, axis=1).max() <= tolerance:
            return points, distance, count
    raise ValueError("Curve exceeds the requested polygon approximation tolerance")


def to_stage3_spec(spec, tolerance_m=0.001):
    """Tessellate matched boundaries at common arc-length fractions, preserving placement."""
    pattern = spec["pattern"]
    units = spec["properties"]["units_in_meter"]
    paths, counts, segments, panels = {}, {}, {}, {}
    for name, panel in pattern["panels"].items():
        for j in range(len(panel["edges"])):
            pts, u, n = _edge_path(panel, j, units, tolerance_m)
            if not np.isfinite(pts).all() or np.max(np.abs(pts)) > 10:
                raise ValueError(
                    "Invalid garment panel coordinates (expected local metres)"
                )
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
        vertices = []
        for j in range(len(panel["edges"])):
            key = name, j
            pts, distance = paths[key]
            n = counts[key]
            u = np.arange(n) / n
            segments[key] = range(len(vertices), len(vertices) + n)
            vertices.extend(
                (
                    100
                    * np.column_stack([np.interp(u, distance, col) for col in pts.T])
                ).tolist()
            )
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


def validate_topology(spec):
    """Run the production Stage 3 triangulation and seam builder; raise on invalid geometry."""
    mesh = triangulate_panels(to_stage3_spec(spec))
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
