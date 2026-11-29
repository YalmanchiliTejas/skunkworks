"""Material-space stretch and body clearance at the exported garment vertices."""

import numpy as np


def measure_fit(rest_xy, faces, vertices, signed_distances):
    faces = np.asarray(faces)
    rest = np.asarray(rest_xy, dtype=np.float64)
    ease = 1000 * np.asarray(signed_distances, dtype=np.float64)
    edges = np.unique(
        np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0
    )
    a, b = edges.T
    length = np.linalg.norm(rest[a] - rest[b], axis=1)
    stretch = (np.linalg.norm(vertices[a] - vertices[b], axis=1) - length) / np.maximum(
        length, 1e-6
    )
    degree = np.bincount(edges.ravel(), minlength=len(rest))
    if (
        ease.shape != degree.shape
        or np.any(degree == 0)
        or not np.all(np.isfinite(ease))
    ):
        raise ValueError(
            "Fit metrics require a signed distance and incident edges at every cloth vertex"
        )
    strain = np.bincount(edges.ravel(), weights=np.repeat(stretch, 2)) / degree
    # Fraction of original fabric area, using one third of each incident triangle per vertex.
    u, v = (rest[faces[:, i]] - rest[faces[:, 0]] for i in (1, 2))
    double_area = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    tight = (strain > 0.04) & (ease < 6)
    stats = {
        "tight_area_fraction": float(
            np.average(tight[faces].mean(axis=1), weights=double_area)
        ),
        "p95_strain_pct": float(100 * np.percentile(strain, 95)),
        "mean_ease_mm": float(ease.mean()),
    }
    return strain, ease, stats



def hem_stretch_pct(panels, vertices):
    """Compare the lengths of both free hem edges to their sewn-pattern lengths."""
    rest = panels.rest_xy
    hem = np.zeros(len(rest), dtype=bool)
    for name in ("front", "back"):
        panel = panels.labels == name
        hem |= panel & np.isclose(rest[:, 1], rest[panel, 1].min(), atol=1e-7, rtol=0)
    edges = np.sort(panels.faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    candidates, counts = np.unique(edges[hem[edges].all(axis=1)], axis=0, return_counts=True)
    a, b = candidates[counts == 1].T
    if not len(a):
        raise ValueError("Pattern requires a horizontal open hem on its torso panels")
    flat = np.linalg.norm(rest[a] - rest[b], axis=1).sum()
    worn = np.linalg.norm(vertices[a] - vertices[b], axis=1).sum()
    return float(100 * (worn / flat - 1))
