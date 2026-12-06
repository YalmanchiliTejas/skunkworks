"""GarmentCodeData geometry in metres; edge controls are offsets from their near endpoint.

[0:2] start, [2:4] delta, [4:6] C1-start, [6:8] C2-end, [8] curve
type, [9:12] exact SVG radius/large-arc/sweep, [12:15] translation,
[15:21] first two matrix columns, [21] activity. A single polynomial cubic
cannot represent a circle exactly, so circle edges retain native arc data.
"""

from __future__ import annotations

import warnings

import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

FEATURE_DIM = 22
STRAIGHT, QUADRATIC, CUBIC, CIRCLE = range(4)
_TYPES = {"quadratic": QUADRATIC, "cubic": CUBIC, "circle": CIRCLE}


X0_LIMIT = 6.0


def x0_norm_stats(shard_stats):
    """Keep discrete values reachable when a rare category is more than six std from its mean."""
    mean = shard_stats["mean"]
    std = shard_stats["std"].clone()
    for feature, maximum in ((8, CIRCLE), (10, 1), (11, 1)):
        span = torch.maximum(mean[feature].abs(), (maximum - mean[feature]).abs())
        std[feature] = torch.maximum(std[feature], span / X0_LIMIT)
    return {"mean": mean, "std": std}


def panel_permutation(tokens, panel_order, generator=None):
    """Return the old slot for each new slot; the input is in physical units."""
    active = tokens[..., -1] > 0.5
    panels = active.any(dim=2)
    if panel_order == "shuffle_active":
        priority = torch.rand(panels.shape, device=tokens.device, generator=generator)
        return priority.masked_fill(~panels, float("inf")).argsort(dim=1, stable=True)
    if panel_order != "spatial_sort":
        raise ValueError(f"Unknown panel order {panel_order!r}")

    # Placement is repeated on valid edges. Padding can appear anywhere in a row.
    first = active.long().argmax(dim=2)
    translation = (
        tokens[..., 12:15]
        .gather(2, first[:, :, None, None].expand(-1, -1, 1, 3))
        .squeeze(2)
        .masked_fill(~panels[..., None], 0)
    )
    tx, ty, tz = translation.unbind(-1)
    # Stable passes from least to most significant yield (-ty, -tz, tx, original slot).
    order = tx.argsort(dim=1, stable=True)
    for key in (-tz, -ty, (~panels).long()):
        order = order.gather(1, key.gather(1, order).argsort(dim=1, stable=True))
    return order


def normalize_tokens(raw, stats):
    """Normalize active geometry in its stored units; padding is exactly zero."""
    active = raw[..., -1:] > 0.5
    geom = (raw[..., :-1] - stats["mean"][:-1].to(raw)) / stats["std"][:-1].to(raw)
    return torch.cat((geom.masked_fill(~active, 0.0), active.to(raw)), dim=-1)


def denormalize_tokens(clean, stats):
    """Reverse shard statistics into raw edge units. Activity is an unscaled channel."""
    geom = clean[..., :-1] * stats["std"][:-1].to(clean) + stats["mean"][:-1].to(clean)
    return torch.cat((geom, clean[..., -1:]), dim=-1)


def _perp(vec):
    return np.array([-vec[1], vec[0]])


def _arc(delta, radius, large, sweep):
    """SVG endpoint-to-centre conversion, with start at zero."""
    chord = np.linalg.norm(delta)
    radius = max(float(radius), chord * 0.5)
    half_angle = np.arcsin(min(1.0, chord / (2 * radius)))
    angle = 2 * (np.pi - half_angle if large else half_angle)
    angle *= 1 if sweep else -1
    height = np.sqrt(max(0.0, (radius - chord * 0.5) * (radius + chord * 0.5)))
    center = delta * 0.5 + (1 if sweep != large else -1) * (height / chord) * _perp(
        delta
    )
    return center, angle


def _edge_vector(panel, index, units):
    edge = panel["edges"][index]
    a, b = edge["endpoints"]
    start = np.asarray(panel["vertices"][a], dtype=float) / units
    end = np.asarray(panel["vertices"][b], dtype=float) / units
    delta = end - start
    chord = np.linalg.norm(delta)
    if chord <= 1e-12:
        raise ValueError(f"Zero-length chord on edge {index}")
    token = np.zeros(FEATURE_DIM, dtype=np.float64)
    token[:2], token[2:4] = start, delta
    token[-1] = 1
    curve = edge.get("curvature")
    if curve is None:
        token[4:6], token[6:8] = delta / 3.0, -delta / 3.0
        return token
    if isinstance(curve, list):  # legacy quadratic form
        curve = {"type": "quadratic", "params": [curve]}
    kind = curve["type"]
    if kind not in _TYPES:
        raise ValueError(f"Unsupported curvature type {kind!r} on edge {index}")
    token[8] = _TYPES[kind]
    params = np.asarray(curve["params"], dtype=float)
    if kind == "circle":
        radius, large, sweep = params
        if radius <= 0 or large not in (0, 1) or sweep not in (0, 1):
            raise ValueError(f"Invalid SVG circular arc {params} on edge {index}")
        radius /= units
        token[9:12] = radius, large, sweep
        center, angle = _arc(delta, radius, bool(large), bool(sweep))
        tangent_factor = 4 / 3 * np.tan(angle / 4)
        token[4:6] = tangent_factor * _perp(-center)
        token[6:8] = -tangent_factor * _perp(delta - center)
    else:
        expected = (1 if kind == "quadratic" else 2, 2)
        if params.shape != expected:
            raise ValueError(f"{kind} needs control points of shape {expected}")
        offsets = params @ np.stack([delta, _perp(delta)])
        if kind == "quadratic":
            token[4:6] = 2 / 3 * offsets[0]
            token[6:8] = 2 / 3 * (offsets[0] - delta)
        else:
            token[4:6], token[6:8] = offsets[0], offsets[1] - delta
    return token


def sample_edge(panel, edge_index, units_in_meter, fractions):
    """Evaluate a native GarmentCode boundary at parameter fractions; returns xy metres."""
    row = _edge_vector(panel, edge_index, units_in_meter)
    t = np.asarray(fractions, dtype=float)[..., None]
    start, delta = row[:2], row[2:4]
    if row[8] == CIRCLE:
        radius, large, sweep = row[9:12]
        center, angle = _arc(delta, radius, bool(large), bool(sweep))
        # 1-cos(x) as 2*sin(x/2)^2 is stable for shallow arcs.
        return (
            start
            + 2 * np.sin(t * angle / 2) ** 2 * center
            - np.sin(t * angle) * _perp(center)
        )
    if row[8] == STRAIGHT:
        return start + t * delta
    return (
        start
        + 3 * (1 - t) ** 2 * t * row[4:6]
        + 3 * (1 - t) * t**2 * (delta + row[6:8])
        + t**3 * delta
    )


def tokenize_spec(spec, max_panels=24, max_edges_per_panel=20):
    """Encode an instantiated pattern, retaining its panel order and ring traversal."""
    pattern = spec["pattern"]
    panels = pattern["panels"]
    names = pattern.get("panel_order") or list(panels)
    if set(panels) != set(names) or len(panels) != len(names):
        raise ValueError("panel_order must list every panel exactly once")
    if not panels or len(names) > max_panels:
        raise ValueError(f"Pattern has {len(names)} panels (capacity {max_panels})")
    props = spec.get("properties", {})
    units = float(props.get("units_in_meter", 100.0))
    if (
        not np.isfinite(units)
        or units <= 0
        or props.get("curvature_coords", "relative") != "relative"
    ):
        raise ValueError(
            "Expected positive units_in_meter and relative curvature coordinates"
        )
    tokens = np.zeros((max_panels, max_edges_per_panel, FEATURE_DIM), dtype=np.float32)
    panel_ids = {name: i for i, name in enumerate(names)}
    for i, name in enumerate(names):
        panel = panels[name]
        edges = panel["edges"]
        if not 2 <= len(edges) <= max_edges_per_panel:
            raise ValueError(
                f"Panel {name!r} has {len(edges)} edges (capacity {max_edges_per_panel})"
            )
        starts = [e["endpoints"][0] for e in edges]
        ends = [e["endpoints"][1] for e in edges]
        if (
            ends != starts[1:] + starts[:1]
            or min(starts) < 0
            or max(starts) >= len(panel["vertices"])
        ):
            raise ValueError(
                f"Panel {name!r} edges must trace an ordered closed boundary"
            )
        mat = Rotation.from_euler(
            "XYZ", panel.get("rotation", [0, 0, 0]), degrees=True
        ).as_matrix()
        rows = tokens[i, : len(edges)]
        for j in range(len(edges)):
            rows[j] = _edge_vector(panel, j, units)
        rows[:, 12:15] = (
            np.asarray(panel.get("translation", [0, 0, 0]), dtype=float) / units
        )
        rows[:, 15:21] = mat[:, :2].T.reshape(6)
    if not np.isfinite(tokens).all():
        raise ValueError("Nonfinite edge tokens or panel placement")
    count = max_panels * max_edges_per_panel
    seams = np.zeros((count, count), dtype=bool)
    flips = np.zeros_like(seams)
    sewn = set()
    for stitch in pattern.get("stitches", []):
        if len(stitch) != 2 and not (len(stitch) == 3 and stitch[2] == "right_wrong"):
            raise ValueError(f"Unknown stitch orientation: {stitch!r}")
        refs = []
        for endpoint in stitch[:2]:
            name, j = endpoint["panel"], endpoint["edge"]
            if name not in panels or not 0 <= j < len(panels[name]["edges"]):
                raise ValueError(f"Unknown stitch endpoint: {endpoint!r}")
            k = panel_ids[name] * max_edges_per_panel + j
            if k in sewn:
                raise ValueError(f"Edge occurs in more than one stitch: {endpoint!r}")
            sewn.add(k)
            refs.append(k)
        a, b = refs
        seams[a, b] = seams[b, a] = True
        flips[a, b] = flips[b, a] = len(stitch) == 2
    return {
        "edge_tokens": torch.from_numpy(tokens),
        "panel_mask": torch.arange(max_panels) < len(names),
        "stitches": torch.from_numpy(seams),
        "flips": torch.from_numpy(flips),
        "panel_names": list(names),
    }


def _numpy(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        if value.dtype == torch.bfloat16:
            value = value.float()
        return value.numpy()
    return np.asarray(value)


def _rotation_angles(columns):
    first, second = columns.reshape(2, 3).copy()
    if np.linalg.norm(first) < 1e-8:
        first = np.array([1.0, 0.0, 0.0])
    first /= np.linalg.norm(first)
    second -= np.dot(second, first) * first
    if np.linalg.norm(second) < 1e-8:
        # A degenerate network prediction still decodes to a well-defined proper rotation.
        basis = np.eye(3)[np.argmin(np.abs(first))]
        second = basis - basis.dot(first) * first
    second /= np.linalg.norm(second)
    rotation = Rotation.from_matrix(
        np.column_stack([first, second, np.cross(first, second)])
    )
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Gimbal lock detected", category=UserWarning
        )
        return rotation.as_euler("XYZ", degrees=True).tolist()


def _decode_edge(row, j, vertices):
    n = len(vertices)
    delta = vertices[(j + 1) % n] - vertices[j]
    chord = np.linalg.norm(delta)
    if chord <= 1e-12:
        raise ValueError("Panel has a collapsed edge after loop closure")
    edge = {"endpoints": [j, (j + 1) % n]}
    kind = int(np.clip(np.rint(row[8]), STRAIGHT, CIRCLE))
    if kind == STRAIGHT:
        return edge, chord
    if kind == CIRCLE:
        radius = max(row[9], chord / 2)
        large, sweep = (row[10:12] >= 0.5).astype(int).tolist()
        edge["curvature"] = {"type": "circle", "params": [radius * 100, large, sweep]}
        _, angle = _arc(delta, radius, large, sweep)
        return edge, radius * abs(angle)
    c1, c2 = row[4:6], delta + row[6:8]
    axes = np.stack([delta, _perp(delta)]) / chord**2
    if kind == QUADRATIC:
        # Both degree-elevated handles estimate the same quadratic control.
        control = (1.5 * c1 + delta + 1.5 * row[6:8]) * 0.5
        edge["curvature"] = {"type": "quadratic", "params": [(axes @ control).tolist()]}
        c1, c2 = 2 / 3 * control, delta / 3 + 2 / 3 * control
    else:
        edge["curvature"] = {
            "type": "cubic",
            "params": [(axes @ c1).tolist(), (axes @ c2).tolist()],
        }
    return edge, _bezier_length(delta, c1, c2)


def _bezier_length(delta, c1, c2):
    # Gauss-Legendre integration of speed for the stitch-length gate.
    speed = 3 * (
        (1 - _QUAD_T) ** 2 * c1
        + 2 * (1 - _QUAD_T) * _QUAD_T * (c2 - c1)
        + _QUAD_T**2 * (delta - c2)
    )
    return np.dot(_QUAD_W, np.linalg.norm(speed, axis=1))


_nodes, _weights = np.polynomial.legendre.leggauss(24)
_QUAD_T, _QUAD_W = (_nodes[:, None] + 1) * 0.5, _weights * 0.5


def native_edge_length(panel, index, units):
    """Curve length in metres under the same quadrature used for seam matching."""
    row = _edge_vector(panel, index, units)
    delta = row[2:4]
    if row[8] == STRAIGHT:
        return np.linalg.norm(delta)
    if row[8] == CIRCLE:
        radius, large, sweep = row[9:12]
        _, angle = _arc(delta, radius, large, sweep)
        return max(radius, np.linalg.norm(delta) / 2) * abs(angle)
    return _bezier_length(delta, row[4:6], delta + row[6:8])


def _mutual_pairs(scores, eligible):
    """Iteratively accept disjoint reciprocal best choices. Ties follow edge order."""
    upper = np.triu(eligible, k=1)
    scores = np.where(upper | upper.T, scores, -np.inf)
    pairs = []
    idx = np.arange(len(scores))
    while True:
        best = scores.argmax(axis=1)
        left = idx[(idx < best) & (best[best] == idx) & np.isfinite(scores[idx, best])]
        if not len(left):
            return pairs
        right = best[left]
        pairs.extend(zip(left, right))
        matched = np.r_[left, right]
        scores[matched, :] = scores[:, matched] = -np.inf


def _world_edges(panels):
    points = []
    for panel in panels.values():
        rotation = Rotation.from_euler("XYZ", panel["rotation"], degrees=True)
        translation = np.asarray(panel["translation"]) / 100
        for j in range(len(panel["edges"])):
            xy = sample_edge(panel, j, 100, [0, 0.5, 1])
            points.append(
                rotation.apply(np.column_stack((xy, np.zeros(3)))) + translation
            )
    return np.asarray(points)


def _predicted_seams(prob, lengths, panels, slots, diagnostics):
    if not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
        raise ValueError("stitch_probs must contain finite probabilities in [0,1]")
    prob = (prob + prob.T) * 0.5
    start, mid, end = _world_edges(panels).transpose(1, 0, 2)
    forward = cdist(start, start) + cdist(end, end)
    cross = cdist(start, end)
    backward = cross + cross.T
    reverse = backward <= forward
    distance = (np.minimum(forward, backward) + cdist(mid, mid)) / 3
    ratio = np.asarray(lengths)[:, None] / np.asarray(lengths)[None, :]
    different = slots[:, None] != slots[None, :]
    # Native single-panel darts keep their neural length gate.
    valid = np.where(
        different,
        (distance <= 0.18) & (ratio >= 0.70) & (ratio <= 1.43),
        (ratio >= 0.75) & (ratio <= 1.33),
    )
    neural = prob >= 0.5
    pairs = _mutual_pairs(prob, neural & valid)
    unmatched = np.ones(len(prob), dtype=bool)
    for a, b in pairs:
        unmatched[[a, b]] = False
    tangents = end - start
    chords = np.linalg.norm(tangents, axis=1)
    tangents /= chords[:, None]
    alignment = np.abs(tangents @ tangents.T)
    # Short adjacent hem segments can pass both absolute distance and angle gates.
    # Require their projected spans to overlap along both chord directions.
    centers = (start + end) / 2
    projected = tangents @ centers.T
    offset = np.abs(projected - projected.diagonal()[:, None])
    span = alignment * chords[None, :]
    overlap = offset <= np.maximum(chords[:, None], span) / 2
    rescue = (
        overlap
        & overlap.T
        & different
        & unmatched[:, None]
        & unmatched[None, :]
        & (ratio >= 0.75)
        & (ratio <= 1.33)
        & (alignment >= 0.70)
        & (
            ((distance <= 0.08) & (prob >= 0.08))
            | ((distance <= 0.045) & (prob >= 0.02))
        )
    )
    similarity = np.minimum(ratio, 1 / ratio)
    score = prob * similarity * alignment * np.exp(-distance / 0.045)
    rescued = _mutual_pairs(score, rescue)
    if diagnostics is not None:
        diagnostics["pruned_stitches"] = sum(
            not valid[a, b] for a, b in _mutual_pairs(prob, neural)
        )
        diagnostics["rescued_stitches"] = len(rescued)
    return [(a, b, reverse[a, b]) for a, b in pairs + rescued]


def detokenize_to_spec(
    edge_tokens,
    stitch_probs,
    panel_mask,
    flip_probs=None,
    panel_names=None,
    *,
    repair_crossings=True,
    diagnostics=None,
):
    """Decode raw (unnormalized) metres to an instantiated centimetre GarmentCode spec.

    Supply boolean adjacency from tokenize_spec for lossless label round trips,
    and floating-point probabilities for inference. Ground-truth gathered seams
    legitimately violate the generated-seam length tolerance.
    """
    tokens = np.asarray(_numpy(edge_tokens), dtype=np.float64)
    mask = _numpy(panel_mask).astype(bool)
    if (
        tokens.ndim != 3
        or tokens.shape[-1] != FEATURE_DIM
        or mask.shape != tokens.shape[:1]
    ):
        raise ValueError("Expected edge_tokens [M,N,FEATURE_DIM] and panel_mask [M]")
    m, n = tokens.shape[:2]
    graph = _numpy(stitch_probs)
    flips = None if flip_probs is None else _numpy(flip_probs)
    if graph.shape != (m * n, m * n) or (
        flips is not None and flips.shape != graph.shape
    ):
        raise ValueError("Stitch and flip arrays must be [M*N,M*N]")
    panels, lengths, ids, endpoints = {}, [], [], []
    for i in np.flatnonzero(mask):
        active = np.flatnonzero(tokens[i, :, -1] >= 0.5)
        rows = tokens[i, active]
        if len(rows) < 2 or not np.isfinite(rows).all():
            raise ValueError(f"Active panel {i} has an invalid boundary")
        name = panel_names[i] if panel_names is not None else f"panel_{len(panels)}"
        if name in panels:
            raise ValueError(f"Duplicate panel name {name!r}")
        # Project disagreeing copies of each vertex to the least-squares shared endpoint.
        vertices = (rows[:, :2] + np.roll(rows[:, :2] + rows[:, 2:4], 1, axis=0)) / 2.0
        edges = []
        for j, old_j in enumerate(active):
            edge, length = _decode_edge(rows[j], j, vertices)
            lengths.append(length)
            edges.append(edge)
            ids.append(i * n + old_j)
            endpoints.append({"panel": name, "edge": j})
        panels[name] = {
            "vertices": (100 * vertices).tolist(),
            "edges": edges,
            "translation": (100 * rows[:, 12:15].mean(axis=0)).tolist(),
            "rotation": _rotation_angles(rows[:, 15:21].mean(axis=0)),
        }
    if not panels:
        raise ValueError("Decoded garment has no active panels")
    prob = graph[np.ix_(ids, ids)]
    if diagnostics is not None:
        diagnostics.update(
            panel_count=len(panels), pruned_stitches=0, rescued_stitches=0
        )
    if graph.dtype == np.bool_:
        if (
            not np.array_equal(prob, prob.T)
            or np.diag(prob).any()
            or (prob.sum(axis=1) > 1).any()
            or prob.sum() != np.count_nonzero(graph)
        ):
            raise ValueError("Invalid ground-truth stitch graph")
        seams = [
            (
                a,
                b,
                flips is None
                or (float(flips[ids[a], ids[b]]) + float(flips[ids[b], ids[a]])) / 2
                >= 0.5,
            )
            for a, b in np.argwhere(np.triu(prob, k=1))
        ]
    else:
        seams = _predicted_seams(
            prob, lengths, panels, np.asarray(ids) // n, diagnostics
        )
    stitches = []
    for a, b, reverse in seams:
        stitch = [endpoints[a], endpoints[b]]
        if not reverse:
            stitch.append("right_wrong")
        stitches.append(stitch)
    spec = {
        "pattern": {
            "panels": panels,
            "panel_order": list(panels),
            "stitches": stitches,
        },
        "properties": {
            "units_in_meter": 100,
            "normalized_edge_loops": True,
            "normalize_panel_translation": False,
            "curvature_coords": "relative",
        },
        "parameters": {},
        "parameter_order": [],
    }

    if repair_crossings and graph.dtype != np.bool_:
        from .stage2_adapter import repair_predicted_spec

        return repair_predicted_spec(spec)
    return spec
