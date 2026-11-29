"""Fit symmetric flat-lay sewing panels to one upright garment silhouette."""

import itertools

import cv2
import numpy as np

from vton3d.schemas import PatternSpec

from .keypoints import detect_keypoints, measure_keypoints

SIZE_FACTORS = {"XS": 0.88, "S": 0.94, "M": 1.0, "L": 1.07, "XL": 1.15}


def grade_factor(size, regular_shirt):
    if not regular_shirt and size in ("XS", "XL"):
        return {"XS": 0.89, "XL": 1.14}[size]
    return SIZE_FACTORS[size]


def _foreground_crop(mask):
    """Isolate the largest connected silhouette at its tight bounds."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        np.asarray(mask, dtype=np.uint8), connectivity=8
    )
    if count < 2:
        raise ValueError("Cannot measure an empty garment mask")
    index = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    left, top, width, height = stats[index, :4]
    shape = labels[top : top + height, left : left + width] == index
    if min(shape.shape) < 4:
        raise ValueError(
            "The garment foreground must span at least four pixels per axis"
        )
    return shape


def closest_template(mask, templates):
    """Compare upright front panel outlines in the same translation/scale-free frame."""
    extent = 128

    def normalize(outline):
        h, w = outline.shape
        scale = (extent - 2) / max(h, w)
        width, height = max(1, round(w * scale)), max(1, round(h * scale))
        small = cv2.resize(
            outline.astype(np.float32), (width, height), interpolation=cv2.INTER_AREA
        )
        canvas = np.zeros((extent, extent), dtype=bool)
        x, y = (extent - width) // 2, (extent - height) // 2
        canvas[y : y + height, x : x + width] = small >= 0.5
        return canvas

    target = normalize(_foreground_crop(mask))
    scores = {}
    for name, spec in templates.items():
        panels = [
            np.array(panel.vertices) * [1, -1]
            for key, panel in spec.pattern.panels.items()
            if key.endswith("front")
        ]
        xy = np.concatenate(panels)
        lo = xy.min(axis=0)
        scale = (extent - 1) / np.ptp(xy, axis=0).max()
        # Draw each front chart separately to form the flat-lay silhouette union.
        size = np.rint(np.ptp(xy, axis=0) * scale).astype(int) + 1
        outline = np.zeros(tuple(size[::-1]), dtype=np.uint8)
        for polygon in panels:
            cv2.fillPoly(outline, [np.rint((polygon - lo) * scale).astype(np.int32)], 1)
        candidate = normalize(outline)
        scores[name] = np.count_nonzero(candidate & target) / np.count_nonzero(
            candidate | target
        )
    return max(scores, key=scores.get)


def measure_silhouette(mask, spec, keypoints=None):
    """Widths and lengths in source pixels, independent of photograph padding."""
    # Short sleeves can hang across the same row as the upper torso.
    front = np.asarray(spec.pattern.panels["front"].vertices)
    sleeve = spec.pattern.panels.get("sleeve_right_front")
    if sleeve is not None:
        upper = np.asarray(sleeve.vertices)[[2, 3]]
        if np.linalg.norm(upper[1] - upper[0]) < 0.6 * np.ptp(front[:, 1]):
            return measure_keypoints(keypoints or detect_keypoints(mask))
    shape = _foreground_crop(mask)
    # Estimate the torso axis from foreground pixels near the hem. Restrict those
    # rows to the middle half-width so drooping or asymmetric cuffs have less leverage.
    h, w = shape.shape
    ys, xs = np.nonzero(shape)
    center_region = (xs >= 0.25 * w) & (xs <= 0.75 * w)
    lower = center_region & (ys >= np.quantile(ys[center_region], 0.75))
    center = int(np.median(xs[lower]))
    torso = abs(xs - center) <= max(1, 0.16 * w)
    top_row, hem_row = int(ys[torso].min()), int(ys[torso].max())
    length = max(1, hem_row - top_row + 1)

    def band_width(a, b, torso_only=True):
        widths = []
        for y in range(
            top_row + int(a * length), min(h, top_row + int(b * length) + 1)
        ):
            ids = np.flatnonzero(shape[y])
            if not len(ids):
                continue
            if torso_only:
                intervals = np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1)
                central = min(
                    intervals, key=lambda v: max(v[0] - center, center - v[-1], 0)
                )
                ids = central
            widths.append(ids[-1] - ids[0] + 1)
        if not widths:
            raise ValueError("Garment mask has no usable torso cross-section")
        return float(np.median(widths))

    front = np.asarray(spec.pattern.panels["front"].vertices)
    # Sample immediately below the selected template's armscye. A long A-line
    # skirt already flares well beyond bust width by 40% of shoulder-to-hem length.
    armhole = -front[2, 1] / np.ptp(front[:, 1])
    chest = band_width(armhole + 0.025, armhole + 0.065)
    shoulder = band_width(0.025, 0.06, torso_only=False)
    waist = band_width(0.59, 0.65)
    hem = band_width(0.94, 0.98)
    # Estimate shoulder-to-cuff reach from the two lateral silhouette tips.
    # For compressed or folded sleeves the family-specific bounds below dominate.
    sleeve = []
    for direction in (-1, 1) if "sleeve_right_front" in spec.pattern.panels else ():
        span = direction * (xs - center)
        outside = (span > shoulder * 0.5) & (ys <= hem_row)
        if not np.any(outside):
            sleeve.append(0.0)
            continue
        distal = outside & (span >= np.quantile(span[outside], 0.95))
        offset = np.median(span[distal]) - shoulder / 2
        drop = np.quantile(ys[distal], 0.10) - (top_row + 0.04 * length)
        sleeve.append(np.hypot(offset, drop))
    return {
        "shoulder_width": shoulder,
        "chest_width": chest,
        "waist_width": waist,
        "hem_width": hem,
        "torso_length": float(length),
        "sleeve_length": float(np.mean(sleeve)) if sleeve else 0.0,
    }


def fitted_dimensions(spec, choice, measured):
    """Resolve the photograph's unknown scale from the selected adult M prior.

    The geometric mean fits a common centimeters-per-pixel scale to the two
    nominal dimensions in log space. Bounds limit foreshortening and occlusion.
    """
    if choice.template == "t_shirt":
        # A single worn or mannequin photograph has no physical scale. Use
        # its proportions to adjust a regular adult M block within grade limits.
        def bounded(value, nominal, lo, hi):
            return float(np.clip(0.8 * nominal + 0.2 * value, lo, hi))

        px_chest = measured["chest_width"]
        scale = np.sqrt(54 / px_chest * 70 / measured["torso_length"])
        chest = bounded(px_chest * scale, 54, 53, 55)

        def flat_width(key, nominal, absolute, ratio):
            measured_ratio = np.clip(measured[key] / px_chest, *ratio)
            return bounded(
                chest * measured_ratio,
                nominal,
                max(absolute[0], chest * ratio[0]),
                min(absolute[1], chest * ratio[1]),
            )

        return {
            "shoulder_width": flat_width("shoulder_width", 46, (45, 47), (0.82, 0.96)),
            "chest_width": chest,
            "waist_width": flat_width("waist_width", 52, (51, 53), (0.86, 1.04)),
            "hem_width": flat_width("hem_width", 53.5, (52, 55), (0.88, 1.08)),
            "torso_length": bounded(measured["torso_length"] * scale, 70, 68, 72),
            "sleeve_length": bounded(measured["sleeve_length"] * scale, 22.5, 21, 24),
            "cuff_circumference": bounded(
                2 * measured["cuff_width"] * scale, 37, 36, 38
            ),
            "armhole_circumference": 48 * chest / 54,
        }
    front = np.asarray(spec.pattern.panels["front"].vertices)
    scale = np.sqrt(
        choice.chest_width_cm
        / measured["chest_width"]
        * choice.body_length_cm
        / measured["torso_length"]
    )
    chest = np.clip(
        measured["chest_width"] * scale,
        max(32, 0.86 * choice.chest_width_cm),
        min(72, 1.16 * choice.chest_width_cm),
    )
    length = np.clip(
        measured["torso_length"] * scale,
        max(32, 0.84 * choice.body_length_cm),
        min(135, 1.18 * choice.body_length_cm),
    )
    ratio = chest / (2 * front[2, 0])

    def width(key, nominal, lo, hi):
        return np.clip(
            measured[key] / measured["chest_width"] * chest,
            nominal * ratio * lo,
            nominal * ratio * hi,
        )

    shoulder = width("shoulder_width", 2 * front[3, 0], 0.83, 1.12)
    hem = width("hem_width", 2 * front[1, 0], 0.77, 1.28)
    waist = width(
        "waist_width",
        2
        * np.interp(
            0.62, [-front[2, 1] / np.ptp(front[:, 1]), 1], [front[2, 0], front[1, 0]]
        ),
        0.76,
        1.20,
    )
    sleeve = spec.pattern.panels.get("sleeve_right_front")
    sleeve_length = 0.0
    if sleeve is not None:
        cuff = np.asarray(sleeve.vertices)
        nominal = np.linalg.norm(cuff[2] - cuff[3]) * ratio
        sleeve_length = np.clip(
            measured["sleeve_length"] * scale, 0.65 * nominal, 1.38 * nominal
        )
    return {
        "shoulder_width": float(shoulder),
        "chest_width": float(chest),
        "waist_width": float(waist),
        "hem_width": float(hem),
        "torso_length": float(length),
        "sleeve_length": float(sleeve_length),
    }


def fit_cut(spec, fitted, size):
    """Move shared armhole landmarks together; split both sides of each waist seam."""
    data = spec.model_dump()
    panels = data["pattern"]["panels"]
    front = np.asarray(panels["front"]["vertices"])
    hem, underarm, shoulder = front[1:4]
    body_height = np.ptp(front[:, 1])
    sy = fitted["torso_length"] / body_height
    sx = fitted["chest_width"] / (2 * underarm[0])
    waist = np.array([fitted["waist_width"] / 2, -0.62 * fitted["torso_length"]])
    seam_map = {}
    regular = "armhole_circumference" in fitted
    if regular:
        # Each straight cap edge spans half the sewn armscye circumference.
        dx = 0.5 * (fitted["chest_width"] - fitted["shoulder_width"])
        pit_y = shoulder[1] * sy - np.sqrt(
            (fitted["armhole_circumference"] / 2) ** 2 - dx**2
        )

    def torso_point(point):
        x, y = point
        width = {
            hem[1]: "hem_width",
            underarm[1]: "chest_width",
            shoulder[1]: "shoulder_width",
        }
        if y in width and abs(x) in (hem[0], underarm[0], shoulder[0]):
            return np.array(
                [
                    np.sign(x) * fitted[width[y]] / 2,
                    pit_y if regular and y == underarm[1] else y * sy,
                ]
            )
        return point * [sx, sy]

    for name, panel in panels.items():
        original = np.asarray(panel["vertices"])
        new = [torso_point(p) for p in original]
        if name.startswith("sleeve_"):
            # Each cap end exactly matches a torso endpoint. Move the cuff ends
            # relative to these anchors, preserving the template's sleeve pitch.
            distal = np.flatnonzero(
                np.abs(original[:, 0]) > max(shoulder[0], underarm[0])
            )
            upper, lower = sorted(distal, key=lambda i: -original[i, 1])
            side = np.array([np.sign(original[upper, 0]), 1])
            reach = fitted["sleeve_length"] / np.linalg.norm(
                original[upper] - side * shoulder
            )
            for i, anchor in ((upper, shoulder), (lower, underarm)):
                anchor = side * anchor
                new[i] = torso_point(anchor) + reach * (original[i] - anchor)
            if regular:
                cuff_axis = original[lower] - original[upper]
                new[lower] = (
                    new[upper]
                    + cuff_axis
                    / np.linalg.norm(cuff_axis)
                    * fitted["cuff_circumference"]
                    / 2
                )
        edges = []
        for edge_id, edge in enumerate(panel["edges"]):
            a, b = edge["endpoints"]
            path = [a, b]
            if name in ("front", "back") and set(original[[a, b], 1]) == {
                hem[1],
                underarm[1],
            }:
                target = waist * [np.sign(original[a, 0]), 1]
                ratio = (target[1] - new[a][1]) / (new[b][1] - new[a][1])
                interpolated = new[a][0] + ratio * (new[b][0] - new[a][0])
                if regular or abs(interpolated - target[0]) > 0.05:
                    path.insert(1, len(new))
                    new.append(target)
            seam_map[name, edge_id] = range(len(edges), len(edges) + len(path) - 1)
            edges.extend({"endpoints": pair} for pair in itertools.pairwise(path))
        panel["edges"] = edges
        panel["vertices"] = np.round(
            np.array(new) * grade_factor(size, regular), 6
        ).tolist()

    stitches = []
    for a, b in spec.pattern.stitches:
        edges_a = seam_map[a.panel, a.edge]
        edges_b = seam_map[b.panel, b.edge]
        for i, j in zip(edges_a, reversed(edges_b), strict=True):
            stitches.append(
                ({"panel": a.panel, "edge": i}, {"panel": b.panel, "edge": j})
            )
    data["pattern"]["stitches"] = stitches
    return PatternSpec.model_validate(data)
