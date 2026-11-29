"""Anatomical landmarks on an upright garment, in original image pixel coordinates."""

from dataclasses import dataclass

import cv2
import numpy as np

Point = tuple[int, int]


@dataclass(frozen=True)
class GarmentKeypoints:
    neck_left: Point
    neck_right: Point
    neck_center: Point
    shoulder_left: Point
    shoulder_right: Point
    armpit_left: Point
    armpit_right: Point
    cuff_left_top: Point
    cuff_left_bot: Point
    cuff_right_top: Point
    cuff_right_bot: Point
    waist_left: Point
    waist_right: Point
    hem_left: Point
    hem_right: Point


def _torso_section(foreground, center, row):
    xs = np.flatnonzero(foreground[row])
    runs = np.split(xs, np.flatnonzero(np.diff(xs) > 1) + 1)
    run = min(runs, key=lambda r: max(0, r[0] - center, center - r[-1]))
    return (int(run[0]), row), (int(run[-1]), row)


def _neck_center(foreground, left, right, image, view, y0, height):
    neck_x = (left[0] + right[0]) // 2
    center_y = int(np.flatnonzero(foreground[:, neck_x])[0])
    span = right[0] - left[0]
    neck_y = 0.5 * (left[1] + right[1])
    if span > 6 and center_y < neck_y - 0.08 * span:
        # A raised collar occludes the central neckline in the outer silhouette.
        # Track the RGB edge of the open placket (front) or collar band (back).
        prior = neck_y + (0.21 if view == "front" else -0.12) * span
        center_y = round(prior)
        if image is not None:
            gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
            gray = cv2.GaussianBlur(
                gray.astype(np.float32), (0, 0), max(1, 0.009 * span)
            )
            dx = np.arange(-round(0.16 * span), round(0.16 * span) + 1)
            dx = dx[abs(dx) > 0.035 * span]  # Exclude placket stitching or back tag.
            offset = np.rint((-0.22 if view == "front" else 0.10) * abs(dx)).astype(int)
            rows = np.arange(round(prior - 0.15 * span), round(prior + 0.15 * span) + 1)
            rows = rows[
                (rows >= y0 + 2 + abs(offset).max())
                & (rows < y0 + height - 2 - abs(offset).max())
            ]
            if len(rows):
                yy = rows[:, None] + offset
                grad = abs(gray[yy + 2, neck_x + dx] - gray[yy - 2, neck_x + dx]).mean(
                    axis=1
                )
                if grad.max() > 1.5:
                    center_y = int(rows[np.argmax(grad)])
    return (neck_x, int(np.clip(center_y, y0, y0 + height - 1)))


def detect_keypoints(mask, image=None, view="front"):
    """Use paired underarm concavities to separate the bodice from each sleeve."""
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    if binary.ndim != 2:
        raise ValueError("Expected a two-dimensional garment mask")
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("Cannot measure an empty garment mask")
    contour = max(contours, key=cv2.contourArea)
    x0, y0, width, height = cv2.boundingRect(contour)
    if min(width, height) < 4:
        raise ValueError(
            "The garment foreground must span at least four pixels per axis"
        )
    # Fill only the measurement outline. Logos and alpha holes in the source
    # texture remain available to the UV coverage audit.
    foreground = cv2.drawContours(np.zeros_like(binary), [contour], 0, 1, cv2.FILLED)
    cy = y0 + int(0.64 * height)
    center = int(np.median(np.flatnonzero(foreground[cy])))
    waist_left, waist_right = _torso_section(foreground, center, cy)
    points = contour.reshape(-1, 2)
    hull = cv2.convexHull(contour, returnPoints=False)
    defects = cv2.convexityDefects(contour, hull) if len(hull) >= 3 else None
    defects = np.asarray(defects).reshape(-1, 4) if defects is not None else []
    result = {}
    crew = []
    for start, end, far, depth in defects:
        endpoints = sorted((points[start], points[end]), key=lambda p: p[0])
        left, right = endpoints
        if (
            left[0] < center < right[0]
            and max(left[1], right[1]) <= y0 + 0.12 * height
            and abs(points[far, 0] - center) < 0.16 * (waist_right[0] - waist_left[0])
            and depth / 256 >= 0.02 * (waist_right[0] - waist_left[0])
        ):
            crew.append((depth, endpoints))
    crew_neck = max(crew, key=lambda item: item[0])[1] if crew else None
    waist_width = waist_right[0] - waist_left[0] + 1

    def as_point(p):
        return tuple(map(int, p))

    for side, sign in (("left", -1), ("right", 1)):
        outward = sign * (points[:, 0] - center)
        side_mask = outward > 0.15 * waist_width
        pit_candidates = [
            (depth, far)
            for _, _, far, depth in defects
            if side_mask[far]
            and y0 + 0.14 * height <= points[far, 1] <= y0 + 0.66 * height
            and depth / 256 >= 0.015 * waist_width
        ]
        if pit_candidates:
            pit_index = max(pit_candidates)[1]
            pit = points[pit_index]
        else:
            # Sleeveless, rectangular or occluded silhouettes lack a pit notch.
            row = y0 + int(0.40 * height)
            pit = np.array(_torso_section(foreground, center, row)[int(sign > 0)])
        result[f"armpit_{side}"] = as_point(pit)
        neck_candidates = [
            (depth, far)
            for _, _, far, depth in defects
            if sign * (points[far, 0] - center) > 0
            and abs(points[far, 0] - center) < 0.36 * waist_width
            and points[far, 1] <= y0 + 0.13 * height
            and depth / 256 >= 0.012 * waist_width
        ]
        if crew_neck is not None:
            neck = crew_neck[int(sign > 0)]
        elif neck_candidates:
            neck = points[max(neck_candidates)[1]]
        else:
            nx = int(np.clip(center + sign * 0.18 * waist_width, x0, x0 + width - 1))
            neck = np.array([nx, np.flatnonzero(foreground[:, nx])[0]])
        result[f"neck_{side}"] = as_point(neck)

        # At a vertical distal edge choose its upper tip. Locate the lower
        # corner on the underside of the cuff between that tip and the pit.
        arm_ids = np.flatnonzero(side_mask & (points[:, 1] < y0 + 0.66 * height))
        outer = outward[arm_ids].max()
        tip_ids = arm_ids[outward[arm_ids] == outer]
        tip_index = tip_ids[np.argmin(points[tip_ids, 1])]
        tip = points[tip_index]
        pit_span = sign * (pit[0] - center)
        dx = max(1, outer - pit_span)
        if pit_candidates:
            # Follow the short connected contour from the sleeve tip to the
            # notch. A flared waist can be farther lateral than that notch.
            step = (
                1 if (pit_index - tip_index) % len(points) <= len(points) // 2 else -1
            )
            arc = (
                tip_index
                + step * np.arange(((pit_index - tip_index) * step) % len(points) + 1)
            ) % len(points)
        else:
            arc = arm_ids
        cuff_ids = arc[(outward[arc] >= pit_span + 0.10 * dx) & (outward[arc] <= outer)]
        if len(cuff_ids) and points[cuff_ids, 1].max() <= pit[1] + 0.025 * waist_width:
            # On a mannequin a downward sleeve ends almost flush against the
            # torso. The inner lip lies just lateral to the hidden underarm.
            medial_x = center + sign * (pit_span + max(2, 0.08 * dx))
            column = arc[points[arc, 0] == round(medial_x)]
            bottom = (
                points[column[np.argmax(points[column, 1])]] if len(column) else pit
            )
        elif len(cuff_ids):
            # The bottom corner departs furthest below the line from pit to tip.
            u = (outward[cuff_ids] - pit_span) / dx
            drop = points[cuff_ids, 1] - (pit[1] + u * (tip[1] - pit[1]))
            bottom = points[cuff_ids[np.argmax(drop)]]
        else:
            bottom = pit
        result[f"cuff_{side}_top"] = as_point(tip)
        result[f"cuff_{side}_bot"] = as_point(bottom)

        # The shoulder is the outward turn where the upper shoulder slope
        # meets the upper sleeve. Both ends of this profile lie on the outline.
        neck_span = sign * (neck[0] - center)
        ids = arm_ids[(outward[arm_ids] > neck_span) & (outward[arm_ids] < outer)]
        if len(ids):
            u = (outward[ids] - neck_span) / max(1, outer - neck_span)
            rise = neck[1] + u * (tip[1] - neck[1]) - points[ids, 1]
            shoulder = points[ids[np.argmax(rise)]]
        else:
            shoulder = neck
        result[f"shoulder_{side}"] = as_point(shoulder)
        if not pit_candidates and outer - pit_span < max(2, 0.04 * waist_width):
            # No visible sleeve-to-torso separation. Reserve the upper lateral
            # strip for an explicitly selected sleeved template.
            for name, fraction, inset in (
                ("shoulder", 0.09, 0.20),
                ("armpit", 0.40, 0.20),
                ("cuff_top", 0.15, 0),
                ("cuff_bot", 0.32, 0),
            ):
                row = y0 + round(fraction * (height - 1))
                edge = _torso_section(foreground, center, row)[int(sign > 0)][0]
                key = (
                    f"{name}_{side}"
                    if name in ("shoulder", "armpit")
                    else f"cuff_{side}_{name[5:]}"
                )
                result[key] = (round(edge - sign * inset * abs(edge - center) * 2), row)
    # Bottom corners maximize lateral and downward extent together, so a
    # curved or tilted hem keeps each side's original height.
    lower = points[points[:, 1] >= y0 + 0.85 * height]
    for side, sign in (("left", -1), ("right", 1)):
        score = sign * (lower[:, 0] - center) + 0.45 * (lower[:, 1] - y0)
        result[f"hem_{side}"] = as_point(lower[np.argmax(score)])
    hemy = np.mean([result[f"hem_{side}"][1] for side in ("left", "right")])
    pity = np.mean([result[f"armpit_{side}"][1] for side in ("left", "right")])
    result["waist_left"], result["waist_right"] = _torso_section(
        foreground, center, round((hemy + pity) / 2)
    )
    result["neck_center"] = _neck_center(
        foreground, result["neck_left"], result["neck_right"], image, view, y0, height
    )
    return GarmentKeypoints(**result)


def measure_keypoints(points):
    """Measure each pair in the same source-pixel coordinate system."""

    def distance(a, b):
        return float(np.linalg.norm(np.subtract(a, b)))

    sides = ("left", "right")
    hem_y = np.mean([points.hem_left[1], points.hem_right[1]])
    shoulder_neck_y = np.mean(
        [
            points.shoulder_left[1],
            points.shoulder_right[1],
            points.neck_left[1],
            points.neck_right[1],
        ]
    )
    return {
        "shoulder_width": max(
            1.0, distance(points.shoulder_left, points.shoulder_right)
        ),
        "chest_width": max(1.0, distance(points.armpit_left, points.armpit_right)),
        "waist_width": max(1.0, distance(points.waist_left, points.waist_right)),
        "hem_width": max(1.0, distance(points.hem_left, points.hem_right)),
        "torso_length": max(1.0, float(hem_y - shoulder_neck_y)),
        "cuff_width": float(
            np.mean(
                [
                    distance(
                        getattr(points, f"cuff_{side}_top"),
                        getattr(points, f"cuff_{side}_bot"),
                    )
                    for side in sides
                ]
            )
        ),
        "sleeve_length": float(
            np.mean(
                [
                    distance(
                        getattr(points, f"cuff_{side}_top"),
                        getattr(points, f"shoulder_{side}"),
                    )
                    for side in sides
                ]
            )
        ),
    }
