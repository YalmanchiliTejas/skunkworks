"""Register garment cut landmarks to the corresponding photographed panels."""

from itertools import pairwise

import cv2
import numpy as np


def footprint(xy, faces, shape):
    result = np.zeros(shape, np.uint8)
    for triangle in np.rint(xy[faces]).astype(np.int32):
        cv2.fillConvexPoly(result, triangle, 1)
    return result.astype(bool)


def _section(xy, faces, height):
    """Intersect the cut outline with the waist measurement line."""
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    edges, counts = np.unique(edges, axis=0, return_counts=True)
    a, b = xy[edges[counts == 1]].transpose(1, 0, 2)
    hit = (a[:, 1] < height) != (b[:, 1] < height)
    hits = a[hit, 0] + (height - a[hit, 1]) * (b[hit, 0] - a[hit, 0]) / (
        b[hit, 1] - a[hit, 1]
    )
    return [hits.min(), height], [hits.max(), height]


def _controls(xy, faces, name, keys):
    """triangulate_panels preserves the template polygon's vertices at the start."""
    if name.startswith("sleeve_"):
        corners = xy[:4]
        left = corners[:, 0].mean() < 0
        side = "left" if left else "right"
        # Reflection into photograph coordinates happens before control matching.
        inner, outer = np.split(np.argsort(np.abs(corners[:, 0])), 2)
        shoulder, armpit = inner[np.argsort(-corners[inner, 1])]
        cuff_top, cuff_bot = outer[np.argsort(-corners[outer, 1])]
        source = corners[[shoulder, cuff_top, cuff_bot, armpit]]
        dest = [
            keys[f"shoulder_{side}"],
            keys[f"cuff_{side}_top"],
            keys[f"cuff_{side}_bot"],
            keys[f"armpit_{side}"],
        ]
        return source, np.asarray(dest, float)

    # Reading from the hem to the underarm, shoulder, and neck is common to
    # all four native cut families. Additional fitted waist corners follow.
    if name == "front":
        hem, armpit, shoulder, neck, center = [0, 1], [8, 2], [7, 3], [6, 4], 5
    else:
        hem, armpit, shoulder, neck, center = [0, 8], [1, 7], [2, 6], [3, 5], 4
    source, dest = [], []
    for pair, landmark in [
        (hem, "hem"),
        (armpit, "armpit"),
        (shoulder, "shoulder"),
        (neck, "neck"),
    ]:
        pair = sorted(pair, key=lambda i: xy[i, 0])
        source.extend(xy[pair])
        dest.extend([keys[landmark + "_left"], keys[landmark + "_right"]])
    source.extend(_section(xy, faces, xy[:, 1].max() - 0.62 * np.ptp(xy[:, 1])))
    dest.extend([keys["waist_left"], keys["waist_right"]])
    source.append(xy[center])
    dest.append(keys["neck_center"])
    source.append(np.mean(source[2:4], axis=0))
    dest.append(np.mean(dest[2:4], axis=0))
    return np.asarray(source), np.asarray(dest)


def _piecewise_affine(xy, controls, targets):
    if len(controls) == 4:
        cells = [(0, 1, 2), (0, 2, 3)]
    else:
        # Constrain the neckline fan to the cut. Unconstrained Delaunay cells
        # can bridge a V-neck, reversing texture orientation around the collar.
        cells = [(0, 1, 9), (0, 9, 8), (8, 9, 3), (8, 3, 11), (8, 11, 2)]
        neckline = [2, 4, 6, 10, 7, 5, 3]
        cells.extend((11, a, b) for a, b in pairwise(neckline))
    cells = np.asarray(cells)
    a, b, c = controls[cells].transpose(1, 0, 2)
    inverse = np.linalg.inv(np.stack([a - c, b - c], axis=-1))
    weights = np.einsum("tij,ntj->nti", inverse, xy[:, None] - c)
    weights = np.concatenate([weights, 1 - weights.sum(axis=2, keepdims=True)], axis=2)
    # Choose the containing cell, including points on a shared control edge.
    cell = np.argmax(weights.min(axis=2), axis=1)
    selected = weights[np.arange(len(xy)), cell]
    if selected.min() < -1e-5:
        raise ValueError("The landmark triangulation does not cover the fitted cut")
    return np.einsum("ni,nij->nj", selected, targets[cells[cell]])


def register(xy, faces, name, keys, mask):
    material = xy.copy()
    if name.endswith("back"):
        material[:, 0] *= -1  # Back photograph reverses wearer's left/right.
    controls, targets = _controls(material, faces, name, keys)
    original = _piecewise_affine(material, controls, targets)
    h, w = mask.shape
    original = np.clip(original, [0, 0], [w - 1, h - 1])
    # Keep sleeves in their own photographed quadrilateral. The torso boundary
    # follows the photographed shoulder, armhole, waist and hem pair on each side.
    if name.startswith("sleeve_"):
        outline = targets
    else:
        outline = targets[[0, 8, 2, 4, 6, 10, 7, 5, 3, 9, 1]]
    allowed = np.zeros(mask.shape, np.uint8)
    cv2.fillPoly(allowed, [np.rint(outline).astype(np.int32)], 1)
    # One pixel of sampling clearance keeps float32 GLB UVs and bilinear taps
    # inside the original mask. This does not remove or replace photo colors.
    strict_mask = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(
        bool
    )
    allowed = (allowed != 0) & strict_mask
    ys, xs = np.nonzero(allowed)
    if not len(xs):
        raise ValueError(f"No photographed cloth in the {name} landmark chart")
    center = targets.mean(axis=0)
    nearest = np.argmin((xs - center[0]) ** 2 + (ys - center[1]) ** 2)
    center = np.array([xs[nearest], ys[nearest]])
    # Contract the entire chart only as far as needed. Moving boundary
    # vertices independently can invert neighboring UV triangles.
    for inset in (
        0,
        0.002,
        0.005,
        0.01,
        0.02,
        0.035,
        0.05,
        0.08,
        0.12,
        0.18,
        0.26,
        0.38,
        0.55,
        0.75,
        0.90,
        0.97,
    ):
        xy = original + inset * (center - original)
        occupied = footprint(xy, faces, mask.shape)
        if allowed[occupied].all():
            return xy, occupied
    raise ValueError(
        f"Could not keep the complete {name} UV chart inside its photographed landmarks"
    )
