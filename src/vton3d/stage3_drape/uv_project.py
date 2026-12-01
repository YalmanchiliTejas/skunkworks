"""Register the actual flat-cut mesh to segmented front and back photographs."""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, binary_propagation, distance_transform_edt

from .semantic_uv import footprint, register


@dataclass
class Photo:
    raw: np.ndarray
    padded: np.ndarray
    mask: np.ndarray
    suspect: np.ndarray
    keys: dict


def _read_photo(path, view):
    with Image.open(path) as image:
        rgba = np.asarray(image.convert("RGBA"))
    mask = rgba[..., 3] > 0
    if not mask.any():
        raise ValueError(f"Empty {view} garment foreground")
    rgb = rgba[..., :3]
    padded = rgb.copy()
    distance, nearest = distance_transform_edt(~mask, return_indices=True)
    rim = (~mask) & (distance <= 3)
    padded[rim] = rgb[nearest[0, rim], nearest[1, rim]]
    # Keep white logos and white fabric. Flag only near-white fabric samples
    # connected by a near-white path to the silhouette boundary on dark cloth.
    suspect = np.zeros_like(mask)
    depth = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    interior = mask & (depth >= np.quantile(depth[mask], 0.65))
    if np.median(rgb[interior].mean(axis=1)) < 128:
        white = (rgb.min(axis=2) >= 240) & mask
        suspect = binary_propagation(white & ~binary_erosion(mask), mask=white)
    filename = Path(path).parent / f"keypoints_{view}.json"
    if filename.exists():
        keys = json.loads(filename.read_text())
    else:
        # Older Stage 2 runs lack the persisted geometry; use the same detector.
        from vton3d.stage2_garment.keypoints import detect_keypoints

        kp = detect_keypoints(mask, Image.fromarray(rgb), view)
        keys = vars(kp)
    return Photo(rgb, padded, mask, suspect, keys)


def _swatch(uv, faces, mask):
    depth = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    yy, xx = np.nonzero(depth >= min(3, depth.max()))
    h, w = mask.shape
    bx, by = np.nonzero(mask)[::-1]
    target = [np.median(bx), np.min(by) + 0.72 * np.ptp(by)]
    k = np.argmin((xx - target[0]) ** 2 + (yy - target[1]) ** 2)
    center = np.array([xx[k], yy[k]])
    extent = np.minimum([0.10 * w, 0.07 * h], 0.6 * max(0, depth[yy[k], xx[k]] - 1))
    xy = center + (uv * [2, -2] + [-1, 1]) * extent
    return xy, footprint(xy, faces, mask.shape)


def _project(panels, rgba_path, back_path, debug_path=None):
    views = [_read_photo(rgba_path, "front")]
    if back_path is not None:
        views.append(_read_photo(back_path, "back"))
    h = max(len(view.mask) for view in views)
    w = sum(view.mask.shape[1] for view in views)
    atlas = np.zeros((h, w, 3), np.uint8)
    for i, view in enumerate(views):
        x = views[0].mask.shape[1] if i else 0
        vh, vw = view.mask.shape
        atlas[h - vh :, x : x + vw] = view.padded
    uv = np.empty_like(panels.uv, dtype=float)
    used = [np.zeros_like(v.mask) for v in views]
    charts = [[] for _ in views]
    for name in np.unique(panels.labels):
        front = name.endswith("front")
        view_id = int(not front and back_path is not None)
        view = views[view_id]
        ids = np.flatnonzero(panels.labels == name)
        faces = np.searchsorted(
            ids, panels.faces[panels.labels[panels.faces[:, 0]] == name]
        )
        if not front and back_path is None:
            xy, sampled = _swatch(panels.uv[ids], faces, view.mask)
        else:
            xy, sampled = register(
                panels.rest_xy[ids], faces, name, view.keys, view.mask
            )
        if debug_path is not None:
            charts[view_id].append((name, xy[faces]))
        offset = views[0].mask.shape[1] if view_id else 0
        uv[ids] = (xy * [1, -1] + [offset + 0.5, view.mask.shape[0] - 0.5]) / [w, h]
        used[view_id] |= sampled
    count = sum(np.count_nonzero(use) for use in used)
    bleed = (
        sum(np.count_nonzero(use & v.suspect) for use, v in zip(used, views)) / count
    )
    outside = (
        sum(np.count_nonzero(use & ~v.mask) for use, v in zip(used, views)) / count
    )
    if debug_path is not None:
        _draw_debug(debug_path, views, charts)
    return Image.fromarray(atlas), uv, float(bleed), float(outside)


def _draw_debug(path, views, charts):
    """Overlay the exact exported chart edges and the source-pixel landmarks."""
    pictures = []
    for view_id, (view, geometry) in enumerate(zip(views, charts)):
        picture = view.raw.copy()
        overlay = picture.copy()
        for name, triangles in geometry:
            color = (250, 176, 64) if name.startswith("sleeve") else (23, 188, 210)
            cv2.polylines(
                overlay,
                list(np.rint(triangles).astype(np.int32)),
                True,
                color,
                1,
                cv2.LINE_AA,
            )
        picture = cv2.addWeighted(picture, 0.50, overlay, 0.50, 0)
        height, width = view.mask.shape
        scale = max(0.38, min(height, width) / 1500)
        for name, point in view.keys.items():
            x, y = np.rint(point).astype(int)
            cv2.circle(
                picture,
                (x, y),
                max(2, round(4 * scale)),
                (255, 55, 110),
                -1,
                cv2.LINE_AA,
            )
            text_size = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0]
            # The inner cuff and armpit can be only a few pixels apart.
            # Put their labels on opposite sides of the seam landmark.
            lower_label = name.endswith("_bot")
            label_x = x - text_size[0] - 6 if "left" in name else x + 6
            label_y = y + text_size[1] + 7 if lower_label else y - 6
            label = (
                max(1, min(label_x, width - text_size[0] - 2)),
                max(text_size[1] + 3, min(height - 3, label_y)),
            )
            cv2.putText(
                picture,
                name,
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                (0, 0, 0),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                picture,
                name,
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                (255, 248, 120),
                1,
                cv2.LINE_AA,
            )
        cv2.putText(
            picture,
            ["FRONT", "BACK"][view_id],
            (8, max(22, int(35 * scale))),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (200, 53, 45),
            2,
            cv2.LINE_AA,
        )
        pictures.append(Image.fromarray(picture))
    canvas = Image.new(
        "RGB",
        (sum(p.width for p in pictures), max(p.height for p in pictures)),
        "white",
    )
    x = 0
    for picture in pictures:
        canvas.paste(picture, (x, 0))
        x += picture.width
    canvas.save(path)


def write_uv_debug(fitted, front_path, back_path, png_path):
    from .build_panels import triangulate_panels

    panels = triangulate_panels(fitted)
    return _project(panels, front_path, back_path, png_path)[3]


def project_texture_with_quality(panels, rgba_path, back_path=None):
    return _project(panels, rgba_path, back_path)


def project_texture_with_metrics(panels, rgba_path, back_path=None):
    return _project(panels, rgba_path, back_path)[:3]


def project_texture(panels, rgba_path, back_path=None):
    return _project(panels, rgba_path, back_path)[:2]


def export_garment(
    directory, vertices, panels, rgba_path, back_path=None, *, return_quality=False, photo_projection=None
):
    import trimesh

    directory = Path(directory)
    texture, uv, bleed, outside = (project_texture_with_quality(panels, rgba_path, back_path)
                                  if photo_projection is None else photo_projection)
    vertices = np.asarray(vertices)
    if vertices.shape != (len(uv), 3) or not np.isfinite(vertices).all():
        raise ValueError(
            "Expected final finite world-space positions for every panel vertex"
        )
    with (directory / "draped_garment.obj").open("w", encoding="ascii") as out:
        out.write("# MHR right-handed world coordinates, Y up, meters\n")
        np.savetxt(out, vertices, fmt="v %.12g %.12g %.12g")
        np.savetxt(out, uv, fmt="vt %.12g %.12g")
        for a, b, c in panels.faces + 1:
            out.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")
    material = trimesh.visual.material.PBRMaterial(
        name="Photographed fabric",
        baseColorTexture=texture,
        metallicFactor=0.0,
        roughnessFactor=1.0,
        doubleSided=True,
    )
    visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    mesh = trimesh.Trimesh(
        vertices=vertices, faces=panels.faces, visual=visual, process=False
    )
    (directory / "draped_garment.glb").write_bytes(
        trimesh.exchange.gltf.export_glb(mesh.scene())
    )
    return (bleed, outside) if return_quality else bleed
