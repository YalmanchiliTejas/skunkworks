"""Drape the learned upper-body pattern in its own material coordinates."""

import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation

from vton3d.schemas import GarmentPatternArtifact, PatternSpec, WarpMaterialParams
from vton3d.stage3_drape.build_panels import (
    _enclose_projected_faces,
    _upper_outline,
    triangulate_panels,
)
from vton3d.stage3_drape.fit import measure_fit
from vton3d.stage3_drape.metrics import (
    fingerprint_inputs,
    load_bodies,
    penetration_metrics,
    push_out_to_clearance,
)
from vton3d.stage3_drape.uv_project import export_garment
from vton3d.stage3_drape.warp_sim import simulate


def register(spec, panels, body, faces):
    flat = np.column_stack((panels.rest_xy, np.zeros(len(panels.labels))))
    placed = np.empty_like(flat)
    for name, p in spec.pattern.panels.items():
        ids = panels.labels == name
        placed[ids] = (
            Rotation.from_euler("XYZ", p.rotation, degrees=True).apply(flat[ids])
            + np.array(p.translation) / spec.properties.units_in_meter
        )
    # The trained panel transforms provide the view and the common garment coordinate frame.
    zmid = (placed[:, 2].min() + placed[:, 2].max()) / 2
    front = placed[:, 2] > zmid
    # Locate left and right shoulder seams on the long bodice panels, above the side seams.
    long = np.zeros(len(placed), bool)
    for name in spec.pattern.panel_order:
        ids = panels.labels == name
        long[ids] = np.ptp(placed[ids, 1]) > 0.5 * np.ptp(placed[:, 1])
    a, b = panels.stitches.T
    opposed = (front[a] != front[b]) & long[a] & long[b]
    seams = panels.stitches[opposed]
    mid = placed[seams].mean(axis=1)
    high = mid[:, 1] > mid[:, 1].max() - 0.055 * np.ptp(placed[:, 1])
    seams = seams[high]
    guides = np.unique(seams)
    center_x = 0.5 * (placed[:, 0].max() + placed[:, 0].min())
    dx = placed[:, 0] - center_x
    if not np.any(dx[guides] < 0) or not np.any(dx[guides] > 0):
        raise ValueError("Learned pattern lacks paired left and right shoulder seams")
    height = np.ptp(body[:, 1])
    cx = np.median(body[body[:, 1] > body[:, 1].max() - 0.08 * height, 0])
    # Only the initial placement is fitted; the XPBD constraints retain the generated edge lengths.
    x_scale = 0.092 * height / np.median(abs(dx[guides]))
    x = cx + x_scale * dx
    shoulder_x = np.array(
        [np.median(x[guides][dx[guides] < 0]), np.median(x[guides][dx[guides] > 0])]
    )
    top = _upper_outline(
        body[:, :2], faces, np.linspace(shoulder_x[0], shoulder_x[1], 101)
    )
    y = placed[:, 1] - np.median(placed[guides, 1]) + 0.5 * (top[0] + top[-1]) + 0.005
    xy = np.c_[x, y]
    z = _enclose_projected_faces(xy, front, panels.faces, body, faces, 0.007)
    return np.c_[xy, z], guides, placed, front, long


def photograph(stage, panels, placed, front, long):
    photos = [
        np.asarray(Image.open(stage / n).convert("RGBA"))
        for n in ("garment_rgba.png", "garment_back_rgba.png")
    ]
    height = max(p.shape[0] for p in photos)
    width = sum(p.shape[1] for p in photos)
    atlas = np.empty((height, width, 3), dtype=np.uint8)
    atlas[:] = 0
    uv = np.empty((len(placed), 2))
    offset = 0
    for side, rgba in enumerate(photos):
        mask = rgba[:, :, 3] > 0
        yy, xx = np.nonzero(mask)
        h, w = mask.shape
        nearest = distance_transform_edt(
            ~mask, return_distances=False, return_indices=True
        )
        atlas[height - h :, offset : offset + w] = rgba[nearest[0], nearest[1], :3]
        select = front if side == 0 else ~front
        torso = select & long
        right = placed[select, 0] * (1 if side == 0 else -1)
        torso_x = placed[torso, 0]
        # The torso maps to the torso of the photo; sleeves visible in the source should
        # not be squeezed onto a generated bodice with missing sleeves.
        hem = xx[yy > np.quantile(yy, 0.92)]
        center = np.median(hem)
        span = np.quantile(hem, 0.99) - np.quantile(hem, 0.01)
        origin = (torso_x.min() + torso_x.max()) / 2 * (1 if side == 0 else -1)
        px = center + (right - origin) * span / np.ptp(torso_x)
        y = placed[select, 1]
        py = yy.max() - (y - y.min()) * np.ptp(yy) / np.ptp(y)
        rows = np.clip(np.rint(py).astype(int), 0, h - 1)
        cols = np.clip(np.rint(px).astype(int), 0, w - 1)
        outside = ~mask[rows, cols]
        cols[outside], rows[outside] = (
            nearest[1, rows[outside], cols[outside]],
            nearest[0, rows[outside], cols[outside]],
        )
        uv[select] = np.c_[(cols + offset + 0.5) / width, (h - rows - 0.5) / height]
        offset += w
    return Image.fromarray(atlas), uv


def run(directory):
    started = time.monotonic()
    stage = directory / "stage2"
    out = directory / "stage3"
    out.mkdir(exist_ok=True)
    artifact = GarmentPatternArtifact.model_validate_json(
        (stage / "garment.json").read_text()
    )
    if artifact.backend != "garment_diffusion":
        raise ValueError("Expected trained diffusion output")
    spec = PatternSpec.model_validate_json((stage / artifact.pattern_spec).read_text())
    material = WarpMaterialParams.model_validate_json(
        (stage / artifact.fabric_physics).read_text()
    )
    panels = triangulate_panels(spec)
    apose, posed, faces = load_bodies(directory)
    initial, guides, placed, front, long = register(spec, panels, apose, faces)
    print(
        "Running Warp",
        len(initial),
        "vertices",
        len(panels.faces),
        "faces",
        len(guides),
        "shoulder guides",
        flush=True,
    )
    vertices, phases = simulate(
        panels,
        apose,
        posed,
        faces,
        material,
        device="cuda",
        initial_positions=initial,
        shoulder_vertices=guides,
    )
    raw_vertices = vertices.copy()
    clearance = max(material.thickness_m, 0.0055)
    vertices, pre = push_out_to_clearance(vertices, posed, faces, clearance, "cuda")
    measured, signed = penetration_metrics(
        vertices, panels.faces, posed, faces, "cuda", return_vertex_distances=True
    )
    strain, ease, fit = measure_fit(panels.rest_xy, panels.faces, vertices, signed)
    tex, uv = photograph(stage, panels, placed, front, long)
    export_garment(
        out,
        vertices,
        panels,
        stage / artifact.garment_rgba,
        stage / artifact.garment_back_rgba,
        photo_projection=(tex, uv, None, None),
    )
    np.savez_compressed(
        out / "fit_metrics.npz", vertex_strain=strain, vertex_ease_mm=ease
    )
    np.savez_compressed(
        out / "simulation.npz",
        initial=initial,
        raw=raw_vertices,
        final=vertices,
        faces=panels.faces,
        stitches=panels.stitches,
    )
    gaps = np.linalg.norm(
        vertices[panels.stitches[:, 0]] - vertices[panels.stitches[:, 1]], axis=1
    )
    report = dict(
        backend=artifact.backend,
        learned_panels=len(spec.pattern.panels),
        seams=len(spec.pattern.stitches),
        triangles=len(panels.faces),
        input_sha256=fingerprint_inputs(directory),
        elapsed_s=time.monotonic() - started,
        post_clearance_max_seam_gap_m=float(gaps.max()),
        pre_clearance_interpenetration=pre,
        **phases,
        **fit,
        **measured,
    )
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
