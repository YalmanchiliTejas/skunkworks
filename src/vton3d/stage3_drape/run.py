"""Drape the selected sewing pattern on the refined MHR body."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import warp as wp

from vton3d.schemas import (
    GarmentPatternArtifact,
    PatternSpec,
    WarpMaterialParams,
)
from vton3d.stage2_garment.verify_gate2 import verify as verify_pattern

from .build_panels import triangulate_panels
from .fit import hem_stretch_pct, measure_fit
from .metrics import (
    GeometryMetrics,
    fingerprint_inputs,
    load_bodies,
    mean_dihedral_curvature,
    median_shoulder_tracking_error,
    penetration_metrics,
    push_out_to_clearance,
)
from .uv_project import export_garment
from .warp_sim import DEFAULT_STATIC_FRICTION, simulate


def run(run_dir, seed=42, device="cuda", static_friction=DEFAULT_STATIC_FRICTION):
    start = perf_counter()
    run_dir = Path(run_dir)
    stage2, stage3 = run_dir / "stage2", run_dir / "stage3"
    fingerprints = fingerprint_inputs(run_dir)
    verify_pattern(run_dir)
    artifact = GarmentPatternArtifact.model_validate_json(
        (stage2 / "garment.json").read_text()
    )
    panels = triangulate_panels(
        PatternSpec.model_validate_json((stage2 / artifact.pattern_spec).read_text())
    )
    material = WarpMaterialParams.model_validate_json(
        (stage2 / artifact.fabric_physics).read_text()
    )
    apose, posed, body_faces = load_bodies(run_dir)
    vertices, phases = simulate(
        panels, apose, posed, body_faces, material, device, static_friction
    )
    clearance = max(material.thickness_m, 0.0055)
    vertices, pre = push_out_to_clearance(
        vertices, posed, body_faces, clearance, device
    )
    measured, signed = penetration_metrics(
        vertices, panels.faces, posed, body_faces, device, return_vertex_distances=True
    )
    strain, ease_mm, fit = measure_fit(panels.rest_xy, panels.faces, vertices, signed)
    post = measured["interpenetration_rate"]
    shoulders = median_shoulder_tracking_error(
        panels, apose, posed, body_faces, vertices
    )

    stage3.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=stage3) as temp:
        output = Path(temp)
        bleed, outside = export_garment(
            output,
            vertices,
            panels,
            stage2 / artifact.garment_rgba,
            back_path=stage2 / artifact.garment_back_rgba
            if artifact.garment_back_rgba
            else None,
            return_quality=True,
        )
        np.savez_compressed(
            output / "fit_metrics.npz", vertex_strain=strain, vertex_ease_mm=ease_mm
        )
        curvature = mean_dihedral_curvature(vertices, panels.faces)
        metrics = GeometryMetrics(
            seed=seed,
            warp_version=wp.__version__,
            device=str(wp.get_device(device)),
            latency_sec=perf_counter() - start,
            vertex_count=len(vertices),
            input_sha256=fingerprints,
            interpenetration_rate_pre_pushout=pre,
            interpenetration_rate_post_pushout=post,
            interpenetration_rate=post,
            mean_dihedral_curvature=curvature,
            median_shoulder_tracking_error_m=shoulders,
            face_centroid_interpenetration_rate=measured[
                "face_centroid_interpenetration_rate"
            ],
            collision_offset_m=clearance,
            max_face_penetration_mm=measured["max_face_penetration_mm"],
            max_edge_length_mm=measured["max_edge_length_mm"],
            hem_stretch_pct=hem_stretch_pct(panels, vertices),
            uv_outside_mask_rate=outside,
            near_white_bg_bleed_rate=bleed,
            **phases,
            **fit,
        )
        if fingerprint_inputs(run_dir) != fingerprints:
            raise RuntimeError(
                "Run inputs changed during draping. Retry with stable inputs."
            )
        (output / "metrics.json").write_text(metrics.model_dump_json(indent=2) + "\n")
        (stage3 / "audit_4views.png").unlink(missing_ok=True)
        (stage3 / "metrics.json").unlink(missing_ok=True)
        for name in (
            "draped_garment.obj",
            "draped_garment.glb",
            "fit_metrics.npz",
            "metrics.json",
        ):
            (output / name).replace(stage3 / name)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", default="cuda", help="Warp device, e.g. cuda:0 or cpu"
    )
    parser.add_argument(
        "--static-friction",
        type=float,
        default=DEFAULT_STATIC_FRICTION,
        help="Skin contact breakaway coefficient (default %(default)s); sliding uses the fabric coefficient.",
    )
    print(run(**vars(parser.parse_args())).model_dump_json(indent=2))
