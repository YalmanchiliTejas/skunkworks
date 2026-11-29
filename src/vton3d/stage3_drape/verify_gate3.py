"""Verify the stored drape against its input geometry, photograph and reported metrics."""

import argparse
import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import trimesh

from vton3d.schemas import GarmentPatternArtifact, PatternSpec, WarpMaterialParams

from .audit_render import render_audit
from .build_panels import triangulate_panels
from .fit import hem_stretch_pct, measure_fit
from .metrics import (
    GeometryMetrics,
    fingerprint_inputs,
    load_bodies,
    mean_dihedral_curvature,
    median_shoulder_tracking_error,
    penetration_metrics,
)
from .uv_project import project_texture_with_quality


def read_obj(path):
    vertices, faces, uv = [], [], []
    with Path(path).open() as source:
        for line in source:
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "v":
                vertices.append([float(v) for v in fields[1:]])
            elif fields[0] == "vt":
                uv.append([float(v) for v in fields[1:]])
            elif fields[0] == "f":
                face = []
                for vertex in fields[1:]:
                    indices = vertex.split("/")
                    if len(indices) < 2 or int(indices[0]) != int(indices[1]):
                        raise ValueError(
                            "OBJ must carry the expected per-vertex UV indices"
                        )
                    face.append(int(indices[0]) - 1)
                faces.append(face)
    return np.asarray(vertices), np.asarray(faces), np.asarray(uv)


def verify(run_dir, device="cuda"):
    run_dir = Path(run_dir)
    stage = run_dir / "stage3"
    stage2 = run_dir / "stage2"
    metrics = GeometryMetrics.model_validate_json((stage / "metrics.json").read_text())
    if metrics.input_sha256 != fingerprint_inputs(run_dir):
        raise ValueError("Stage 3 inputs have changed since the recorded drape")
    panels = triangulate_panels(
        PatternSpec.model_validate_json((stage2 / "pattern_spec.json").read_text())
    )
    apose, posed, body_faces = load_bodies(run_dir)
    vertices, faces, uv = read_obj(stage / "draped_garment.obj")
    if (
        vertices.shape != (len(panels.rest_xy), 3)
        or not np.isfinite(vertices).all()
        or not np.array_equal(faces, panels.faces)
    ):
        raise ValueError(
            "Draped OBJ does not have the finite geometry and panel topology of this run"
        )
    if (
        uv.shape != panels.uv.shape
        or not np.isfinite(uv).all()
        or np.any((uv < 0) | (uv > 1))
    ):
        raise ValueError("Draped OBJ contains missing or invalid UVs")
    artifact = GarmentPatternArtifact.model_validate_json(
        (stage2 / "garment.json").read_text()
    )
    back_path = (
        stage2 / artifact.garment_back_rgba if artifact.garment_back_rgba else None
    )
    texture, expected_uv, bleed, outside = project_texture_with_quality(
        panels, stage2 / artifact.garment_rgba, back_path
    )
    extraction = json.loads((stage2 / "extraction.json").read_text())
    for name, measured_rate in (("uv_outside_mask_rate", outside), ("near_white_bg_bleed_rate", bleed)):
        if getattr(metrics, name) is None or not np.isclose(getattr(metrics, name), measured_rate):
            raise ValueError(f"Reprojected {name} disagrees with Stage 3")
    recorded_outside = extraction.get("uv_outside_mask_rate")
    if recorded_outside is None and (stage2 / "keypoints_front.json").is_file():
        raise ValueError("Registered Stage 2 pattern is missing its UV audit")
    if outside >= 0.005:
        raise ValueError(f"Garment UV coverage outside the foreground is {outside:.3%}")
    if recorded_outside is not None and not np.isclose(recorded_outside, outside):
        raise ValueError("Reprojected UV coverage disagrees with Stage 2")
    if not np.allclose(uv, expected_uv, atol=1e-7, rtol=0):
        raise ValueError("OBJ UV projection disagrees with the garment photograph")

    glb = stage / "draped_garment.glb"
    with glb.open("rb") as source:
        magic, version, _size, chunk_size, chunk_type = struct.unpack(
            "<4sIII4s", source.read(20)
        )
        if (magic, version, chunk_type) != (b"glTF", 2, b"JSON"):
            raise ValueError("Expected a binary glTF 2.0 asset")
        document = json.loads(source.read(chunk_size))
    images = document.get("images", [])
    if not images or any(
        "bufferView" not in image or "uri" in image for image in images
    ):
        raise ValueError("GLB must embed its photographic texture")
    scene = trimesh.load(glb, force="scene", process=False)
    nodes = list(scene.graph.nodes_geometry)
    if len(nodes) != 1:
        raise ValueError("Expected one textured garment mesh instance in the GLB")
    transform, name = scene.graph.get(nodes[0])
    mesh = scene.geometry[name]
    world = trimesh.transform_points(mesh.vertices, transform)
    if (
        world.shape != vertices.shape
        or not np.allclose(vertices, world, atol=5e-7, rtol=0)
        or not np.array_equal(mesh.faces, faces)
    ):
        raise ValueError("GLB world geometry differs from the OBJ")
    glb_uv = getattr(mesh.visual, "uv", None)
    if (
        glb_uv is None
        or glb_uv.shape != uv.shape
        or not np.allclose(glb_uv, uv, atol=2e-7, rtol=0)
    ):
        raise ValueError("GLB UVs differ from the projected OBJ UVs")
    embedded = getattr(getattr(mesh.visual, "material", None), "baseColorTexture", None)
    if embedded is None or not np.array_equal(
        np.asarray(embedded.convert("RGB")), np.asarray(texture)
    ):
        raise ValueError("GLB material is missing the run's garment photograph")

    # Publish the diagnostic before applying numerical thresholds so that failures
    # can be inspected using the exact same geometry as the measurements.
    with TemporaryDirectory(dir=stage) as tmp:
        png = Path(tmp) / "audit_4views.png"
        render_audit(posed, body_faces, vertices, faces).save(png)
        png.replace(stage / png.name)

    material = WarpMaterialParams.model_validate_json(
        (stage2 / "fabric_physics.json").read_text()
    )
    if metrics.collision_offset_m != max(material.thickness_m, 0.0055):
        raise ValueError("Reported collision offset disagrees with the fabric physics")
    measured, distances = penetration_metrics(
        vertices, faces, posed, body_faces, device, return_vertex_distances=True
    )
    fit_file = stage / "fit_metrics.npz"
    if metrics.p95_strain_pct is not None or fit_file.exists():
        strain, ease, fit = measure_fit(panels.rest_xy, faces, vertices, distances)
        with np.load(fit_file, allow_pickle=False) as data:
            for name, expected, tolerance in (
                ("vertex_strain", strain, 1e-6),
                ("vertex_ease_mm", ease, 2e-3),
            ):
                actual = data[name]
                if actual.shape != expected.shape or not np.allclose(
                    actual, expected, atol=tolerance, rtol=1e-6
                ):
                    raise ValueError(f"Exported {name} disagrees with final OBJ")
        fit["hem_stretch_pct"] = hem_stretch_pct(panels, vertices)
        for name, value in fit.items():
            if getattr(metrics, name) is None or not np.isclose(
                getattr(metrics, name), value, atol=1e-5, rtol=1e-5
            ):
                raise ValueError(f"Recomputed {name} disagrees with Stage 3 metrics")
    if metrics.p95_strain_pct is None or metrics.p95_strain_pct > 25 or measured["max_edge_length_mm"] > 45:
        raise ValueError(
            f"Gate 3 cloth strain exceeds limits: p95={metrics.p95_strain_pct}%, "
            f"max edge={measured['max_edge_length_mm']:.2f} mm (limits 25% and 45 mm)"
        )
    if measured["minimum_signed_vertex_distance_m"] < metrics.collision_offset_m - 1e-6:
        raise ValueError("Exported garment breaches the posed-body collision offset")
    for key in ("max_face_penetration_mm", "max_edge_length_mm"):
        if not np.isclose(measured[key], getattr(metrics, key), rtol=1e-6, atol=1e-4):
            raise ValueError(f"Recomputed {key} disagrees with the final OBJ metric")
    rate = measured["interpenetration_rate"]
    centroid_rate = measured["face_centroid_interpenetration_rate"]
    if centroid_rate > 0.02 or not np.isclose(
        centroid_rate, metrics.face_centroid_interpenetration_rate, atol=1e-8, rtol=0
    ):
        raise ValueError(
            f"Gate 3 face-centroid penetration {centroid_rate:.6f}, reported "
            f"{metrics.face_centroid_interpenetration_rate:.6f}, maximum 0.02"
        )

    curvature = float(mean_dihedral_curvature(vertices, faces))
    if rate > 0.02 or not np.isclose(
        metrics.interpenetration_rate, rate, atol=1.0e-8, rtol=0
    ):
        raise ValueError(
            f"Gate 3 penetration rate is {rate:.6f} (reported {metrics.interpenetration_rate:.6f})"
        )
    if not np.isclose(
        metrics.interpenetration_rate_post_pushout, rate, atol=1.0e-8, rtol=0
    ):
        raise ValueError(
            "Post-pushout metric disagrees with the final OBJ penetration rate"
        )
    if metrics.phase_a_max_seam_gap_m >= 0.003:
        raise ValueError("Phase A maximum seam gap must be below 3 mm")
    if not np.isclose(curvature, metrics.mean_dihedral_curvature, atol=1e-6, rtol=2e-4):
        raise ValueError("Recomputed curvature disagrees with stage3/metrics.json")

    shoulder_distance = median_shoulder_tracking_error(
        panels, apose, posed, body_faces, vertices
    )
    if shoulder_distance > 0.03 or not np.isclose(
        shoulder_distance, metrics.median_shoulder_tracking_error_m, atol=1e-7, rtol=0
    ):
        raise ValueError(
            f"Gate 3 median shoulder error {shoulder_distance:.6f} m, reported "
            f"{metrics.median_shoulder_tracking_error_m:.6f} m, maximum 0.03 m"
        )
    median_distance = measured["median_surface_distance_m"]
    if median_distance > 0.15 * np.ptp(apose[:, 1]):
        raise ValueError(
            f"Garment is misaligned with the posed body (median surface distance {median_distance:.4f} m)"
        )
    return {
        "uv_outside_mask_rate": outside,
        "p95_strain_pct": metrics.p95_strain_pct,
        "hem_stretch_pct": metrics.hem_stretch_pct,
        "vertices": len(vertices),
        "faces": len(faces),
        "max_face_penetration_mm": measured["max_face_penetration_mm"],
        "max_edge_length_mm": measured["max_edge_length_mm"],
        "interpenetration_rate": rate,
        "face_centroid_interpenetration_rate": centroid_rate,
        "latency_sec": metrics.latency_sec,
        "mean_dihedral_curvature": curvature,
        "median_surface_distance_m": median_distance,
        "median_shoulder_tracking_error_m": shoulder_distance,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(verify(args.run_dir, args.device), indent=2))


if __name__ == "__main__":
    main()
