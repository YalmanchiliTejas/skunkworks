"""Export grounded, meter-scale mannequin and garment assets for external viewers."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import trimesh
from PIL import Image

from vton3d.schemas import AssetBundle, AssetMetrics, WarpMaterialParams

from .geometry import orient_garment, scene_transform

# Material factors in glTF use linear RGB; the specified clay hex is sRGB.
CLAY = ((np.array([216, 206, 196]) / 255 + 0.055) / 1.055) ** 2.4
INPUTS = (
    "stage1/refined/body_apose.obj",
    "stage1/refined/body_posed.obj",
    "stage2/fabric_physics.json",
    "stage3/draped_garment.glb",
    "stage3/fit_metrics.npz",
)


def digests(directory, paths):
    result = {}
    for name in paths:
        with (directory / name).open("rb") as stream:
            result[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def fit_colors(strain, ease_mm):
    # Clearance >= 20 mm is loose, <= 6 mm neutral at low strain. At elevated
    # strain the tension measurement takes precedence over the clearance.
    strain, ease_mm = np.asarray(strain), np.asarray(ease_mm)
    blue, green, yellow, red = np.array(
        [[26, 85, 255], [40, 200, 72], [255, 215, 28], [245, 30, 20]]
    )
    loose = np.clip((ease_mm - 6.0) / 14.0, 0.0, 1.0)[:, None]
    colors = green + loose * (blue - green)
    snug = np.clip((strain - 0.02) / 0.02, 0.0, 1.0)[:, None]
    colors += snug * (yellow - colors)
    colors[strain > 0.06] = red
    return np.column_stack(
        [colors.round().astype(np.uint8), np.full(len(colors), 255, dtype=np.uint8)]
    )


def weave_map(strength, scale):
    """Periodic tangent-space relief; scale sets thread repeats per UV unit."""
    repeats = min(max(1, round(scale)), 128)
    res = max(128, repeats * 8)
    phase = np.arange(res) * (2 * np.pi * repeats / res)
    x, y = np.meshgrid(phase, phase)
    nx = strength * np.sin(x) * np.cos(y)
    ny = strength * np.cos(x) * np.sin(y)
    normal = np.dstack([nx, ny, np.ones_like(nx)])
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    return Image.fromarray(np.rint((normal + 1) * 127.5).astype(np.uint8))


def write_obj(path, meshes):
    # OBJ vertex, UV and normal indices have independent, file-wide offsets.
    with path.open("w", encoding="ascii") as out:
        out.write("# Right-handed, +Y up, +Z front, meters\nmtllib tryon_scene.mtl\n")
        vertex_offset = uv_offset = 1
        for name, mesh in meshes:
            out.write(f"o {name}\nusemtl {name}\ns 1\n")
            np.savetxt(out, mesh.vertices, fmt="v %.9g %.9g %.9g")
            np.savetxt(out, mesh.vertex_normals, fmt="vn %.9g %.9g %.9g")
            uv = getattr(mesh.visual, "uv", None)
            if uv is not None:
                np.savetxt(out, uv, fmt="vt %.9g %.9g")
            for face in mesh.faces:
                corners = []
                for i in face:
                    index = vertex_offset + i
                    tex = "" if uv is None else str(uv_offset + i)
                    corners.append(f"{index}/{tex}/{index}")
                out.write("f " + " ".join(corners) + "\n")
            vertex_offset += len(mesh.vertices)
            if uv is not None:
                uv_offset += len(uv)


def load_world_cloth(path):
    source = trimesh.load_scene(path, process=False)
    nodes = list(source.graph.nodes_geometry)
    if len(nodes) != 1:
        raise ValueError("Expected exactly one textured Stage 3 garment")
    matrix, key = source.graph[nodes[0]]
    cloth = source.geometry[key].copy()
    cloth.apply_transform(matrix)
    return cloth


def write_bundle(run_dir, output, weave_normal_map):
    body = trimesh.load_mesh(run_dir / INPUTS[1], process=False)
    apose = trimesh.load_mesh(run_dir / INPUTS[0], process=False)
    if not np.array_equal(apose.faces, body.faces):
        raise ValueError("A-pose and posed body topology differ")
    if not body.is_volume:
        raise ValueError("Expected a closed, outward-oriented Stage 1 mannequin")
    cloth = load_world_cloth(run_dir / INPUTS[3])
    img = getattr(cloth.visual.material, "baseColorTexture", None)
    uv = getattr(cloth.visual, "uv", None)
    if img is None or np.shape(uv) != (len(cloth.vertices), 2):
        raise ValueError("Stage 3 garment requires a per-vertex UV and embedded albedo")
    if not np.isfinite(uv).all() or np.min(uv) < -1e-6 or np.max(uv) > 1 + 1e-6:
        raise ValueError("Invalid Stage 3 garment UV")
    with np.load(run_dir / INPUTS[4], allow_pickle=False) as fit:
        strain, ease = fit["vertex_strain"], fit["vertex_ease_mm"]
    if any(
        x.shape != (len(cloth.vertices),) or not np.isfinite(x).all()
        for x in (strain, ease)
    ):
        raise ValueError(
            "Fit arrays must have one finite scalar per exported cloth vertex"
        )
    params = WarpMaterialParams.model_validate_json((run_dir / INPUTS[2]).read_text())
    cloth = orient_garment(cloth, body)
    transform = scene_transform(apose.vertices, body.vertices, cloth.vertices)
    body.apply_transform(transform)
    cloth.apply_transform(transform)
    body.visual = trimesh.visual.TextureVisuals(
        material=trimesh.visual.material.PBRMaterial(
            name="mannequin",
            baseColorFactor=np.r_[CLAY, 1.0],
            roughnessFactor=0.72,
            metallicFactor=0.0,
        )
    )
    texture = img.convert("RGB")
    texture.save(output / "garment_texture.png")
    normal = None
    if weave_normal_map and params.bump_strength > 0:
        normal = weave_map(params.bump_strength, params.weave_scale)
        normal.save(output / "weave_normal.png")
    material = trimesh.visual.material.PBRMaterial(
        name="garment",
        baseColorTexture=texture,
        normalTexture=normal,
        roughnessFactor=params.roughness,
        metallicFactor=params.metallic,
        doubleSided=True,
    )
    cloth.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    entries = [("mannequin", body), ("garment", cloth)]
    write_obj(output / "tryon_scene.obj", entries)
    write_obj(output / "draped_garment_only.obj", entries[1:])
    clay = " ".join(f"{c:.8f}" for c in CLAY)
    # Pr/Pm are PBR MTL extensions. Ns also supplies a legacy shininess model.
    (output / "tryon_scene.mtl").write_text(
        f"newmtl mannequin\nKd {clay}\nPr 0.72\nPm 0\nNs 2\nillum 2\n\n"
        f"newmtl garment\nKd 1 1 1\nPr {params.roughness:.8g}\nPm 0\n"
        f"Ns {max(0, 2 / max(0.05, params.roughness) ** 2 - 2):.7g}\nillum 2\n"
        "map_Kd garment_texture.png\n"
        + ("norm weave_normal.png\n" if normal is not None else ""),
        encoding="ascii",
    )
    for filename in ("tryon_scene.glb", "fit_heatmap.glb"):
        scene = trimesh.Scene()
        for name, mesh in entries:
            if name == "garment" and filename == "fit_heatmap.glb":
                mesh = mesh.copy()
                mesh.visual = trimesh.visual.ColorVisuals(
                    mesh=mesh, vertex_colors=fit_colors(strain, ease)
                )
            scene.add_geometry(mesh, node_name=name, geom_name=name)
        (output / filename).write_bytes(
            trimesh.exchange.gltf.export_glb(scene, include_normals=True)
        )
    return transform, len(body.vertices), len(cloth.vertices)


def export_assets(run_dir, seed=42, weave_normal_map=False):
    start = perf_counter()
    run_dir = Path(run_dir)
    dest = run_dir / "stage4"
    dest.mkdir(parents=True, exist_ok=True)
    inputs = digests(run_dir, INPUTS)
    with TemporaryDirectory(dir=dest) as work:
        output = Path(work)
        transform, body_count, cloth_count = write_bundle(
            run_dir, output, weave_normal_map
        )
        files = sorted(p.name for p in output.iterdir())
        bundle = AssetBundle(
            world_to_scene=transform.tolist(),
            input_sha256=inputs,
            output_sha256=digests(output, files),
            normal_map="weave_normal.png" if "weave_normal.png" in files else None,
        )
        metrics = AssetMetrics(
            seed=seed,
            latency_sec=perf_counter() - start,
            body_vertices=body_count,
            garment_vertices=cloth_count,
        )
        if digests(run_dir, INPUTS) != inputs:
            raise RuntimeError(
                "Inputs changed during asset export; retry with stable inputs"
            )
        (output / "assets.json").write_text(bundle.model_dump_json(indent=2) + "\n")
        (output / "metrics.json").write_text(metrics.model_dump_json(indent=2) + "\n")
        for name in [*files, "metrics.json", "assets.json"]:
            (output / name).replace(dest / name)
        if bundle.normal_map is None:
            (dest / "weave_normal.png").unlink(missing_ok=True)
    return metrics


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--weave-normal-map", action="store_true")
    print(export_assets(**vars(cli.parse_args())).model_dump_json(indent=2))


if __name__ == "__main__":
    main()
