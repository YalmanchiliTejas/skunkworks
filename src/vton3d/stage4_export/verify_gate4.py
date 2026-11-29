"""Reload and verify the four portable viewer assets and their dependencies."""

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from vton3d.schemas import AssetBundle, AssetMetrics, WarpMaterialParams

from .export_assets import CLAY, INPUTS, digests, fit_colors, load_world_cloth
from .geometry import orient_garment, scene_transform


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_glb(path, heatmap=False):
    # A viewer must be able to open the GLB alone, without a local resolver.
    with path.open("rb") as f:
        magic, version, total, size, kind = struct.unpack("<4sIII4s", f.read(20))
        require(
            (magic, version, kind) == (b"glTF", 2, b"JSON")
            and total == path.stat().st_size,
            f"Invalid GLB header in {path.name}",
        )
        tree = json.loads(f.read(size))
    require(
        all("uri" not in b for b in tree["buffers"])
        and all(
            "bufferView" in im and "uri" not in im for im in tree.get("images", [])
        ),
        f"{path.name} must embed all buffers and images",
    )
    for mesh in tree["meshes"]:
        for prim in mesh["primitives"]:
            attributes = prim["attributes"]
            require("NORMAL" in attributes, f"{path.name} lacks authored normals")
            if mesh["name"] == "garment":
                attr = "COLOR_0" if heatmap else "TEXCOORD_0"
                require(attr in attributes, f"{path.name} lacks {attr}")


def check_geometry(mesh, name):
    v, f = mesh.vertices, mesh.faces
    require(
        len(v)
        and len(f)
        and np.isfinite(v).all()
        and f.shape[1:] == (3,)
        and f.min() >= 0
        and f.max() < len(v),
        f"Invalid {name} mesh",
    )
    require(
        np.all(mesh.area_faces > 0) and mesh.is_winding_consistent,
        f"Inconsistent {name} triangle winding or degenerate faces",
    )
    n = mesh.vertex_normals
    require(
        np.isfinite(n).all() and np.allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-4),
        f"Invalid {name} smooth normals",
    )
    if name == "mannequin":
        require(
            mesh.is_volume,
            "Mannequin must have outward normals and enclose positive volume",
        )
    else:
        # The open garment can fold toward the body. Its authored normals
        # must agree, on average, with its oriented triangle surface.
        agreement = (n[f].mean(axis=1) * mesh.face_normals).sum(axis=1)
        require(
            np.average(agreement, weights=mesh.area_faces) > 0,
            "Garment shading normals oppose its triangle winding",
        )


def verify(run_dir):
    run_dir = Path(run_dir)
    dest = run_dir / "stage4"
    bundle = AssetBundle.model_validate_json((dest / "assets.json").read_text())
    metrics = AssetMetrics.model_validate_json((dest / "metrics.json").read_text())
    files = [
        bundle.scene_obj,
        bundle.garment_obj,
        bundle.scene_glb,
        bundle.heatmap_glb,
        bundle.texture,
        bundle.materials,
    ]
    if bundle.normal_map:
        files.append(bundle.normal_map)
    require(
        digests(run_dir, INPUTS) == bundle.input_sha256, "Stage 4 inputs have changed"
    )
    require(
        digests(dest, files) == bundle.output_sha256, "Stage 4 output checksum mismatch"
    )
    params = WarpMaterialParams.model_validate_json((run_dir / INPUTS[2]).read_text())
    with Image.open(dest / bundle.texture) as f:
        pixels = np.asarray(f.convert("RGB"))
    with np.load(run_dir / INPUTS[4], allow_pickle=False) as z:
        colors = fit_colors(z["vertex_strain"], z["vertex_ease_mm"])
    surface = {}
    for name in [
        bundle.scene_glb,
        bundle.heatmap_glb,
        bundle.scene_obj,
        bundle.garment_obj,
    ]:
        is_glb = name.endswith(".glb")
        heatmap = name == bundle.heatmap_glb
        if is_glb:
            check_glb(dest / name, heatmap)
        scene = trimesh.load_scene(dest / name, process=False)
        expected = (
            {"garment"} if name == bundle.garment_obj else {"mannequin", "garment"}
        )
        require(
            len(scene.graph.nodes_geometry) == len(expected),
            f"Wrong object count in {name}",
        )
        loaded = {}
        for node in scene.graph.nodes_geometry:
            transform, key = scene.graph[node]
            mesh = scene.geometry[key].copy()
            mesh.apply_transform(transform)
            material = getattr(mesh.visual, "material", None)
            label = key if is_glb else getattr(material, "name", None)
            require(
                label in expected and label not in loaded,
                f"Unexpected mesh/material {label} in {name}",
            )
            loaded[label] = mesh
            check_geometry(mesh, label)
            if name == bundle.scene_glb:
                surface[label] = mesh
            else:
                require(
                    mesh.triangles.shape == surface[label].triangles.shape
                    and np.allclose(
                        mesh.triangles, surface[label].triangles, atol=8e-7, rtol=0
                    ),
                    f"{label} surface, winding or world alignment disagrees in {name}",
                )
            if label == "mannequin" and is_glb:
                require(
                    np.allclose(
                        np.asarray(material.baseColorFactor)[:3] / 255, CLAY, atol=0.005
                    )
                    and np.isclose(material.roughnessFactor, 0.72)
                    and material.metallicFactor == 0,
                    "Incorrect studio clay PBR material",
                )
            if label == "garment" and heatmap:
                require(
                    np.array_equal(mesh.visual.vertex_colors, colors),
                    "Heatmap colors disagree with per-vertex fit measurements",
                )
            if label == "garment" and not heatmap:
                uv = mesh.visual.uv
                require(
                    np.shape(uv) == (len(mesh.vertices), 2)
                    and np.isfinite(uv).all()
                    and uv.min() >= -1e-6
                    and uv.max() <= 1 + 1e-6,
                    f"Missing or invalid garment texture coordinates in {name}",
                )
                require(
                    np.allclose(
                        uv[mesh.faces],
                        surface[label].visual.uv[surface[label].faces],
                        atol=1e-6,
                    ),
                    f"Garment UV mapping differs in {name}",
                )
                img = material.baseColorTexture if is_glb else material.image
                require(
                    img is not None and np.array_equal(img.convert("RGB"), pixels),
                    f"Missing or incorrect garment texture in {name}",
                )
                if is_glb:
                    require(
                        np.isclose(material.roughnessFactor, params.roughness)
                        and material.metallicFactor == params.metallic
                        and bool(material.normalTexture is not None)
                        == bool(bundle.normal_map),
                        f"Incorrect garment PBR material in {name}",
                    )
        if len(expected) == 2:
            require(
                abs(scene.bounds[0, 1]) < 2e-6
                and np.max(np.abs(scene.bounds.mean(axis=0)[[0, 2]])) < 2e-6,
                f"{name} is not centered on the ground plane",
            )
    require(
        (len(surface["mannequin"].vertices), len(surface["garment"].vertices))
        == (metrics.body_vertices, metrics.garment_vertices),
        "Reported vertex counts differ from GLB",
    )
    # Check the portable bundle against the upstream data, independently of
    # agreement between OBJ and GLB. An open sleeve has no signed volume;
    # compare its sewn component winding to the underlying mannequin exterior.
    body = trimesh.load_mesh(run_dir / INPUTS[1], process=False)
    apose = trimesh.load_mesh(run_dir / INPUTS[0], process=False)
    source = load_world_cloth(run_dir / INPUTS[3])
    require(
        np.array_equal(source.visual.material.baseColorTexture.convert("RGB"), pixels),
        "Albedo differs from Stage 3's photographic texture",
    )
    require(
        np.allclose(source.visual.uv, surface["garment"].visual.uv, atol=1e-6),
        "Export changed the Stage 3 UV coordinates",
    )
    cloth = orient_garment(source, body)
    transform = scene_transform(apose.vertices, body.vertices, cloth.vertices)
    require(
        np.allclose(transform, bundle.world_to_scene, atol=1e-7, rtol=0),
        "Incorrect MHR-to-asset transform in manifest",
    )
    for label, original in (("mannequin", body), ("garment", cloth)):
        original.apply_transform(transform)
        asset = surface[label]
        require(
            np.allclose(original.vertices, asset.vertices, atol=8e-7, rtol=0)
            and np.array_equal(original.faces, asset.faces),
            f"{label} geometry differs from the oriented, grounded input",
        )
    return metrics.model_dump()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=42)
    print(json.dumps(verify(cli.parse_args().run_dir), indent=2))


if __name__ == "__main__":
    main()
