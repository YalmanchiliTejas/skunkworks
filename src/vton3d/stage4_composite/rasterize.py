"""Rasterize in Stage 1's original photo pixels and positive OpenCV camera-depth meters."""

import argparse
import io
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from vton3d.schemas import BodyArtifact, Camera
from vton3d.stage1_body.artifacts import check_mesh, read_obj
from vton3d.stage1_body.rasterize import project


@dataclass(frozen=True)
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray
    uv: np.ndarray | None = None
    texture: np.ndarray | None = None


@dataclass(frozen=True)
class Layer:
    depth: np.ndarray
    albedo: np.ndarray
    shaded: np.ndarray
    normal: np.ndarray


def _texture(path):
    # Stage 3 publishes one mesh with one embedded photographic PBR base color.
    with path.open("rb") as stream:
        magic, version, _, size, typ = struct.unpack("<4sIII4s", stream.read(20))
        if (magic, version, typ) != (b"glTF", 2, b"JSON"):
            raise ValueError("Expected a binary glTF 2.0 draped garment")
        document = json.loads(stream.read(size))
        _, typ = struct.unpack("<I4s", stream.read(8))
        if typ != b"BIN\x00":
            raise ValueError("Expected embedded GLB buffer")
        (primitive,) = document["meshes"][0]["primitives"]
        material = document["materials"][primitive["material"]]["pbrMetallicRoughness"]
        texture = document["textures"][material["baseColorTexture"]["index"]]
        source = document["images"][texture["source"]]
        view = document["bufferViews"][source["bufferView"]]
        if view["buffer"] != 0:
            raise ValueError("Garment texture must be embedded in the GLB")
        stream.seek(view.get("byteOffset", 0), 1)
        with Image.open(io.BytesIO(stream.read(view["byteLength"]))) as image:
            return np.array(image.convert("RGB"))


def load_scene(run_dir):
    root = Path(run_dir)
    body_dir = root / "stage1/refined"
    body = BodyArtifact.model_validate_json((body_dir / "body.json").read_text())
    vertices, faces = read_obj(body_dir / body.body_posed)
    garment_dir = root / "stage3"
    positions, uv, triangles = [], [], []
    with (garment_dir / "draped_garment.obj").open() as source:
        for line in source:
            fields = line.split()
            if not fields or fields[0].startswith("#"):
                continue
            if fields[0] == "v":
                positions.append([float(x) for x in fields[1:4]])
            elif fields[0] == "vt":
                uv.append([float(x) for x in fields[1:3]])
            elif fields[0] == "f":
                indices = [ref.split("/") for ref in fields[1:]]
                if any(len(ref) < 2 or ref[0] != ref[1] for ref in indices):
                    raise ValueError("Expected Stage 3's per-vertex OBJ UVs")
                triangles.append([int(ref[0]) - 1 for ref in indices])
    positions, triangles, uv = np.array(positions), np.array(triangles), np.array(uv)
    check_mesh(positions, triangles)
    if uv.shape != (len(positions), 2) or not np.isfinite(uv).all():
        raise ValueError("Missing or invalid UVs in Stage 3 OBJ")
    return Mesh(vertices, faces), Mesh(
        positions, triangles, uv, _texture(garment_dir / "draped_garment.glb")
    )


def _samples(fixed, width, height):
    # Match Stage 1's rounded 1/16-pixel OpenCV polygon coverage, including thin edges.
    lo = np.maximum(fixed.min(axis=1) // 16 - 1, 0)
    hi = np.minimum(fixed.max(axis=1) // 16 + 3, [width, height])
    ids, pixel_ids = [], []
    count = 0
    for i, ((x0, y0), (x1, y1)) in enumerate(zip(lo, hi)):
        if x1 <= x0 or y1 <= y0:
            continue
        tile = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillConvexPoly(tile, (fixed[i] - lo[i] * 16).astype(np.int32), 1, shift=4)
        y, x = np.nonzero(tile)
        ids.append(np.full(len(y), i, dtype=np.int32))
        pixel_ids.append((y + y0) * width + x + x0)
        count += len(y)
        if count >= 150_000:
            yield np.concatenate(ids), np.concatenate(pixel_ids)
            ids, pixel_ids, count = [], [], 0
    if ids:
        yield np.concatenate(ids), np.concatenate(pixel_ids)


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _weights(pixels, projected):
    a, b, c = projected.transpose(1, 0, 2)
    ab, ac, ap = b - a, c - a, pixels - a
    det = _cross(ab, ac)
    stable = np.abs(det) > 1e-12
    denominator = np.where(stable, det, 1)
    v, w = _cross(ap, ac) / denominator, _cross(ab, ap) / denominator
    result = np.column_stack([1 - v - w, v, w])
    # At an edge-on triangle interpolate along its longest projected edge.
    if not stable.all():
        t = projected[~stable]
        starts = np.arange(len(t))
        edges = np.roll(t, -1, axis=1) - t
        lengths = np.sum(edges**2, axis=2)
        longest = np.argmax(lengths, axis=1)
        delta = pixels[~stable] - t[starts, longest]
        fraction = np.sum(edges[starts, longest] * delta, axis=1) / np.maximum(
            lengths[starts, longest], 1e-14
        )
        edge_weights = np.zeros((len(t), 3))
        edge_weights[starts, longest] = 1 - fraction
        edge_weights[starts, (longest + 1) % 3] = fraction
        result[~stable] = edge_weights
    # OpenCV includes a fringe of covered edge pixels just outside the analytic face.
    result = np.maximum(result, 0)
    return result / result.sum(axis=1, keepdims=True)


def _normalize(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-20)


def _sample_rgb(texture, uv):
    x, y = np.clip(uv, 0, 1).T
    h, w = texture.shape[:2]
    x, y = x * (w - 1), (1 - y) * (h - 1)
    i, j = x.astype(int), y.astype(int)
    x1, y1 = np.minimum(i + 1, w - 1), np.minimum(j + 1, h - 1)
    dx, dy = (x - i)[:, None], (y - j)[:, None]
    return np.rint(
        (1 - dy) * ((1 - dx) * texture[j, i] + dx * texture[j, x1])
        + dy * ((1 - dx) * texture[y1, i] + dx * texture[y1, x1])
    ).astype(np.uint8)


def render_mesh(mesh, camera):
    # project() applies Rx(180) + t_cv; positive camera Z points away from the lens.
    uv_pixel = project(mesh.vertices, camera)
    fixed = np.rint(uv_pixel * 16)
    if np.abs(fixed).max() >= 2**30:
        raise ValueError("Projection exceeds Stage 1 coordinate range")
    rotation = np.asarray(camera.rotation_world_to_camera)
    xyz = mesh.vertices @ rotation.T + camera.translation_m
    inv_z = 1 / xyz[:, 2]
    projected = uv_pixel[mesh.faces]
    n = camera.height * camera.width
    depth = np.full(n, np.inf, np.float32)
    facets = np.full(n, -1, np.int32)
    weights = np.zeros((n, 3), np.float32)
    for ids, pixels in _samples(
        fixed.astype(np.int32)[mesh.faces], camera.width, camera.height
    ):
        y, x = np.divmod(pixels, camera.width)
        bary = _weights(np.column_stack([x, y]), projected[ids])
        q = bary * inv_z[mesh.faces[ids]]
        distances = 1 / q.sum(axis=1)
        np.minimum.at(depth, pixels, distances.astype(np.float32))
        nearest = distances.astype(np.float32) == depth[pixels]
        chosen = pixels[nearest]
        facets[chosen] = ids[nearest]
        weights[chosen] = q[nearest] * distances[nearest, None]
    normals = np.zeros_like(xyz)
    tri = xyz[mesh.faces]
    face_normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    for corner in mesh.faces.T:
        np.add.at(normals, corner, face_normals)
    normals = _normalize(normals)
    hit = facets >= 0
    corners = mesh.faces[facets[hit]]
    q = weights[hit, :, None]
    surface = _normalize(np.sum(normals[corners] * q, axis=1))
    # The cloth is double sided. Orient its lighting normal toward the lens.
    eye = -np.sum(xyz[corners] * q, axis=1)
    surface[np.sum(eye * surface, axis=1) < 0] *= -1
    rgb = np.zeros((n, 3), np.uint8)
    if mesh.texture is None:
        rgb[hit] = [170, 173, 179]
    else:
        rgb[hit] = _sample_rgb(mesh.texture, (mesh.uv[corners] * q).sum(axis=1))
    lambert = np.maximum(0, surface @ _normalize(np.array([-0.35, -0.65, -1.0])))
    hemi = 0.5 - 0.5 * surface[:, 1]
    shaded, normal = np.zeros_like(rgb), np.zeros_like(rgb)
    shaded[hit] = np.clip(
        np.rint(rgb[hit] * (0.44 + 0.19 * hemi + 0.48 * lambert)[:, None]), 0, 255
    )
    normal[hit] = np.rint(127.5 * (surface + 1))
    shape = (camera.height, camera.width)
    return Layer(
        depth.reshape(shape), *(a.reshape(*shape, 3) for a in (rgb, shaded, normal))
    )


def visibility(depth_body, depth_garment, eps=0.008):
    if not np.isfinite(eps) or eps < 0:
        raise ValueError("Occlusion tolerance must be finite and nonnegative")
    return np.isfinite(depth_garment) & (depth_garment < depth_body + eps)


def _inverse_depth(depth):
    out = np.zeros(depth.shape, np.uint8)
    finite = np.isfinite(depth)
    if finite.any():
        inverse = 1 / depth[finite]
        span = np.ptp(inverse)
        out[finite] = (
            np.rint(1 + 254 * (inverse - inverse.min()) / span) if span > 0 else 255
        )
    return out


def run(run_dir, seed=42, eps=0.008):
    start = perf_counter()
    root = Path(run_dir)
    camera = Camera.model_validate_json(
        (root / "stage1/refined/camera.json").read_text()
    )
    with Image.open(root / "stage1/person.png") as source:
        if source.size != (camera.width, camera.height):
            raise ValueError("Stage 1 photo and refined camera dimensions disagree")
        person = np.array(source.convert("RGB"))
    body, garment = load_scene(root)
    body, garment = render_mesh(body, camera), render_mesh(garment, camera)
    raw = np.isfinite(garment.depth)
    vis = visibility(body.depth, garment.depth, eps)
    if not vis.any():
        raise ValueError("No garment visible in the Stage 1 camera")
    coarse = person.copy()
    coarse[vis] = garment.shaded[vis]
    output = root / "stage4"
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as scratch:
        temp = Path(scratch)
        for name, data in {
            "albedo": garment.albedo,
            "shaded_albedo": garment.shaded,
            "depth_body": _inverse_depth(body.depth),
            "depth": _inverse_depth(np.where(vis, garment.depth, body.depth)),
            "normal": garment.normal,
            "mask_garment_raw": raw.astype("uint8") * 255,
            "vis_mask": vis.astype("uint8") * 255,
            "coarse_composite": coarse,
        }.items():
            Image.fromarray(data).save(temp / f"{name}.png")
        np.save(temp / "depth_body.npy", body.depth, allow_pickle=False)
        np.save(temp / "depth_garment.npy", garment.depth, allow_pickle=False)
        stats = {"latency_sec": perf_counter() - start, "eps": eps, "seed": seed}
        (output / "composite.json").unlink(missing_ok=True)
        (output / "raster_metrics.json").unlink(missing_ok=True)
        for file in temp.iterdir():
            file.replace(output / file.name)
        manifest = temp / "raster_metrics.json"
        manifest.write_text(json.dumps(stats, indent=2) + "\n")
        manifest.replace(output / manifest.name)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eps", type=float, default=0.008)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
