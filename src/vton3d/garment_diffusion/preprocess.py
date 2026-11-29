"""Prepare paired, orthographic CLIP patch features and GarmentCode pattern shards."""

import argparse
import fcntl
import hashlib
import io
import json
import os
import shutil
import tempfile
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from vton3d.stage3_drape.audit_render import _rasterize

from .storage import CLIP, CLIP_REV, DATA_REV, DATASET, SPLIT_FILE, root, scratch_path

SIZE = 224
OFFICIAL_NAMES = {"training": "train", "validation": "val", "test": "test"}


def official_splits(raw):
    source = json.loads(raw)
    if set(source) != set(OFFICIAL_NAMES):
        raise ValueError(f"Unexpected official split keys {list(source)}")
    result = {}
    for key, paths in source.items():
        for path in paths:
            if path in result:
                raise ValueError(f"Garment repeated in official split: {path}")
            result[path] = OFFICIAL_NAMES[key]
    return result


def render_views(vertices, faces, colors):
    """Render both sides using one Y-up camera framing and per-pixel Z tests."""
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or not len(vertices)
        or faces.ndim != 2
        or faces.shape[1] != 3
        or not len(faces)
        or not np.isfinite(vertices).all()
        or faces.min() < 0
        or faces.max() >= len(vertices)
    ):
        raise ValueError("Expected a nonempty, finite triangle mesh")
    lo, hi = vertices.min(0), vertices.max(0)
    extent = (hi - lo)[:2].max()
    if extent <= 0:
        raise ValueError("Degenerate garment bounding box")
    points = vertices - (lo + hi) / 2
    scale = 0.90 * SIZE / extent
    tri = points[faces]
    face_normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals = np.zeros_like(points)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], face_normals)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)
    views = []
    for side in (1, -1):
        xy = np.column_stack((side * points[:, 0], -points[:, 1]))
        projected = np.column_stack((SIZE / 2 + scale * xy, side * points[:, 2]))
        camera_normals = normals * [side, 1, side]
        camera_normals *= np.where(camera_normals[:, 2:] < 0, -1, 1)
        diffuse = np.clip(camera_normals @ [-0.35, 0.5, 0.79], 0, 1)
        rim = (1 - camera_normals[:, 2]) ** 3
        light = 0.58 + 0.4 * diffuse + 0.13 * rim
        rgb = _rasterize(
            projected, faces, colors, light, SIZE, SIZE, background=(255, 255, 255)
        )
        if not np.any(rgb < 255):
            raise ValueError("Garment has no visible triangles in orthographic view")
        views.append(Image.fromarray(rgb))
    return views


def render_mesh_bytes(raw, seed):
    import trimesh

    mesh = trimesh.load(io.BytesIO(raw), file_type="ply", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
        raise ValueError("sim_mesh must contain a triangulated PLY garment")
    rng = np.random.default_rng(seed)
    # Color in garment coordinates so the same fabric continues around the back.
    y = mesh.vertices[:, 1]
    y = (y - y.min()) / max(np.ptp(y), 1e-12)
    y = y[mesh.faces].mean(1)
    primary = rng.integers(45, 200, size=3)
    secondary = np.clip(primary * 0.45 + rng.integers(10, 85, size=3), 20, 210)
    style = rng.integers(3)
    if style == 0:
        alternate = np.zeros(len(y), dtype=bool)
    elif style == 1:
        alternate = (y * rng.integers(5, 13) + rng.random()) % 1 < 0.35
    else:
        alternate = y > rng.uniform(0.35, 0.65)
    colors = np.where(alternate[:, None], secondary, primary)
    return render_views(mesh.vertices, mesh.faces, colors)


class FrozenCLIP:
    def __init__(self, device):
        dest = scratch_path(root() / "checkpoints/pretrained/clip-vit-large-patch14")
        os.environ["HF_HUB_OFFLINE"] = "1"
        from transformers import CLIPImageProcessor, CLIPVisionModel

        self.device = torch.device(device)
        source = str(dest) if dest.is_dir() else CLIP
        kwargs = {
            "local_files_only": True,
            "revision": CLIP_REV,
            "cache_dir": str(Path(os.environ["HF_HOME"]) / "hub"),
        }
        try:
            self.processor = CLIPImageProcessor.from_pretrained(source, **kwargs)
            self.model, info = CLIPVisionModel.from_pretrained(
                source, torch_dtype=torch.bfloat16, output_loading_info=True, **kwargs
            )
            errors = {
                k: info[k]
                for k in ("missing_keys", "mismatched_keys", "error_msgs")
                if info.get(k)
            }
            if errors:
                raise RuntimeError(f"Incomplete CLIP vision checkpoint: {errors}")
        except OSError as exc:
            raise RuntimeError(
                "Stage CLIP on the login node with download_garmentcodedata.py --with-clip"
            ) from exc
        self.model.requires_grad_(False).eval().to(self.device)

    @torch.inference_mode()
    def encode(self, images):
        pixels = self.processor(images=list(images), return_tensors="pt").pixel_values
        hidden = self.model(
            pixel_values=pixels.to(self.device, dtype=torch.bfloat16)
        ).last_hidden_state
        patches = hidden[:, 1:]  # Exclude the pooled CLS position.
        if patches.shape[1:] != (256, 1024):
            raise ValueError(f"Unexpected CLIP spatial features {tuple(patches.shape)}")
        return patches.to(device="cpu", dtype=torch.bfloat16).contiguous()


def _rows(path, batch, body, kinds):
    """Bound decoded batches even when all kinds share a multi-GB row group."""
    import pyarrow.parquet as pq

    source = pq.ParquetFile(path, pre_buffer=False)
    columns = ["batch", "body", "element", "kind", "data", "sha256"]
    for chunk in source.iter_batches(batch_size=8, columns=columns, use_threads=False):
        for i, kind in enumerate(chunk.column("kind").to_pylist()):
            if kind not in kinds:
                continue
            if int(chunk.column("batch")[i].as_py()) != batch or chunk.column("body")[
                i
            ].as_py() != body.removesuffix("_body"):
                raise ValueError(f"Unexpected batch/body in {path} at {kind} row")
            element = chunk.column("element")[i].as_py()
            raw = chunk.column("data")[i].as_py()
            digest = hashlib.sha256(raw).hexdigest()
            if digest != chunk.column("sha256")[i].as_py():
                raise ValueError(f"SHA256 mismatch in {path}: {element}/{kind}")
            yield element, kind, raw, digest


def _batch_records(path, batch, body, split_map, coverage):
    """Join rows by identity independent of order. Only smaller pattern bytes are indexed."""
    import yaml

    patterns = {}
    metadata = {}
    for element, kind, raw, digest in _rows(
        path, batch, body, {"specification", "design_params"}
    ):
        index = patterns if kind == "specification" else metadata
        if element in index:
            raise ValueError(f"Duplicate {element}/{kind} in {path}")
        if kind == "specification":
            patterns[element] = raw, digest
        else:
            design = yaml.load(
                raw, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)
            )["design"]
            meta = design["meta"]
            upper, lower = meta["upper"]["v"], meta["bottom"]["v"]
            metadata[element] = (
                bool(upper and not lower),
                bool(upper and lower and "skirt" in lower.lower()),
            )
    for element, _, mesh, mesh_digest in _rows(path, batch, body, {"sim_mesh"}):
        if element not in patterns:
            raise ValueError(
                f"Duplicate sim_mesh or missing specification: {path}/{element}"
            )
        raw, spec_digest = patterns.pop(element)
        garment = f"garments_5000_{batch}/{body}/{element}"
        # The source split identifies designs through their default-body paths.
        split_id = f"garments_5000_{batch}/default_body/{element}"
        if split_id not in split_map:
            coverage["outside_official_split"] += 1
            continue
        if element not in metadata:
            raise ValueError(f"Missing design_params: {garment}")
        top, dress = metadata[element]
        yield (
            garment,
            split_map[split_id],
            json.loads(raw),
            mesh,
            top,
            dress,
            spec_digest,
            mesh_digest,
        )
    if patterns:
        raise ValueError(f"Missing sim_mesh in {path} for {next(iter(patterns))}")


class _Shards:
    def __init__(self, directory, limit):
        self.directory = directory
        self.limit = limit
        self.buffers = defaultdict(list)
        self.index = {split: [] for split in OFFICIAL_NAMES.values()}
        self.count = 0
        self.total = self.squares = None
        for split in self.index:
            (directory / split).mkdir()

    def add(self, split, record):
        if split == "train":
            edges = record["edge_tokens"]
            values = edges[edges[..., -1].bool()].double()
            if self.count == 0:
                self.total = torch.zeros(values.shape[-1], dtype=torch.float64)
                self.squares = torch.zeros_like(self.total)
            self.count += len(values)
            self.total += values.sum(0)
            self.squares += values.square().sum(0)
        self.buffers[split].append(record)
        if len(self.buffers[split]) >= self.limit:
            self.flush(split)

    def flush(self, split):
        rows = self.buffers[split]
        if rows:
            filename = f"{split}/shard-{len(self.index[split]):05d}.pt"
            torch.save(rows, self.directory / filename)
            self.index[split].append(
                {
                    "file": filename,
                    "count": len(rows),
                    "collared_top_indices": [
                        i for i, r in enumerate(rows) if r["is_collared_top"]
                    ],
                    "dress_indices": [i for i, r in enumerate(rows) if r["is_dress"]],
                }
            )
            rows.clear()

    def finish(self):
        if not self.count:
            raise ValueError("No valid training edges in requested official split")
        for split in self.index:
            self.flush(split)
        mean = self.total / self.count
        std = (self.squares / self.count - mean.square()).clamp_min(0).sqrt()
        std[std < 1e-6] = 1
        mean[-1], std[-1] = 0, 1
        torch.save(
            {"mean": mean.float(), "std": std.float(), "count": self.count},
            self.directory / "norm_stats.pt",
        )


@contextmanager
def _generation():
    """Publish a complete snapshot in one rename. Readers can pin shards.resolve()."""
    base = root()
    base.mkdir(parents=True, exist_ok=True)
    current = base / "shards"
    with scratch_path(base / ".prep.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if current.exists() and not current.is_symlink() and any(current.iterdir()):
            raise ValueError(f"{current} is already populated by another writer")
        temp = Path(tempfile.mkdtemp(dir=base, prefix="shards-build-"))
        link = temp.with_name("." + temp.name + ".link")
        try:
            yield temp
            link.symlink_to(temp.name, target_is_directory=True)
            if current.is_dir() and not current.is_symlink():
                current.rmdir()  # Support an empty scratch directory created during setup.
            os.replace(link, current)
        except BaseException:
            if link.is_symlink():
                link.unlink()
            shutil.rmtree(temp)
            raise


def prepare(args):
    from .tokenizer import tokenize_spec

    raw = scratch_path(root() / "raw_parquet")
    split_bytes = (raw / SPLIT_FILE).read_bytes()
    split_map = official_splits(split_bytes)
    encoder = FrozenCLIP(args.device)
    coverage = Counter()
    dimensions = Counter()
    grid = Image.new("RGB", (8 * SIZE, 4 * SIZE), "white")
    preview_count = 0
    images, queue = [], []
    with _generation() as directory:
        shards = _Shards(directory, args.shard_size)

        def encode_pending():
            if not queue:
                return
            features = encoder.encode(images).reshape(len(queue), 2, 256, 1024)
            for (split, row), clip in zip(queue, features):
                row["clip"] = clip.clone()  # Store only this garment's backing storage.
                shards.add(split, row)
            queue.clear()
            images.clear()

        for batch in dict.fromkeys(args.batches):
            path = raw / args.body / f"batch-{batch:02d}.parquet"
            for (
                garment,
                split,
                spec,
                mesh,
                top,
                dress,
                spec_sha,
                mesh_sha,
            ) in _batch_records(path, batch, args.body, split_map, coverage):
                panels = spec["pattern"]["panels"]
                m, n = len(panels), max(len(p["edges"]) for p in panels.values())
                dimensions[f"{m}x{n}"] += 1
                coverage[f"{split}_seen"] += 1
                if m > args.max_panels or n > args.max_edges_per_panel:
                    coverage[f"{split}_over_capacity"] += 1
                    continue
                encoded = tokenize_spec(spec, args.max_panels, args.max_edges_per_panel)
                pairs = encoded["stitches"].triu(1).nonzero()
                flags = encoded["flips"][pairs[:, 0], pairs[:, 1]]
                names = encoded["panel_names"]
                collared = any(
                    "collar" in p.lower() or "lapel" in p.lower() for p in names
                )
                row = {
                    "id": garment,
                    "edge_tokens": encoded["edge_tokens"],
                    "panel_names": names,
                    "stitch_pairs": pairs.int(),
                    "stitch_flips": flags.bool(),
                    "is_collared_top": bool(top and collared),
                    "is_dress": dress,
                    "spec_sha256": spec_sha,
                    "mesh_sha256": mesh_sha,
                }
                seed = int.from_bytes(
                    hashlib.blake2b(
                        f"{args.seed}:{garment}".encode(), digest_size=8
                    ).digest(),
                    "little",
                )
                views = render_mesh_bytes(mesh, seed)
                if preview_count < 16:
                    col, line = preview_count % 4, preview_count // 4
                    for j, image in enumerate(views):
                        grid.paste(image, ((2 * col + j) * SIZE, line * SIZE))
                    preview_count += 1
                queue.append((split, row))
                images.extend(views)
                if len(queue) >= args.clip_batch_size:
                    encode_pending()
                coverage[f"{split}_kept"] += 1
            print(f"batch {batch:02d}: {dict(coverage)}", flush=True)
        encode_pending()
        shards.finish()
        grid.save(directory / "debug_renders.png")
        manifest = dict(
            dataset=DATASET,
            dataset_revision=DATA_REV,
            clip=CLIP,
            clip_revision=CLIP_REV,
            split_sha256=hashlib.sha256(split_bytes).hexdigest(),
            source_license="CC BY 4.0",
            upstream="https://doi.org/10.3929/ethz-b-000690432",
            coverage=coverage,
            panel_edge_histogram=dimensions,
            splits=shards.index,
            **vars(args),
        )
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--body", choices=["default_body", "random_body"], default="default_body"
    )
    parser.add_argument("--batches", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--shard-size", type=int, default=512)
    parser.add_argument("--max-panels", type=int, default=24)
    parser.add_argument("--max-edges-per-panel", type=int, default=20)
    parser.add_argument(
        "--clip-batch-size",
        type=int,
        default=8,
        help="Garments per forward pass (two images each)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if (
        min(
            args.shard_size,
            args.clip_batch_size,
            args.max_panels,
            args.max_edges_per_panel,
        )
        <= 0
    ):
        parser.error("Shard, CLIP batch, panel and edge capacities must be positive")
    if not 0 <= min(args.batches) <= max(args.batches) <= 35:
        parser.error("Batch numbers must be between 0 and 35")
    prepare(args)


if __name__ == "__main__":
    main()
