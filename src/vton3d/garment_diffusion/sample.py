"""Sample a template-free GarmentCode pattern into a scratch run directory."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.spatial import QhullError
from scipy.spatial.transform import Rotation

from .storage import root, scratch_path


def white_square(rgba):
    """Center the masked garment in a white 224px square, matching renderer framing."""
    bounds = rgba.getchannel("A").getbbox()
    if bounds is None:
        raise ValueError("Garment foreground is empty")
    patch = rgba.crop(bounds)
    scale = 202 / max(patch.size)
    size = tuple(max(1, round(scale * x)) for x in patch.size)
    patch = patch.resize(size, Image.Resampling.LANCZOS)
    square = Image.new("RGB", (224, 224), "white")
    square.paste(patch, tuple((224 - x) // 2 for x in size), patch.getchannel("A"))
    return square


def _frame_mask(mask):
    bounds = mask.getbbox()
    if bounds is None:
        raise ValueError("Empty silhouette")
    crop = mask.crop(bounds)
    size = tuple(max(1, round(202 * x / max(crop.size))) for x in crop.size)
    framed = Image.new("L", (224, 224))
    framed.paste(
        crop.resize(size, Image.Resampling.NEAREST), tuple((224 - x) // 2 for x in size)
    )
    return np.asarray(framed) > 0


def _silhouettes(pattern):
    # Orthographic silhouettes are unions of the projected filled panels. Depth
    # cannot change occupancy; the -Z view reverses camera X in the Y-up frame.
    outlines = []
    for panel in pattern.pattern.panels.values():
        xy = np.asarray(panel.vertices, dtype=float)
        xyz = Rotation.from_euler("XYZ", panel.rotation, degrees=True).apply(
            np.column_stack((xy, np.zeros(len(xy))))
        ) + np.asarray(panel.translation)
        outlines.append(xyz[:, :2] * [1, -1])
    points = np.concatenate(outlines)
    low, high = points.min(axis=0), points.max(axis=0)
    extent = (high - low).max()
    if not np.isfinite(extent) or extent <= 0:
        raise ValueError("Degenerate A-pose silhouette")
    canvas = Image.new("L", (224, 224))
    draw = ImageDraw.Draw(canvas)
    for loop in outlines:
        projected = (loop - (low + high) / 2) * (201 / extent) + 111.5
        draw.polygon([tuple(p) for p in projected.round().astype(int)], fill=255)
    front = _frame_mask(canvas)
    return front, np.fliplr(front)


def rank_candidates(predictions, metadata, masks):
    from vton3d.schemas import DiffusionCandidate
    from .diffusion import decode_prediction
    from .stage2_adapter import to_stage3_spec, validate_topology

    targets = [_frame_mask(mask) for mask in masks]
    reports = []
    winner = best_spec = best_pattern = None
    best_iou = -1
    for i, (row, info) in enumerate(zip(predictions, metadata, strict=True)):
        diagnostics = dict(panel_count=0, pruned_stitches=0, rescued_stitches=0)
        try:
            spec = decode_prediction(*row, diagnostics=diagnostics)
            pattern = to_stage3_spec(spec)
            validate_topology(pattern)
            views = _silhouettes(pattern)
            ious = [
                np.count_nonzero(view & mask) / np.count_nonzero(view | mask)
                for view, mask in zip(views, targets)
            ]
            score = sum(ious) / len(ious)
            diagnostics.update(
                front_iou=ious[0],
                back_iou=ious[1] if len(ious) == 2 else None,
                combined_iou=score,
            )
            if score > best_iou:
                winner, best_iou, best_spec, best_pattern = i, score, spec, pattern
        except (
            ValueError,
            IndexError,
            ArithmeticError,
            QhullError,
            np.linalg.LinAlgError,
        ) as exc:
            diagnostics["error"] = f"{type(exc).__name__}: {exc}"
        reports.append(DiffusionCandidate(**info, **diagnostics))
    return best_spec, best_pattern, reports, winner


def _lift_conditioning(rgba):
    # Lift shadows modestly around the foreground median without altering alpha.
    rgb = np.asarray(rgba.convert("RGB"), dtype=np.float32)
    pivot = np.median(rgb[np.asarray(rgba.getchannel("A")) > 0])
    lifted = Image.fromarray(
        np.clip((rgb - pivot) * 1.12 + pivot + 14, 0, 255).astype("uint8")
    )
    lifted.putalpha(rgba.getchannel("A"))
    return lifted


def extract_diffusion(
    run_dir,
    *,
    checkpoint,
    garment=None,
    garment_back=None,
    garment_mask=None,
    seed=42,
    steps=100,
    cfg_scale=2.0,
    num_candidates=6,
    device="cuda",
):
    from vton3d.schemas import ExtractionMetrics, GarmentPatternArtifact
    from vton3d.stage2_garment.extract_pattern import extract_foreground

    root()
    os.environ["HF_HUB_OFFLINE"] = "1"
    if checkpoint is None:
        raise ValueError(
            "Provide a trained checkpoint with --gd-checkpoint or --checkpoint"
        )
    checkpoint = scratch_path(checkpoint)
    stage = scratch_path(Path(run_dir) / "stage2")
    if not 50 <= steps <= 100:
        raise ValueError("Use 50–100 DDIM steps")
    if num_candidates < 1 or not np.isfinite(cfg_scale) or cfg_scale < 0:
        raise ValueError(
            "Use a positive candidate count and a finite nonnegative CFG scale"
        )
    start = perf_counter()
    with Image.open(garment or stage / "garment.png") as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")
    front, mask, method = extract_foreground(image, garment_mask, seed)
    photos = [front]
    masks = [mask]
    back = None
    if garment_back:
        with Image.open(garment_back) as source:
            back, back_mask, _ = extract_foreground(
                ImageOps.exif_transpose(source), None, seed
            )
        photos.append(back)
        masks.append(back_mask)

    from .diffusion import load_sampler, sample_tokens
    from .preprocess import FrozenCLIP

    original_count = (num_candidates + 1) // 2
    lifted_count = num_candidates - original_count
    variants = [white_square(p) for p in photos]
    if lifted_count:
        variants.extend(white_square(_lift_conditioning(p)) for p in photos)
    encoder = FrozenCLIP(device)
    patches = encoder.encode(variants)
    del encoder
    metadata = []
    front_ids = []
    for i in range(num_candidates):
        lifted = i >= original_count
        offset = 0.5 * (i - original_count + 1) / lifted_count if lifted else 0.0
        metadata.append(
            dict(
                seed=seed + i,
                conditioning="contrast_lifted" if lifted else "original",
                cfg_scale=cfg_scale + offset,
            )
        )
        front_ids.append(len(photos) if lifted else 0)
    model, stats = load_sampler(checkpoint, device)
    predictions = sample_tokens(
        model,
        stats,
        patches[front_ids],
        patches[[i + 1 for i in front_ids]] if back is not None else None,
        steps=steps,
        cfg_scale=[m["cfg_scale"] for m in metadata],
        seeds=[m["seed"] for m in metadata],
    )
    spec, pattern, reports, winner = rank_candidates(zip(*predictions), metadata, masks)
    stage.mkdir(parents=True, exist_ok=True)
    artifact = GarmentPatternArtifact(
        backend="garment_diffusion",
        garment_back_rgba="garment_back_rgba.png" if back is not None else None,
    )
    metrics = ExtractionMetrics(
        size=None,
        seed=seed,
        latency_sec=perf_counter() - start,
        pattern_source="garment_diffusion",
        diffusion_checkpoint=str(checkpoint),
        mask_source=method,
        foreground_pixels=int(np.count_nonzero(mask)),
        candidates=tuple(reports),
        selected_candidate=winner,
        pruned_stitches=reports[winner].pruned_stitches if winner is not None else 0,
        rescued_stitches=reports[winner].rescued_stitches if winner is not None else 0,
    )
    if winner is None:
        # Preserve a previous successful extraction when a retry fails.
        path = stage / (
            "extraction_failed.json"
            if (stage / "garment.json").exists()
            else "extraction.json"
        )
        path.write_text(metrics.model_dump_json(indent=2))
        raise ValueError(
            f"All {num_candidates} candidates failed topology or rendering. See {path}"
        )
    with TemporaryDirectory(dir=stage) as tmp:
        out = Path(tmp)
        image.save(out / "garment.png")
        front.save(out / artifact.garment_rgba)
        mask.save(out / artifact.garment_mask)
        if back is not None:
            back.save(out / artifact.garment_back_rgba)
        (out / "garment_specification.json").write_text(json.dumps(spec, indent=2))
        (out / artifact.pattern_spec).write_text(
            pattern.model_dump_json(indent=2, exclude_defaults=True)
        )
        (out / "extraction.json").write_text(metrics.model_dump_json(indent=2))
        (out / "garment.json").write_text(artifact.model_dump_json(indent=2))
        for stale in (
            "extraction_failed.json",
            "metrics.json",
            "keypoints_front.json",
            "keypoints_back.json",
            "keypoints_debug.png",
        ):
            (stage / stale).unlink(missing_ok=True)
        if back is None:
            (stage / "garment_back_rgba.png").unlink(missing_ok=True)
        for item in out.iterdir():
            item.replace(stage / item.name)
    return artifact


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", type=Path, required=True)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--garment-front", dest="garment", type=Path, required=True)
    cli.add_argument("--garment-back", type=Path)
    cli.add_argument("--garment-mask", type=Path)
    cli.add_argument("--steps", type=int, default=100)
    cli.add_argument(
        "--cfg-scale",
        type=float,
        default=2.0,
        help="Base guidance for original photos; lifted candidates use up to 0.5 more",
    )
    cli.add_argument("--num-candidates", type=int, default=6)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    extract_diffusion(**vars(cli.parse_args()))


if __name__ == "__main__":
    main()
