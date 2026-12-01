"""Sample a template-free GarmentCode pattern into a scratch run directory."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps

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


def extract_diffusion(
    run_dir,
    *,
    checkpoint,
    garment=None,
    garment_back=None,
    garment_mask=None,
    seed=42,
    steps=50,
    cfg_scale=1.0,
    device="cuda",
):
    from vton3d.schemas import ExtractionMetrics, GarmentPatternArtifact
    from vton3d.stage2_garment.extract_pattern import extract_foreground
    from vton3d.stage3_drape.build_panels import triangulate_panels

    from .stage2_adapter import to_stage3_spec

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
    start = perf_counter()
    with Image.open(garment or stage / "garment.png") as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")
    front, mask, method = extract_foreground(image, garment_mask, seed)
    views = [white_square(front)]
    back = None
    if garment_back:
        with Image.open(garment_back) as source:
            back, _, _ = extract_foreground(ImageOps.exif_transpose(source), None, seed)
        views.append(white_square(back))

    import torch

    from .diffusion import load_sampler, sample_patterns
    from .preprocess import FrozenCLIP

    encoder = FrozenCLIP(device)
    patches = encoder.encode(views)
    del encoder
    model, stats = load_sampler(checkpoint, device)
    (spec,) = sample_patterns(
        model,
        stats,
        patches[:1],
        patches[1:] if back is not None else None,
        steps=steps,
        cfg_scale=cfg_scale,
        generator=torch.Generator(device=device).manual_seed(seed),
    )
    pattern = to_stage3_spec(spec)
    triangulate_panels(pattern)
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
    cli.add_argument("--steps", type=int, default=50)
    cli.add_argument(
        "--cfg-scale",
        type=float,
        default=1.0,
        help="Use 1 for checkpoints trained without conditioning dropout",
    )
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    extract_diffusion(**vars(cli.parse_args()))


if __name__ == "__main__":
    main()
