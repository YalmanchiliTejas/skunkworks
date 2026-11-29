"""Fit a straight-edged GarmentCode template and extract foreground appearance."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import get_args

import cv2
import numpy as np
from PIL import Image, ImageOps

from vton3d.schemas import (
    ExtractionMetrics,
    GarmentPatternArtifact,
    PatternChoice,
    PatternSpec,
    TemplateName,
)

from .keypoints import detect_keypoints, measure_keypoints
from .silhouette_fit import (
    SIZE_FACTORS,
    closest_template,
    fit_cut,
    fitted_dimensions,
    grade_factor,
    measure_silhouette,
)
from .vlm import image_contract, offline_enabled

TEMPLATES = Path(__file__).resolve().parents[3] / "configs/garment_templates"


def load_pattern(name):
    return PatternSpec.model_validate_json((TEMPLATES / f"{name}.json").read_text())


def dimensions(spec):
    # Front vertices run from the hem along the right side to the underarm.
    xy = np.array(spec.pattern.panels["front"].vertices)
    return 2 * xy[2, 0], np.ptp(xy[:, 1])


def _repair_grabcut_pinholes(mask):
    """Preserve printed details misclassified as tiny islands of background."""
    height, width = mask.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (mask == 0).astype(np.uint8), connectivity=8
    )
    fill = np.zeros(count, dtype=bool)
    for i, (x, y, w, h, area) in enumerate(stats[1:], start=1):
        if area <= 12 and 0 < x and 0 < y and x + w < width and y + h < height:
            fill[i] = True
    return np.where(fill[labels], np.uint8(255), mask)


def extract_foreground(image, mask_path, seed):
    rgba = image.convert("RGBA")
    alpha = np.asarray(rgba.getchannel("A"))
    if mask_path is not None:
        with Image.open(mask_path) as source:
            mask = np.asarray(ImageOps.exif_transpose(source).convert("L"))
        if mask.shape != alpha.shape:
            raise ValueError(
                "Garment mask dimensions must match the displayed garment image"
            )
        if np.max(mask) <= 1:
            mask = mask * 255
        mask = (mask >= 128).astype(np.uint8) * 255
        method = "provided"
    elif np.min(alpha) < 255:
        mask = (alpha > 0).astype(np.uint8) * 255
        method = "alpha"
    else:
        rgb = np.array(rgba.convert("RGB"))
        height, width = rgb.shape[:2]
        if min(width, height) < 8:
            raise ValueError(
                "Garment image too small for GrabCut; provide --garment-mask"
            )
        cv2.setRNGSeed(seed % (2**31))
        border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1])).astype(float)
        bg = np.median(border, axis=0)
        distance = np.linalg.norm(rgb.astype(float) - bg, axis=2)
        threshold = max(12.0, np.percentile(np.linalg.norm(border - bg, axis=1), 75))
        labels = np.where(distance > threshold, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(
            "uint8"
        )
        labels[0, :] = labels[-1, :] = cv2.GC_BGD
        labels[:, 0] = labels[:, -1] = cv2.GC_BGD
        if np.any(labels == cv2.GC_PR_FGD):
            cv2.grabCut(rgb, labels, None, None, None, 5, cv2.GC_INIT_WITH_MASK)
        else:
            cv2.grabCut(
                rgb,
                labels,
                (1, 1, width - 2, height - 2),
                None,
                None,
                5,
                cv2.GC_INIT_WITH_RECT,
            )
        mask = _repair_grabcut_pinholes((labels % 2) * 255)
        method = "grabcut"
    if not mask.any():
        raise ValueError(
            "Garment foreground is empty; supply a nonempty --garment-mask"
        )
    output_alpha = alpha if method == "alpha" else mask
    rgba.putalpha(Image.fromarray(output_alpha))
    return rgba, Image.fromarray(mask), method


def extract(
    run_dir,
    *,
    seed=42,
    garment=None,
    garment_mask=None,
    garment_back=None,
    size="M",
    offline=False,
    template=None,
    backend="vlm_garmentcode_fallback",
    gd_checkpoint=None,
):
    start = perf_counter()
    if backend == "garment_diffusion":
        from vton3d.garment_diffusion.sample import extract_diffusion

        if template is not None or size != "M":
            raise ValueError(
                "Template selection and template size grading require the template backend"
            )
        return extract_diffusion(
            run_dir,
            checkpoint=gd_checkpoint,
            garment=garment,
            garment_mask=garment_mask,
            garment_back=garment_back,
            seed=seed,
        )
    if backend == "chatgarment":
        raise NotImplementedError(
            "ChatGarment is not configured; use --backend vlm_garmentcode_fallback"
        )
    if backend != "vlm_garmentcode_fallback":
        raise ValueError(f"Unknown pattern backend {backend!r}")
    stage = Path(run_dir) / "stage2"
    with Image.open(garment or stage / "garment.png") as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")
    rgba, mask, method = extract_foreground(image, garment_mask, seed)
    selection = "template"
    if template is None and (offline or offline_enabled()):
        templates = {name: load_pattern(name) for name in get_args(TemplateName)}
        template = closest_template(mask, templates)
        selection = "offline_silhouette_iou"
    if template:
        if template not in get_args(TemplateName):
            raise ValueError(f"Unknown garment template {template!r}")
        spec = load_pattern(template)
        width, length = (54.0, 70.0) if template == "t_shirt" else dimensions(spec)
        choice = PatternChoice(
            template=template, chest_width_cm=width, body_length_cm=length
        )
    else:
        choice, selection = image_contract(
            image,
            "Choose the closest sewing template from the schema. Estimate adult garment "
            "laid-flat underarm-to-underarm width and shoulder-to-hem length in centimeters. "
            "Account for garment cut, ignoring background and camera scale.",
            PatternChoice,
            seed,
        )
        spec = load_pattern(choice.template)
    if size not in SIZE_FACTORS:
        raise ValueError(f"Unknown garment size {size!r}")
    front_points = detect_keypoints(mask, image, "front")
    measurements = measure_silhouette(mask, spec, front_points)
    cut_measurements = measurements
    back = None
    if garment_back is not None:
        with Image.open(garment_back) as source:
            back, back_mask, _ = extract_foreground(
                ImageOps.exif_transpose(source), None, seed
            )
        back_points = detect_keypoints(back_mask, back, "back")
        if choice.template == "t_shirt":
            # Front and back can be independently cropped or photographed at
            # different scales. Combine dimensionless ratios for the cut.
            back_measurements = measure_keypoints(back_points)
            ratio = measurements["torso_length"] / back_measurements["torso_length"]
            cut_measurements = {
                key: 0.5 * (v + back_measurements[key] * ratio)
                for key, v in measurements.items()
            }
    fit = fitted_dimensions(spec, choice, cut_measurements)
    fitted = fit_cut(spec, fit, size)
    stage.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=stage) as scratch:
        output = Path(scratch)
        image.save(output / "garment.png")
        rgba.save(output / "garment_rgba.png")
        mask.save(output / "garment_mask.png")
        (output / "keypoints_front.json").write_text(
            json.dumps(asdict(front_points), indent=2) + "\n"
        )
        if back is not None:
            (output / "keypoints_back.json").write_text(
                json.dumps(asdict(back_points), indent=2) + "\n"
            )
            back.save(output / "garment_back_rgba.png")
        (output / "pattern_spec.json").write_text(
            fitted.model_dump_json(indent=2) + "\n"
        )
        from vton3d.stage3_drape.uv_project import write_uv_debug

        uv_outside = write_uv_debug(
            fitted,
            output / "garment_rgba.png",
            output / "garment_back_rgba.png" if back is not None else None,
            output / "keypoints_debug.png",
        )
        stats = ExtractionMetrics(
            uv_outside_mask_rate=uv_outside,
            seed=seed,
            latency_sec=perf_counter() - start,
            choice=choice,
            size=size,
            measurements_px=measurements,
            fitted_cm={
                key: value * grade_factor(size, choice.template == "t_shirt")
                for key, value in fit.items()
            },
            pattern_source=selection,
            mask_source=method,
            foreground_pixels=int(np.count_nonzero(np.asarray(mask))),
        )
        (output / "extraction.json").write_text(stats.model_dump_json(indent=2) + "\n")
        artifact = GarmentPatternArtifact(
            backend=backend,
            garment_back_rgba="garment_back_rgba.png" if back is not None else None,
        )
        (output / "garment.json").write_text(artifact.model_dump_json(indent=2) + "\n")
        # A changed image/pattern requires fresh material provenance.
        (stage / "metrics.json").unlink(missing_ok=True)
        if back is None:
            (stage / "garment_back_rgba.png").unlink(missing_ok=True)
            (stage / "keypoints_back.json").unlink(missing_ok=True)
        for file in output.iterdir():
            file.replace(stage / file.name)
    return artifact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Select the closest local template by silhouette",
    )
    parser.add_argument("--garment", type=Path)
    parser.add_argument("--garment-mask", type=Path)
    parser.add_argument("--garment-back", type=Path)
    parser.add_argument("--size", choices=SIZE_FACTORS, default="M")
    parser.add_argument("--template", choices=get_args(TemplateName))
    parser.add_argument(
        "--backend",
        default="vlm_garmentcode_fallback",
        choices=["chatgarment", "vlm_garmentcode_fallback", "garment_diffusion"],
    )
    parser.add_argument("--gd-checkpoint", type=Path)
    extract(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
