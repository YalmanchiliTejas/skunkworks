"""Geometry-conditioned SDXL inpainting on an offline-capable CUDA device."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from vton3d.schemas import (
    CompositeArtifact,
    CompositeMetrics,
    ExtractionMetrics,
    TextilePrior,
    WarpMaterialParams,
)


def build_prompt(stage2):
    physics = json.loads((stage2 / "fabric_physics.json").read_text())
    fields = ("garment_category", "fabric_family", "weave_type", "drape_notes")
    descriptions = {key: physics.pop(key) for key in fields if key in physics}
    params = WarpMaterialParams.model_validate(physics)
    if set(descriptions) != set(fields):
        prior = TextilePrior.model_validate_json(
            (stage2 / "textile_prior.json").read_text()
        )
        extract = ExtractionMetrics.model_validate_json(
            (stage2 / "extraction.json").read_text()
        )
        descriptions = {
            "garment_category": extract.choice.template if extract.choice else "garment",
            "fabric_family": prior.fabric_family,
            "weave_type": prior.weave,
            "drape_notes": f"{prior.fit_intent} fit, {prior.fiber_composition}, {params.density_kg_m2 * 1000:g} GSM",
        } | descriptions
    category, fabric, weave, notes = (
        str(descriptions[k]).replace("_", " ") for k in fields
    )
    return (
        f"Photograph of a person wearing a {category} in {fabric}, {weave}, {notes}. "
        "Preserve the garment print, neckline, silhouette, folds and pose. "
        "Realistic textile weave, natural ambient occlusion and lighting matching the photograph."
    )


def geometry_masks(stage):
    with Image.open(stage / "vis_mask.png") as image:
        visible = np.asarray(image.convert("L")) > 0
    with Image.open(stage / "mask_garment_raw.png") as image:
        raw = np.asarray(image.convert("L")) > 0
    body = np.load(stage / "depth_body.npy", allow_pickle=False)
    garment = np.load(stage / "depth_garment.npy", allow_pickle=False)
    eps = float(json.loads((stage / "raster_metrics.json").read_text())["eps"])
    if (
        not np.isfinite(eps)
        or eps < 0
        or not (body.shape == garment.shape == raw.shape == visible.shape)
    ):
        raise ValueError("Inconsistent raster dimensions or occlusion tolerance")
    for depth in (body, garment):
        if np.isnan(depth).any() or (depth <= 0).any():
            raise ValueError(
                "Expected positive metric depths and +infinity for background"
            )
    if not np.array_equal(raw, np.isfinite(garment)) or not np.array_equal(
        visible, raw & (garment < body + eps)
    ):
        raise ValueError("Stage 4 visibility disagrees with the saved metric depths")
    if not visible.any():
        raise ValueError("No garment pixels visible in the person camera")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    allowed = cv2.dilate(visible.astype(np.uint8), kernel).astype(bool)
    # Body-only pixels have infinite garment depth. This also protects the face
    # and hands just beyond the original projected garment silhouette.
    allowed &= ~(body < garment - eps)
    # Keep raw garment pixels disallowed at an exact equality in the Z test.
    allowed &= ~raw | visible
    alpha = cv2.GaussianBlur(visible.astype(np.float32), (21, 21), 3)
    alpha[~allowed] = 0
    return visible, allowed, alpha


def _prepare(image, shape, padded, interp):
    resized = image.resize(shape, interp)
    canvas = Image.new(image.mode, padded)
    canvas.paste(resized)
    return canvas


def load_pipeline(artifact, offline):
    import torch
    from diffusers import (
        AutoencoderKL,
        ControlNetModel,
        StableDiffusionXLControlNetInpaintPipeline,
    )
    from huggingface_hub import snapshot_download

    if not torch.cuda.is_available():
        raise RuntimeError(
            "SDXL refinement requires a CUDA GPU and the Stage 4 render environment"
        )
    kwargs = {"torch_dtype": torch.float16, "local_files_only": offline}

    def checkpoint(repo):
        if not offline:
            return repo
        try:
            return snapshot_download(repo, local_files_only=True)
        except OSError as error:
            raise RuntimeError(
                f"Missing offline snapshot for {repo} under HF_HOME={os.getenv('HF_HOME')}"
            ) from error

    def weights(repo, subdir=""):
        where = checkpoint(repo)
        # Both full and fp16-only snapshots are supported. Loading full weights
        # with torch_dtype=float16 casts them when instantiated.
        folder = Path(where) / subdir
        variant = {"variant": "fp16"} if any(folder.glob("*.fp16.safetensors")) else {}
        return where, kwargs | variant

    repo, options = weights(artifact.vae)
    vae = AutoencoderKL.from_pretrained(repo, **options)
    repo, options = weights(artifact.controlnet)
    controlnet = ControlNetModel.from_pretrained(repo, **options)
    repo, options = weights(artifact.base_model, "unet")
    pipe = StableDiffusionXLControlNetInpaintPipeline.from_pretrained(
        repo,
        vae=vae,
        controlnet=controlnet,
        add_watermarker=False,
        **options,
    )
    pipe.load_ip_adapter(
        checkpoint(artifact.ip_adapter),
        subfolder="sdxl_models",
        weight_name="ip-adapter_sdxl.bin",
        image_encoder_folder="image_encoder",
        local_files_only=offline,
    )
    pipe.set_ip_adapter_scale(artifact.adapter_scale)
    if hasattr(pipe, "enable_vae_tiling"):
        pipe.enable_vae_tiling()
    else:
        pipe.vae.enable_tiling()
    memory = torch.cuda.get_device_properties(0).total_memory
    if memory < 12 * 1024**3:
        pipe.enable_sequential_cpu_offload()
        return pipe, "sequential_cpu"
    if memory < 20 * 1024**3:
        pipe.enable_model_cpu_offload()
        return pipe, "model_cpu"
    return pipe.to("cuda"), "cuda"


def refine(run_dir, seed=42, strength=0.35, local_files_only=None):
    import torch

    start = perf_counter()
    offline = bool(
        local_files_only
        or os.getenv("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes", "on")
    )
    steps = 30
    if not np.isfinite(strength) or not 1 / steps <= strength <= 1:
        raise ValueError(
            f"strength must yield at least one denoising step and be <= 1 (minimum {1 / steps:g})"
        )
    run_dir = Path(run_dir)
    stage = run_dir / "stage4"
    artifact = CompositeArtifact(prompt=build_prompt(run_dir / "stage2"))
    visible, allowed, alpha = geometry_masks(stage)
    with Image.open(run_dir / "stage1/person.png") as image:
        original = image.convert("RGB")
    size = original.size
    with Image.open(stage / artifact.coarse_composite) as image:
        coarse = image.convert("RGB")
    with Image.open(stage / artifact.depth) as image:
        depth = image.convert("RGB")
    if visible.shape != size[::-1] or coarse.size != size or depth.size != size:
        raise ValueError(
            "Conditioning images and person photo have different dimensions"
        )
    with Image.open(run_dir / "stage2/garment_rgba.png") as image:
        rgba = image.convert("RGBA")
        reference = Image.new("RGB", rgba.size, "white")
        reference.paste(rgba, mask=rgba.getchannel("A"))
    # Limit latent area and preserve the input aspect. Pad only at right/bottom;
    # undo padding before mapping the inpaint output into original camera pixels.
    scale = min(1.0, 1024 / max(size))
    shape = tuple(max(1, round(dim * scale)) for dim in size)
    padded = tuple(max(64, ((dim + 7) // 8) * 8) for dim in shape)
    mask = Image.fromarray(allowed.astype("uint8") * 255)
    net_mask = _prepare(mask, shape, padded, Image.Resampling.NEAREST)
    if not net_mask.getbbox():
        raise ValueError("Garment is smaller than one inference pixel")
    pipe, offload = load_pipeline(artifact, offline)
    with torch.inference_mode():
        generated = pipe(
            prompt=artifact.prompt,
            image=_prepare(coarse, shape, padded, Image.Resampling.LANCZOS),
            control_image=_prepare(depth, shape, padded, Image.Resampling.BILINEAR),
            mask_image=net_mask,
            ip_adapter_image=reference,
            height=padded[1],
            width=padded[0],
            num_inference_steps=steps,
            strength=strength,
            controlnet_conditioning_scale=artifact.control_scale,
            generator=torch.Generator(device="cpu").manual_seed(seed),
        ).images[0]
    if generated.size != padded:
        raise ValueError("SDXL returned unexpected spatial dimensions")
    resized = (
        generated.convert("RGB")
        .crop((0, 0, *shape))
        .resize(size, Image.Resampling.LANCZOS)
    )
    final = Image.composite(
        resized, original, Image.fromarray(np.rint(255 * alpha).astype("uint8"))
    )
    delta = np.abs(
        np.asarray(final, dtype=np.int16) - np.asarray(original, dtype=np.int16)
    )
    diff = int(delta[~allowed].max(initial=0))
    raster = json.loads((stage / "raster_metrics.json").read_text())
    with TemporaryDirectory(dir=stage) as scratch:
        tmp = Path(scratch)
        final.save(tmp / artifact.final_composite)
        mask.save(tmp / artifact.inpaint_mask)
        metrics = CompositeMetrics(
            latency_sec=raster["latency_sec"] + perf_counter() - start,
            seed=seed,
            denoise_strength=strength,
            unmasked_max_abs_diff=diff,
            visible_garment_px_ratio=float(visible.mean()),
            offload=offload,
        )
        (tmp / "metrics.json").write_text(metrics.model_dump_json(indent=2) + "\n")
        (tmp / "composite.json").write_text(artifact.model_dump_json(indent=2) + "\n")
        (stage / "composite.json").unlink(missing_ok=True)
        for name in (
            artifact.final_composite,
            artifact.inpaint_mask,
            "metrics.json",
            "composite.json",
        ):
            (tmp / name).replace(stage / name)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strength", type=float, default=0.35)
    parser.add_argument("--local-files-only", action="store_true")
    print(refine(**vars(parser.parse_args())).model_dump_json(indent=2))


if __name__ == "__main__":
    main()
