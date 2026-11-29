"""Apple Depth Pro 2 metric optical-axis depth, one independent photograph at a time."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image


def model_for_memory(total_bytes):
    return "apple/DepthPro2-B" if total_bytes < 10 * 2**30 else "apple/DepthPro2-L"


def millimeters(depth):
    """16-bit camera Z in mm. Zero represents invalid/out-of-range depth."""
    out = np.zeros(depth.shape, np.uint16)
    valid = np.isfinite(depth) & (depth >= 0.0005) & (depth < 65.5355)
    out[valid] = np.rint(depth[valid] * 1000).astype(np.uint16)
    return out


def predict_views(image_paths, device, repo_id=None, offline=False):
    import torch
    from depth_pro_2 import DepthPro2, load_rgb
    from depth_pro_2.model import to_normalized_tensor
    from depth_pro_2.network.fov import FOVEstimator
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    device = torch.device(device)
    total = (
        torch.cuda.get_device_properties(device).total_memory
        if device.type == "cuda"
        else 0
    )
    repo_id = repo_id or model_for_memory(total)
    local = offline or os.environ.get("HF_HUB_OFFLINE", "").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    precision = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = DepthPro2.from_pretrained(
        repo_id, precision=precision, local_files_only=local
    )
    weights = hf_hub_download(
        "apple/DepthPro2-focal", "model.safetensors", local_files_only=local
    )
    model.fov = FOVEstimator(precision)
    model.fov.load_state_dict(load_file(weights))
    model = model.to(device).eval()
    # Reserve memory for PyTorch attention workspaces on a 6 GiB MIG slice.
    # Intrinsics scale with the input; metric optical-axis Z does not.
    longest_side = 640 if total < 10 * 2**30 else 1280
    predictions = {}
    with torch.inference_mode():
        for name, path in image_paths.items():
            image, exif_focal = load_rgb(path)
            h, w = image.shape[:2]
            scale = min(1.0, longest_side / max(h, w))
            if scale < 1:
                image = np.array(
                    Image.fromarray(image).resize(
                        (max(1, round(w * scale)), max(1, round(h * scale))),
                        Image.Resampling.BOX,
                    )
                )
            width_ratio = image.shape[1] / w
            focal = None if exif_focal is None else exif_focal * width_ratio
            pred = model.infer(to_normalized_tensor(image, device=device), f_px=focal)
            # The official single-image API exposes depth and focallength_px (scalar).
            if pred.get("depth") is None or pred.get("focallength_px") is None:
                raise ValueError(
                    f"Depth Pro 2 returned no metric depth/focal length for {name}"
                )
            depth = pred["depth"].float().cpu().numpy()
            if depth.shape != image.shape[:2]:
                raise ValueError(f"Depth Pro 2 output shape differs from {name} image")
            focal_px = float(pred["focallength_px"]) / width_ratio
            if not np.isfinite(focal_px) or focal_px <= 0:
                raise ValueError(f"Invalid optical focal length for {name}")
            mm = millimeters(depth)
            # Nearest resampling keeps invalid/sky pixels from bleeding into the subject.
            mm = np.array(Image.fromarray(mm).resize((w, h), Image.Resampling.NEAREST))
            predictions[name] = (mm, focal_px)
    return repo_id, predictions


def predict_for_refinement(stage, view_names, device, repo_id, offline, seed):
    """Run depth before loading the MHR rig; its CUDA context exits with the child."""
    executable = os.environ.get("VTON_DEPTH_PYTHON") or sys.executable
    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    if offline:
        env["HF_HUB_OFFLINE"] = "1"
    with TemporaryDirectory(dir=stage) as tmp:
        result_path = Path(tmp) / "depth.npz"
        cmd = [
            str(executable),
            "-m",
            "vton3d.stage1_body.depth_pro2",
            "--run-dir",
            str(stage.parent),
            "--output",
            str(result_path),
            "--device",
            device,
            "--seed",
            str(seed),
        ]
        if repo_id:
            cmd.extend(["--depth-model", repo_id])
        if offline:
            cmd.append("--offline")
        subprocess.run(cmd, check=True, env=env)
        with np.load(result_path, allow_pickle=False) as result:
            predictions = {
                name: (result[name], float(result[name + "_focal_px"]))
                for name in view_names
            }
            return str(result["model"].item()), predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--depth-model")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    stage = args.run_dir / "stage1"
    # The parent validated these Stage 1 inputs before dispatch. Keep the
    # separate Apple environment independent of the SAM/Pydantic stack.
    manifest = json.loads((stage / "input.json").read_text())
    paths = {"front": stage / manifest["image"]}
    if manifest.get("profile"):
        paths["profile"] = stage / manifest["profile"]
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    import torch

    torch.manual_seed(args.seed)
    model, predictions = predict_views(
        paths, args.device, args.depth_model, args.offline
    )
    payload = {"model": model}
    for name, (mm, focal) in predictions.items():
        payload[name] = mm
        payload[name + "_focal_px"] = focal
    np.savez(args.output, **payload)


if __name__ == "__main__":
    main()
