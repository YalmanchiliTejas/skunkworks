"""Run the body stages in the configured Stage 1 Python environment."""

import argparse
import os
import subprocess
from pathlib import Path

import yaml
from PIL import Image, ImageOps

from .schemas import BodyInput, Environments, PipelineConfig


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", required=True, type=Path)
    cli.add_argument("--image", required=True, type=Path)
    cli.add_argument(
        "--mask", type=Path, help="Binary mask in displayed image coordinates"
    )
    cli.add_argument("--seed", default=42, type=int)
    cli.add_argument(
        "--config", type=Path, default=Path("configs/pipeline_default.yaml")
    )
    cli.add_argument("--envs", type=Path, default=Path("configs/envs.yaml"))
    args = cli.parse_args()
    root = Path.cwd()
    config = PipelineConfig.model_validate(yaml.safe_load(args.config.read_text()))
    envs = Environments.model_validate(yaml.safe_load(args.envs.read_text()))
    python = root / os.environ.get("VTON_STAGE1_PYTHON", envs.stage1)
    if not python.is_file() or not os.access(python, os.X_OK):
        cli.error(
            f"Missing executable {python}. Set VTON_STAGE1_PYTHON to the SAM 3D Body environment's Python."
        )
    run_dir = args.run_dir.resolve()
    stage = run_dir / "stage1"
    with Image.open(args.image) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    mask = None
    if args.mask:
        with Image.open(args.mask) as source:
            mask = ImageOps.exif_transpose(source).convert("L")
        if mask.size != image.size:
            cli.error("Person mask dimensions differ from displayed image dimensions")
    stage.mkdir(parents=True, exist_ok=False)
    inputs = BodyInput(mask="input_mask.png" if mask is not None else None)
    image.save(stage / inputs.image)
    if mask is not None:
        mask.save(stage / inputs.mask)
    (stage / "input.json").write_text(inputs.model_dump_json(indent=2) + "\n")
    (stage / "pipeline.json").write_text(config.model_dump_json(indent=2) + "\n")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(root / "src"), env.get("PYTHONPATH")))
    )
    for step in ("run_sam3d", "refine_shape"):
        subprocess.run(
            [
                str(python),
                "-m",
                f"vton3d.stage1_body.{step}",
                "--run-dir",
                str(run_dir),
                "--seed",
                str(args.seed),
            ],
            check=True,
            cwd=root,
            env=env,
        )


if __name__ == "__main__":
    main()
