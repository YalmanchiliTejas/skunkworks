"""Dispatch selected VTON stages in their configured interpreter environments."""

import argparse
import os
import subprocess
from pathlib import Path

import yaml
from PIL import Image, ImageOps

from .schemas import BodyInput, Environments, PipelineConfig


def prepare_body(args, cli, stage):
    config = PipelineConfig.model_validate(yaml.safe_load(args.config.read_text()))
    inputs = BodyInput(
        mask="input_mask.png" if args.mask else None,
        profile="person_profile.png" if args.person_profile else None,
        profile_mask="input_profile_mask.png" if args.profile_mask else None,
    )
    images = {}
    for photo, mask, dest, mask_dest in (
        (args.person, args.mask, inputs.image, inputs.mask),
        (args.person_profile, args.profile_mask, inputs.profile, inputs.profile_mask),
    ):
        if not photo:
            continue
        with Image.open(photo) as source:
            corrected = ImageOps.exif_transpose(source)
            images[dest] = corrected.convert("RGB")
            # Preserve photographic focal metadata after orientation normalization.
            images[dest].info["exif"] = corrected.getexif().tobytes()
        if mask:
            with Image.open(mask) as source:
                images[mask_dest] = ImageOps.exif_transpose(source).convert("L")
            if images[mask_dest].size != images[dest].size:
                cli.error(f"Mask dimensions differ from the displayed photo: {photo}")
    stage.mkdir(parents=True, exist_ok=False)
    for name, image in images.items():
        metadata = {"exif": image.info["exif"]} if image.mode == "RGB" else {}
        image.save(stage / name, **metadata)
    (stage / "input.json").write_text(inputs.model_dump_json(indent=2) + "\n")
    (stage / "pipeline.json").write_text(config.model_dump_json(indent=2) + "\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", required=True, type=Path)
    cli.add_argument(
        "--stages",
        default="stage1",
        help="Comma-separated pipeline stages in execution order",
    )
    cli.add_argument("--person", "--image", dest="person", type=Path)
    cli.add_argument("--person-profile", type=Path)
    cli.add_argument("--profile-mask", type=Path)
    cli.add_argument("--depth-model")
    cli.add_argument("--no-depth-pro2", action="store_true")
    cli.add_argument(
        "--mask", type=Path, help="Binary person mask in displayed image coordinates"
    )
    cli.add_argument("--seed", default=42, type=int)
    cli.add_argument(
        "--config", type=Path, default=Path("configs/pipeline_default.yaml")
    )
    cli.add_argument("--envs", type=Path, default=Path("configs/envs.yaml"))
    cli.add_argument("--garment", type=Path)
    cli.add_argument("--garment-mask", type=Path)
    cli.add_argument("--garment-back", type=Path)
    cli.add_argument("--size", choices=("XS", "S", "M", "L", "XL"), default="M")
    cli.add_argument("--weave-normal-map", action="store_true")
    cli.add_argument(
        "--backend",
        choices=("chatgarment", "vlm_garmentcode_fallback", "garment_diffusion"),
        default="vlm_garmentcode_fallback",
    )
    cli.add_argument("--gd-checkpoint", type=Path)
    cli.add_argument("--template")
    cli.add_argument("--override-fabric")
    cli.add_argument("--device", default="cuda", help="Warp device for Stage 3")
    cli.add_argument(
        "--offline",
        "--local-files-only",
        dest="offline",
        action="store_true",
        default=os.environ.get("HF_HUB_OFFLINE", "").lower()
        in {"1", "true", "on", "yes"},
    )
    args = cli.parse_args()
    stages = [name.strip() for name in args.stages.split(",")]
    order = ("stage1", "stage2", "stage3", "stage4")
    if stages != [name for name in order if name in stages]:
        cli.error(
            "--stages must list valid stages in pipeline order without duplicates"
        )
    if "stage1" in stages and args.person is None:
        cli.error("--person (or --image) is required when executing stage1")

    if args.profile_mask and not args.person_profile:
        cli.error("--profile-mask requires --person-profile")

    root = Path.cwd()
    run_dir = args.run_dir.resolve()
    if args.backend == "garment_diffusion":
        from .garment_diffusion.storage import scratch_path

        run_dir = scratch_path(run_dir)
        args.offline = True
    envs = Environments.model_validate(yaml.safe_load(args.envs.read_text()))
    executables = {}
    for stage in stages:
        runtime = "stage3" if stage == "stage4" else stage
        key = f"VTON_{runtime.upper()}_PYTHON"
        configured = getattr(envs, runtime)
        interpreter = os.environ.get(key, configured)
        if stage == "stage2" and args.backend == "garment_diffusion":
            interpreter = os.environ.get("GD_PYTHON", interpreter)
        executable = root / interpreter
        if not executable.is_file() or not os.access(executable, os.X_OK):
            cli.error(
                f"Missing executable {executable}. Set {key} to the stage interpreter."
            )
        executables[stage] = str(executable)

    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    if args.offline:
        env["HF_HUB_OFFLINE"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(root / "src"), env.get("PYTHONPATH")))
    )

    def invoke(stage, module, *options):
        subprocess.run(
            [
                executables[stage],
                "-m",
                f"vton3d.{module}",
                "--run-dir",
                str(run_dir),
                "--seed",
                str(args.seed),
                *options,
            ],
            env=env,
            cwd=root,
            check=True,
        )

    if "stage1" in stages:
        prepare_body(args, cli, run_dir / "stage1")
        invoke("stage1", "stage1_body.run_sam3d")
        depth = ["--depth-model", args.depth_model] if args.depth_model else []
        if args.no_depth_pro2:
            depth.append("--no-depth-pro2")
        if args.offline:
            depth.append("--offline")
        invoke("stage1", "stage1_body.refine_shape", *depth)
    if "stage2" in stages:
        flags = ["--backend", args.backend]
        for name in (
            "garment",
            "garment_mask",
            "garment_back",
            "template",
            "size",
            "gd_checkpoint",
        ):
            if value := getattr(args, name):
                flags.extend(["--" + name.replace("_", "-"), str(value)])
        invoke("stage2", "stage2_garment.extract_pattern", *flags)
        material = (
            ["--override-fabric", args.override_fabric] if args.override_fabric else []
        )
        invoke("stage2", "stage2_garment.infer_material", *material)
        invoke("stage2", "stage2_garment.verify_gate2")
    if "stage3" in stages:
        invoke("stage3", "stage3_drape.warp_sim", "--device", args.device)
        invoke("stage3", "stage3_drape.verify_gate3", "--device", args.device)

    if "stage4" in stages:
        from .eval.report import write_report

        weave = ["--weave-normal-map"] if args.weave_normal_map else []
        invoke("stage4", "stage4_export.export_assets", *weave)
        invoke("stage4", "stage4_export.verify_gate4")
        write_report(run_dir)


if __name__ == "__main__":
    main()
