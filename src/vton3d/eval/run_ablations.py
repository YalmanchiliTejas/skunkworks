"""Compare fabric priors, body builds, or MHR refinement on saved runs."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from vton3d.schemas import (
    DrapeMeasurement,
    MaterialComparison,
    PatternSpec,
    RawMetrics,
    ShapeMetrics,
    WarpMaterialParams,
)
from vton3d.stage1_body.artifacts import read_contract, read_obj

FABRICS = ("silk_chiffon", "denim_14oz")


def _font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def save_grid(path, title, rows, footer=""):
    """Use one image scale and preserve aspect ratio within every grid cell."""
    width, height = 480, 480
    header = 48
    label_height = 38
    columns = len(rows[0])
    grid = Image.new(
        "RGB",
        (
            columns * width,
            header + len(rows) * (height + label_height) + (36 if footer else 0),
        ),
        "white",
    )
    draw = ImageDraw.Draw(grid)
    draw.text((12, 10), title, fill="black", font=_font(22))
    for r, row in enumerate(rows):
        for c, (label, image_path) in enumerate(row):
            left = c * width
            top = header + r * (height + label_height)
            draw.text((left + 12, top + 6), label, fill="black", font=_font(17))
            with Image.open(image_path) as photo:
                tile = ImageOps.contain(
                    photo.convert("RGB"), (width, height), Image.Resampling.LANCZOS
                )
            grid.paste(
                tile,
                (
                    left + (width - tile.width) // 2,
                    top + label_height + (height - tile.height) // 2,
                ),
            )
    if footer:
        draw.text((12, grid.height - 30), footer, fill="black", font=_font(16))
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
    try:
        grid.save(name, format="PNG")
        name.replace(path)
    finally:
        name.unlink(missing_ok=True)


def _publish_copy(source, destination):
    from shutil import copyfile

    with NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
        name = Path(temp.name)
    try:
        copyfile(source, name)
        name.replace(destination)
    finally:
        name.unlink(missing_ok=True)


def _same_contract(first, second, filename, contract):
    a = read_contract(first / "stage2" / filename, contract)
    b = read_contract(second / "stage2" / filename, contract)
    if a != b:
        raise ValueError(f"Comparison requires the same {filename} in both runs")


def vertex_rms(a, b, faces_a, faces_b):
    if a.shape != b.shape or not np.array_equal(faces_a, faces_b):
        raise ValueError(
            "Paired displacement requires identical indexed garment topology"
        )
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


def material(args):
    from vton3d.stage4_composite.rasterize import load_scene

    from .report import write_report

    source = args.run_dir.resolve()
    if not (source / "stage1/refined/body_apose.obj").is_file():
        raise ValueError(f"Missing refined A-pose in {source}")
    dest = source / "eval"
    dest.mkdir(exist_ok=True)
    batch = Path(mkdtemp(prefix="material-", dir=dest))
    runs, curvature, garments = {}, {}, []
    env = {**os.environ, "PYTHONNOUSERSITE": "1"}
    root = Path(__file__).resolve().parents[3]
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(root / "src"), env.get("PYTHONPATH")))
    )
    for fabric in FABRICS:
        run = batch / fabric
        run.mkdir()
        (run / "stage1").symlink_to(source / "stage1", target_is_directory=True)
        cmd = [
            sys.executable,
            "-m",
            "vton3d.orchestrator",
            "--run-dir",
            str(run),
            "--stages",
            "stage2,stage3,stage4",
            "--seed",
            str(args.seed),
            "--garment",
            str(args.garment.resolve()),
            "--template",
            args.template,
            "--override-fabric",
            fabric,
            "--strength",
            str(args.strength),
            "--device",
            args.device,
        ]
        if args.garment_mask:
            cmd.extend(("--garment-mask", str(args.garment_mask.resolve())))
        if args.local_files_only:
            cmd.append("--local-files-only")
        subprocess.run(cmd, cwd=root, env=env, check=True)
        _, garment = load_scene(run)
        garments.append(garment)
        runs[fabric] = str(run.relative_to(source))
        metric = read_contract(run / "stage3/metrics.json", DrapeMeasurement)
        curvature[fabric] = metric.mean_dihedral_curvature

    silk, denim = garments
    first, second = [source / runs[f] for f in FABRICS]
    _same_contract(first, second, "pattern_spec.json", PatternSpec)
    rms = vertex_rms(silk.vertices, denim.vertices, silk.faces, denim.faces)
    delta = abs(curvature[FABRICS[0]] - curvature[FABRICS[1]])
    result = MaterialComparison(
        seed=args.seed,
        runs=runs,
        mean_dihedral_curvature=curvature,
        absolute_curvature_difference_rad=delta,
        vertex_rms_displacement_m=rms,
    )
    rows = [
        [
            (
                f"{fabric} | {label} | {curvature[fabric]:.5f} rad",
                source / runs[fabric] / "stage4" / filename,
            )
            for fabric in FABRICS
        ]
        for label, filename in (
            ("Coarse drape", "coarse_composite.png"),
            ("Final composite", "final_composite.png"),
        )
    ]
    save_grid(
        batch / "material.png",
        "Material physics comparison",
        rows,
        f"Mean angle difference {delta:.5f} rad   |   Paired vertex RMS {1000 * rms:.2f} mm",
    )
    (batch / "material_ablation.json").write_text(
        result.model_dump_json(indent=2) + "\n"
    )
    for name in ("material.png", "material_ablation.json"):
        _publish_copy(batch / name, dest / name)
    write_report(source)
    return dest / "material.png"


def body_shape(args):
    from vton3d.stage4_composite.rasterize import load_scene

    a, b = args.run_a.resolve(), args.run_b.resolve()
    _same_contract(a, b, "pattern_spec.json", PatternSpec)
    _same_contract(a, b, "fabric_physics.json", WarpMaterialParams)
    va, fa = read_obj(a / "stage1/refined/body_apose.obj")
    vb, fb = read_obj(b / "stage1/refined/body_apose.obj")
    if not np.array_equal(fa, fb) or va.shape != vb.shape:
        raise ValueError("Body comparison requires corresponding MHR A-pose topology")
    # Disregard arbitrary rigid placement of an otherwise identical A-pose.
    va = va.astype(float) - va.mean(axis=0, dtype=float)
    vb = vb.astype(float) - vb.mean(axis=0, dtype=float)
    u, _, vh = np.linalg.svd(va.T @ vb)
    u[:, -1] *= np.linalg.det(u @ vh)
    if vertex_rms(va @ (u @ vh), vb, fa, fb) < 1e-5:
        raise ValueError("Body-shape comparison needs distinct A-pose body builds")
    _, garment_a = load_scene(a)
    _, garment_b = load_scene(b)
    if garment_a.vertices.shape != garment_b.vertices.shape or not np.array_equal(
        garment_a.faces, garment_b.faces
    ):
        raise ValueError(
            "Body-shape comparison requires corresponding garment topology"
        )
    rows = [
        [
            (f"{index} {run.name} | {label}", run / "stage4" / filename)
            for index, run in (("A", a), ("B", b))
        ]
        for label, filename in (
            ("Coarse drape", "coarse_composite.png"),
            ("Final composite", "final_composite.png"),
        )
    ]
    output = a / "eval/body_shape.png"
    save_grid(output, "Body build comparison", rows)
    return output


def mhr(args):
    stage = args.run_dir / "stage1"
    raw = read_contract(stage / "raw/metrics.json", RawMetrics)
    refined = read_contract(stage / "refined/metrics.json", ShapeMetrics)
    rows = [
        [
            (
                f"Raw | IoU {raw.silhouette_iou_raw:.4f} | {raw.latency_sec:.2f} s",
                stage / "raw/debug_overlay.png",
            ),
            (
                f"Refined | IoU {refined.silhouette_iou_refined:.4f} | {refined.latency_sec:.2f} s",
                stage / "refined/debug_overlay.png",
            ),
        ]
    ]
    output = args.run_dir / "eval/mhr.png"
    save_grid(
        output,
        "MHR shape refinement",
        rows,
        f"IoU change {refined.silhouette_iou_refined - raw.silhouette_iou_raw:+.4f}",
    )
    return output


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="comparison", required=True)
    fabric = sub.add_parser("material")
    fabric.add_argument("--run-dir", type=Path, required=True)
    fabric.add_argument("--garment", type=Path, required=True)
    fabric.add_argument("--garment-mask", type=Path)
    fabric.add_argument("--template", required=True)
    fabric.add_argument("--seed", type=int, default=42)
    fabric.add_argument("--device", default="cuda")
    fabric.add_argument("--strength", type=float, default=0.35)
    fabric.add_argument("--local-files-only", action="store_true")
    body = sub.add_parser("body-shape")
    body.add_argument("--run-a", type=Path, required=True)
    body.add_argument("--run-b", type=Path, required=True)
    overlay = sub.add_parser("mhr")
    overlay.add_argument("--run-dir", type=Path, required=True)
    args = cli.parse_args()
    print(
        {"material": material, "body-shape": body_shape, "mhr": mhr}[args.comparison](
            args
        )
    )


if __name__ == "__main__":
    main()
