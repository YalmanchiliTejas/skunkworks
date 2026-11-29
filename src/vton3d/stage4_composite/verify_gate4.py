"""Recompute the geometric edit region and verify exact preservation of protected pixels."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from vton3d.schemas import CompositeArtifact, CompositeMetrics

from .diffuse_refine import geometry_masks


def verify(run_dir):
    run_dir = Path(run_dir)
    stage = run_dir / "stage4"
    artifact = CompositeArtifact.model_validate_json(
        (stage / "composite.json").read_text()
    )
    metrics = CompositeMetrics.model_validate_json((stage / "metrics.json").read_text())
    visible, allowed, _ = geometry_masks(stage)
    with Image.open(stage / artifact.inpaint_mask) as mask:
        if mask.mode != "L" or not np.array_equal(
            np.asarray(mask), allowed.astype(np.uint8) * 255
        ):
            raise ValueError(
                "Saved inpaint mask disagrees with depth-constrained dilation"
            )
    with Image.open(run_dir / "stage1/person.png") as image:
        original = np.array(image.convert("RGB"), dtype=np.int16)
    with Image.open(stage / artifact.final_composite) as image:
        if (
            image.mode != "RGB"
            or image.size != original.shape[:2][::-1]
            or allowed.shape != original.shape[:2]
        ):
            raise ValueError("Final RGB dimensions must match the person photo")
        final = np.asarray(image, dtype=np.int16)
    measured = int(np.abs(final[~allowed] - original[~allowed]).max(initial=0))
    if measured != 0 or metrics.unmasked_max_abs_diff != measured:
        raise ValueError(
            f"Unmasked pixel difference {measured}, reported {metrics.unmasked_max_abs_diff}"
        )
    if not np.isclose(
        metrics.visible_garment_px_ratio, visible.mean(), atol=1e-12, rtol=0
    ):
        raise ValueError("Visible garment pixel ratio disagrees with raster buffers")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    print(verify(parser.parse_args().run_dir).model_dump_json(indent=2))


if __name__ == "__main__":
    main()
