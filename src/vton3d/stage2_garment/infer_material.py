"""Estimate a textile prior or select a reproducible material override."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from PIL import Image

from vton3d.schemas import ExtractionMetrics, GarmentMetrics, TextilePrior

from .material_library import PRIORS, prior_to_warp_params
from .vlm import image_contract, offline_enabled


def infer(run_dir, *, seed=42, override_fabric=None, offline=False):
    start = perf_counter()
    stage = Path(run_dir) / "stage2"
    extraction = ExtractionMetrics.model_validate_json(
        (stage / "extraction.json").read_text()
    )
    if override_fabric is not None:
        prior = PRIORS[override_fabric]
        source = "override"
    elif offline or offline_enabled():
        prior = PRIORS["cotton_jersey"]
        source = "offline_assumed_cotton_jersey"
    else:
        with Image.open(stage / "garment.png") as image:
            prior, source = image_contract(
                image,
                "Estimate the most similar fabric family from the allowed families, "
                "probable fiber composition and weave or knit, areal density in grams per "
                "square meter, and fit intent from the garment image. These are uncertain "
                "visual estimates.",
                TextilePrior,
                seed,
            )
    physics = prior_to_warp_params(prior)
    with TemporaryDirectory(dir=stage) as scratch:
        output = Path(scratch)
        (output / "textile_prior.json").write_text(
            prior.model_dump_json(indent=2) + "\n"
        )
        (output / "fabric_physics.json").write_text(
            physics.model_dump_json(indent=2) + "\n"
        )
        elapsed = perf_counter() - start
        metrics = GarmentMetrics(
            seed=seed,
            latency_sec=extraction.latency_sec + elapsed,
            extraction=extraction,
            material_latency_sec=elapsed,
            material_source=source,
            fabric_family=prior.fabric_family,
        )
        (output / "metrics.json").write_text(metrics.model_dump_json(indent=2) + "\n")
        (stage / "metrics.json").unlink(missing_ok=True)
        for name in ("textile_prior.json", "fabric_physics.json", "metrics.json"):
            (output / name).replace(stage / name)
    return physics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use the cotton jersey assumption unless a fabric is specified",
    )
    parser.add_argument("--override-fabric", choices=sorted(PRIORS))
    infer(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
