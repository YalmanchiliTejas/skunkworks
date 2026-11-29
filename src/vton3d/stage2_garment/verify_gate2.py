"""Verify serialized pattern, appearance and material against the actual triangulator."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from vton3d.schemas import (
    ExtractionMetrics,
    GarmentMetrics,
    GarmentPatternArtifact,
    PatternSpec,
    TextilePrior,
    WarpMaterialParams,
)
from vton3d.stage3_drape.build_panels import triangulate_panels

from .material_library import prior_to_warp_params


def verify(run_dir):
    stage = Path(run_dir) / "stage2"

    def read(name, contract):
        return contract.model_validate_json((stage / name).read_text())

    artifact = read("garment.json", GarmentPatternArtifact)
    spec = read(artifact.pattern_spec, PatternSpec)
    prior = read(artifact.textile_prior, TextilePrior)
    physics = read(artifact.fabric_physics, WarpMaterialParams)
    metrics = read("metrics.json", GarmentMetrics)
    extraction = read("extraction.json", ExtractionMetrics)
    if metrics.extraction != extraction or metrics.fabric_family != prior.fabric_family:
        raise ValueError("Stage 2 metrics disagree with the selected pattern/material")
    # Older exports predate display parameters; validate every serialized value.
    pbr_keys = {"bump_strength", "weave_scale", "roughness", "metallic"}
    supplied = pbr_keys.intersection(physics.model_fields_set)
    if supplied and supplied != pbr_keys:
        raise ValueError("Fabric display parameters are incomplete")
    expected = prior_to_warp_params(prior)
    if physics.model_dump(include=physics.model_fields_set) != expected.model_dump(
        include=physics.model_fields_set
    ):
        raise ValueError("Material parameters disagree with the saved textile prior")
    with (
        Image.open(stage / artifact.garment_rgba) as appearance,
        Image.open(stage / artifact.garment_mask) as mask,
    ):
        if (
            appearance.mode != "RGBA"
            or mask.mode != "L"
            or mask.size != appearance.size
        ):
            raise ValueError("Expected same-size RGBA garment and grayscale mask")
        alpha = np.asarray(appearance.getchannel("A"))
        pixels = np.asarray(mask)
        if (
            not np.isin(pixels, [0, 255]).all()
            or not np.array_equal(pixels > 0, alpha > 0)
            or np.count_nonzero(pixels) != metrics.extraction.foreground_pixels
        ):
            raise ValueError(
                "Garment alpha, binary mask and recorded foreground size disagree"
            )
    if artifact.garment_back_rgba:
        with Image.open(stage / artifact.garment_back_rgba) as back:
            if back.mode != "RGBA" or back.getchannel("A").getbbox() is None:
                raise ValueError("Expected nonempty RGBA back-of-garment texture")
    mesh = triangulate_panels(spec)
    xy = mesh.rest_xy
    if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not np.isfinite(xy).all():
        raise ValueError("Expected nonempty finite planar geometry")
    if (
        mesh.uv.shape != xy.shape
        or not np.isfinite(mesh.uv).all()
        or np.any((mesh.uv < 0) | (mesh.uv > 1))
    ):
        raise ValueError("Expected one valid UV coordinate pair per vertex")
    for indices, width in [(mesh.faces, 3), (mesh.stitches, 2)]:
        if (
            indices.ndim != 2
            or indices.shape[1] != width
            or not len(indices)
            or indices.min() < 0
            or indices.max() >= len(xy)
            or np.any(np.diff(np.sort(indices, axis=1), axis=1) == 0)
        ):
            raise ValueError("Invalid triangle or stitch indices")
    for coords in [xy, mesh.uv]:
        edges = coords[mesh.faces[:, 1:]] - coords[mesh.faces[:, :1]]
        area2 = edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 1, 0] * edges[:, 0, 1]
        if np.any(np.abs(area2) < 1e-12):
            raise ValueError("Degenerate triangulated panel or UV triangle")
    return {
        "panel_count": len(spec.pattern.panels),
        "vertex_count": len(xy),
        "triangle_count": len(mesh.faces),
        "stitch_vertex_pairs": len(mesh.stitches),
        "template": extraction.choice.template if extraction.choice else None,
        "fabric_family": prior.fabric_family,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    print(json.dumps(verify(parser.parse_args().run_dir), indent=2))


if __name__ == "__main__":
    main()
