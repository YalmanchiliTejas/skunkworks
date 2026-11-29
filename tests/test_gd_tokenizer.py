"""The real-data test reads only downloaded GarmentCodeData records under scratch."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from vton3d.garment_diffusion.tokenizer import (
    detokenize_to_spec,
    sample_edge,
    tokenize_spec,
)


def analytic_panel():
    return {
        "vertices": [[0, 0], [6, 0], [6, 2], [0, 2]],
        "edges": [
            {"endpoints": [0, 1], "curvature": {"type": "circle", "params": [5, 1, 1]}},
            {
                "endpoints": [1, 2],
                "curvature": {"type": "quadratic", "params": [[0.3, 0.8]]},
            },
            {
                "endpoints": [2, 3],
                "curvature": {"type": "cubic", "params": [[0.1, -0.2], [0.9, 0.3]]},
            },
            {"endpoints": [3, 0]},
        ],
        "rotation": [11, 45, -20],
        "translation": [-3, 20, 80],
    }


def stitch_set(spec):
    return {
        (tuple(sorted((s["panel"], s["edge"]) for s in st[:2])), tuple(st[2:]))
        for st in spec["pattern"]["stitches"]
    }


def check_round_trip(source):
    encoded = tokenize_spec(source, 37, 39)
    restored = detokenize_to_spec(
        encoded["edge_tokens"],
        encoded["stitches"],
        encoded["panel_mask"],
        encoded["flips"],
        encoded["panel_names"],
    )
    panels = source["pattern"]["panels"]
    assert panels.keys() == restored["pattern"]["panels"].keys()
    units = source["properties"]["units_in_meter"]
    for name, panel in panels.items():
        dest = restored["pattern"]["panels"][name]
        assert len(panel["edges"]) == len(dest["edges"])
        original = (
            np.asarray(panel["vertices"])[[e["endpoints"][0] for e in panel["edges"]]]
            / units
        )
        error_m = np.linalg.norm(original - np.asarray(dest["vertices"]) / 100, axis=1)
        assert error_m.max() < 1e-3
        np.testing.assert_allclose(
            np.asarray(panel["translation"]) / units,
            np.asarray(dest["translation"]) / 100,
            atol=1e-6,
        )
        for a, b in zip(panel["edges"], dest["edges"], strict=True):
            if "curvature" not in a:
                assert "curvature" not in b
                continue
            curve = a["curvature"]
            assert curve["type"] == b["curvature"]["type"]
            params = np.array(curve["params"], dtype=float)
            if curve["type"] == "circle":
                params[0] *= 100 / units
            np.testing.assert_allclose(
                params, b["curvature"]["params"], rtol=1e-4, atol=1e-4
            )
        expected = Rotation.from_euler(
            "XYZ", panel["rotation"], degrees=True
        ).as_matrix()
        actual = Rotation.from_euler("XYZ", dest["rotation"], degrees=True).as_matrix()
        np.testing.assert_allclose(expected, actual, atol=1e-6)
    assert stitch_set(source) == stitch_set(restored)
    return encoded


def test_geometry_placement_and_gathered_seam():
    source = {
        "properties": {"units_in_meter": 1},
        "pattern": {
            "panels": {"p": analytic_panel()},
            "stitches": [
                [{"panel": "p", "edge": 0}, {"panel": "p", "edge": 3}, "right_wrong"]
            ],
        },
    }
    encoded = check_round_trip(source)
    # SVG large positive sweep passes below the chord for this radius.
    np.testing.assert_allclose(
        sample_edge(analytic_panel(), 0, 1, [0.0, 0.5, 1.0]),
        [[0, 0], [3, -9], [6, 0]],
        atol=1e-8,
    )
    mat = Rotation.from_euler("XYZ", [11, 45, -20], degrees=True).as_matrix()
    np.testing.assert_allclose(
        encoded["edge_tokens"][0, 0, 15:21], mat[:, :2].T.flatten(), atol=1e-6
    )
    assert not encoded["flips"][0, 3]
    predicted = detokenize_to_spec(
        encoded["edge_tokens"],
        encoded["stitches"].float(),
        encoded["panel_mask"],
        encoded["flips"],
    )
    assert predicted["pattern"]["stitches"] == []


def test_predicted_pairs_use_both_curve_lengths_and_mutual_neighbors():
    panel = analytic_panel()
    source = {"pattern": {"panels": {"left": panel, "right": panel}, "stitches": []}}
    encoded = tokenize_spec(source, 2, 4)
    prob = encoded["stitches"].float()
    # The highest score pairs incompatible curves. Two compatible candidates
    # share one edge; keep the stronger pair and use each edge at most once.
    for a, b, score in [(0, 7, 0.99), (0, 4, 0.95), (3, 7, 0.8), (1, 7, 0.7)]:
        prob[a, b] = prob[b, a] = score
    result = detokenize_to_spec(
        encoded["edge_tokens"],
        prob,
        encoded["panel_mask"],
        panel_names=encoded["panel_names"],
    )
    assert stitch_set(result) == {
        ((("left", 0), ("right", 0)), ()),
        ((("left", 3), ("right", 3)), ()),
    }


def test_per_panel_capacity_is_explicit():
    with pytest.raises(ValueError, match="4.*edges|edges.*4"):
        tokenize_spec(
            {"pattern": {"panels": {"p": analytic_panel()}, "stitches": []}}, 1, 3
        )


def _real_samples(raw):
    import pyarrow.parquet as pq

    for path in sorted(raw.glob("default_body/batch-*.parquet")):
        parquet = pq.ParquetFile(path)
        for rows in parquet.iter_batches(
            batch_size=16, columns=["kind", "data", "sha256"]
        ):
            kinds, blobs, hashes = rows.columns
            for k, v, digest in zip(kinds, blobs, hashes, strict=True):
                if k.as_py() == "specification":
                    data = v.as_py()
                    assert hashlib.sha256(data).hexdigest() == digest.as_py()
                    yield json.loads(data)


def test_real_garmentcodedata_collared_top_and_dress():
    scratch = os.environ.get("SCRATCH")
    assert scratch, (
        "Set SCRATCH and download the GarmentCodeData pilot before running this data test."
    )
    raw = Path(scratch) / "garment_diffusion" / "raw_parquet"
    covered = set()
    for spec in _real_samples(raw):
        names = " ".join(spec["pattern"]["panels"]).lower()
        has_bodice = any(word in names for word in ("bodice", "torso", "shirt"))
        has_lower = any(word in names for word in ("skirt", "godet", "gore", "dress"))
        if has_bodice and has_lower and "dress" not in covered:
            check_round_trip(spec)
            covered.add("dress")
        elif (
            has_bodice
            and not has_lower
            and "collar" in names
            and "collared top" not in covered
        ):
            check_round_trip(spec)
            covered.add("collared top")
        if len(covered) == 2:
            return
    pytest.fail(
        f"Expected real collared top and dress in {raw}, found {sorted(covered)}"
    )
