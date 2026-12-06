"""The real-data test reads only downloaded GarmentCodeData records under scratch."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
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
    assert_restored(source, restored)
    return encoded


def assert_restored(source, restored):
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
        ((("left", 0), ("right", 0)), ("right_wrong",)),
        ((("left", 3), ("right", 3)), ("right_wrong",)),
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


def test_real_round_trip_after_active_panel_shuffle():
    from vton3d.garment_diffusion.train import prepare_batch

    raw = Path(os.environ["SCRATCH"]) / "garment_diffusion" / "raw_parquet"
    # Verify both native orientation cases on a garment large enough to shuffle.
    source = next(
        spec
        for spec in _real_samples(raw)
        if len(spec["pattern"]["panels"]) >= 6
        and {len(s) for s in spec["pattern"]["stitches"]} == {2, 3}
    )
    encoded = tokenize_spec(source, 37, 39)
    tokens = encoded["edge_tokens"]
    seams = encoded["stitches"].triu(1).nonzero()
    row = {
        "edge_tokens": tokens,
        "stitch_pairs": seams,
        "stitch_flips": encoded["flips"][seams[:, 0], seams[:, 1]],
        "clip": torch.ones(2, 1, 1),
    }
    stats = {"mean": torch.zeros(tokens.size(-1)), "std": torch.ones(tokens.size(-1))}
    x, clip, truth, flips = prepare_batch(
        [row], stats, "cpu", "shuffle_active", torch.Generator().manual_seed(17)
    )
    m = len(encoded["panel_names"])
    assert torch.equal(x[0, :, :, -1].any(-1), torch.arange(tokens.size(0)) < m)
    assert not torch.equal(x[0, :m], tokens[:m]), (
        "The test must exercise a nonidentity permutation"
    )
    # Recover original identities independently by full, unchanged edge records. This
    # catches lost/duplicated panels or changed edge order before we compare the seams.
    matches = (x[0, :m, None] == tokens[None, :m]).flatten(2).all(-1)
    assert (matches.sum(1) == 1).all() and (matches.sum(0) == 1).all()
    names = [encoded["panel_names"][i] for i in matches.long().argmax(1).tolist()]
    decoded = detokenize_to_spec(
        x[0], truth[0], x[0, :, :, -1].any(-1), flips[0], names
    )
    assert torch.equal(clip[0], row["clip"])
    assert_restored(source, decoded)


@pytest.mark.parametrize("mode", ["spatial_sort", "shuffle_active"])
def test_panel_order_packs_holes_and_zeroes_inactive_edges(mode):
    from vton3d.garment_diffusion.train import prepare_batch

    tokens = torch.full((8, 4, 22), float("nan"))
    tokens[..., -1] = 0
    placements = {0: [1, 2, 5], 2: [0, 3, 0], 3: [-1, 2, 5], 5: [1, 2, 5], 7: [2, 2, 4]}
    for i, xyz in placements.items():
        # Deliberately leave edge zero inactive on one panel.
        edges = tokens[i, 1:3] if i == 7 else tokens[i, :2]
        edges[:] = i + 10
        edges[:, 12:15] = torch.tensor(xyz)
        edges[:, -1] = 1
    row = {
        "edge_tokens": tokens,
        "clip": torch.zeros(2, 1, 1),
        "stitch_pairs": torch.tensor([[0, 7 * 4 + 1], [2 * 4, 5 * 4 + 1]]),
        "stitch_flips": torch.tensor([True, False]),
    }
    # Nonidentity activity statistics should have no effect on the binary channel.
    stats = {"mean": torch.full((22,), 2.0), "std": torch.full((22,), 4.0)}
    x, _, truth, flips = prepare_batch(
        [row], stats, "cpu", mode, torch.Generator().manual_seed(73)
    )
    active = x[0, ..., -1].bool()
    assert torch.equal(active.any(-1), torch.arange(8) < len(placements))
    assert torch.equal(x[0, ..., -1], active.float())
    assert torch.isfinite(x).all() and not x[0, ~active].any()
    assert not torch.signbit(x[0, ~active]).any()
    # Recover panel identities from normalized feature 0 on an active edge.
    original = [
        int(x[0, p, active[p], 0][0] * 4 + 2 - 10) for p in range(len(placements))
    ]
    assert sorted(original) == sorted(placements)
    if mode == "spatial_sort":
        assert original == [2, 3, 0, 5, 7]  # Height, frontness, x; ties stable.
    for new, old in enumerate(original):
        assert torch.equal(active[new], tokens[old, :, -1].bool())
    assert truth.sum() == 4 and flips.sum() == 2
    for (a, b), flip in zip(
        row["stitch_pairs"].tolist(), row["stitch_flips"], strict=True
    ):
        i = 4 * original.index(a // 4) + a % 4
        j = 4 * original.index(b // 4) + b % 4
        assert truth[0, i, j] and truth[0, j, i]
        assert flips[0, i, j] == flips[0, j, i] == flip


def test_x0_clamp_preserves_rare_native_curve_flags():
    from vton3d.garment_diffusion.tokenizer import (
        denormalize_tokens,
        normalize_tokens,
        x0_norm_stats,
    )

    raw = torch.zeros(2, 22)
    raw[:, -1] = 1
    raw[1, [8, 10, 11]] = torch.tensor([3.0, 1.0, 1.0])
    shard_stats = {"mean": torch.full((22,), 0.01), "std": torch.full((22,), 0.02)}
    effective = x0_norm_stats(shard_stats)
    normalized = normalize_tokens(raw, effective)
    restored = denormalize_tokens(normalized.clamp(-6, 6), effective)
    torch.testing.assert_close(restored, raw)
    assert shard_stats["std"][10].item() == pytest.approx(0.02)


def test_real_collared_shirt_rescues_three_seams_and_preserves_open_boundaries():
    raw = Path(os.environ["SCRATCH"]) / "garment_diffusion" / "raw_parquet"
    source = next(
        spec
        for spec in _real_samples(raw)
        if len(spec["pattern"]["panels"]) == 12
        and set(spec["pattern"]["panels"])
        == {
            f"{side}_{part}"
            for side in ("left", "right")
            for part in (
                "ftorso",
                "btorso",
                "sleeve_f",
                "sleeve_b",
                "collar_front",
                "collar_back",
            )
        }
    )
    encoded = tokenize_spec(source, 12, 39)
    names = encoded["panel_names"]
    truth = encoded["stitches"]
    pairs = truth.triu(1).nonzero().tolist()
    # Three real center seams in range in the dataset's exploded rest pose.
    removed = [
        (i, j)
        for i, j in pairs
        if {names[i // 39], names[j // 39]}
        in [
            {"left_ftorso", "right_ftorso"},
            {"left_collar_back", "right_collar_back"},
            {"left_btorso", "right_btorso"},
        ]
    ]
    assert len(removed) == 3
    prob = truth.float()
    for i, j in removed:
        prob[i, j] = prob[j, i] = 0.04
    # Challenge the rescue with plausible weak scores on both cut hems and cuffs.
    open_edges = torch.where(
        (encoded["edge_tokens"][..., -1].flatten() > 0) & ~truth.any(1)
    )[0]
    prob[open_edges[:, None], open_edges] = 0.12
    diagnostics = {}
    result = detokenize_to_spec(
        encoded["edge_tokens"],
        prob,
        encoded["panel_mask"],
        panel_names=names,
        diagnostics=diagnostics,
    )

    def slot(endpoint):
        return names.index(endpoint["panel"]) * 39 + endpoint["edge"]

    sewn = {
        tuple(sorted((slot(a), slot(b)))) for a, b, *_ in result["pattern"]["stitches"]
    }
    assert set(removed) <= sewn
    assert diagnostics["rescued_stitches"] == 3
    assert diagnostics["pruned_stitches"] > 0
    assert not ({k for seam in sewn for k in seam} & set(open_edges.tolist()))
