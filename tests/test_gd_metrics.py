"""Spatial panel correspondence and early rejection of invalid generated geometry."""

import numpy as np
import pytest
import torch

from vton3d.garment_diffusion.metrics import match_panels, stitch_hits
from vton3d.garment_diffusion.stage2_adapter import to_stage3_spec


def test_world_centroid_assignment_preserves_sparse_edge_and_panel_slots():
    # Same translation and local contour, opposite Y rotations put these two
    # off-origin panels on opposite sides of the body.
    target = torch.zeros(4, 6, 22)
    for slot, sign in ((0, 1), (3, -1)):
        block = target[slot]
        for edge, xy in zip((0, 2, 5), ((0.2, 0), (0.3, 0), (0.2, 0.1))):
            block[edge, :2] = torch.tensor(xy)
            block[edge, 15:21] = torch.tensor([sign, 0, 0, 0, 1, 0])
            block[edge, -1] = 1
    prediction = target[[1, 3, 0, 2]][:, [1, 0, 2, 3, 5, 4]]
    panel_ok, edge_ok, distances, mapping = match_panels(target, prediction)
    assert panel_ok and edge_ok
    np.testing.assert_allclose(distances, 0)
    assert (
        stitch_hits(
            [(1 * 6 + 1, 2 * 6 + 4), (1 * 6 + 2, 2 * 6 + 2)], {(5, 3 * 6)}, mapping
        )
        == 1
    )


def test_oversized_late_panel_is_rejected_before_any_curve_evaluation():
    invalid_curve = {"curvature": {"type": "unsupported"}, "endpoints": [0, 1]}
    panel = {"vertices": [[0, 0], [10, 0], [5, 10]], "edges": [invalid_curve]}
    large = dict(panel, vertices=[[0, 0], [251, 0], [5, 10]])
    spec = {
        "properties": {"units_in_meter": 100},
        "pattern": {"panels": {"ok": panel, "large": large}, "stitches": []},
    }
    with pytest.raises(ValueError, match="2.5 m"):
        to_stage3_spec(spec)


def test_failed_decodes_contribute_false_negatives_and_zero_count_accuracy():
    from vton3d.garment_diffusion.metrics import _Scores
    from vton3d.garment_diffusion.tokenizer import tokenize_spec

    vertices = [[0, 0], [12, 0], [0, 10]]
    panel = {
        "vertices": vertices,
        "edges": [{"endpoints": [i, (i + 1) % 3]} for i in range(3)],
        "rotation": [0, 0, 0],
        "translation": [0, 100, 0],
    }
    pair = [{"panel": "left", "edge": 0}, {"panel": "right", "edge": 0}]
    spec = {
        "pattern": {
            "panels": {"left": panel, "right": dict(panel, translation=[30, 100, 0])},
            "stitches": [pair],
        }
    }
    data = tokenize_spec(spec, 2, 3)
    row = {
        "id": "paired-triangles",
        "edge_tokens": data["edge_tokens"],
        "stitch_pairs": torch.tensor([[0, 3]]),
    }
    scores = _Scores()
    scores.add(row, (data["edge_tokens"], data["stitches"], data["flips"]))
    scores.add(
        row, (torch.zeros_like(data["edge_tokens"]), data["stitches"], data["flips"])
    )
    result = scores.metrics()
    assert result["stitch_f1"] == pytest.approx(2 / 3)
    assert result["panel_count_acc"] == result["edge_count_acc"] == 0.5
    assert result["vertex_l2_cm"] == pytest.approx(0, abs=1e-5)
    assert result["vertex_pairs_evaluated"] == 6


def _crossing_prediction(straight=False):
    from vton3d.garment_diffusion.tokenizer import tokenize_spec

    vertices = [[0, 0], [12, 0], [12, 10], [0, 10]]
    edges = [{"endpoints": [i, (i + 1) % 4]} for i in range(4)]
    if straight:
        vertices[1], vertices[2] = vertices[2], vertices[1]
    else:
        edges[0]["curvature"] = {"type": "cubic", "params": [[1 / 3, 2], [2 / 3, 2]]}
        edges[1]["curvature"] = {"type": "quadratic", "params": [[0.5, -0.07]]}
        edges[3]["curvature"] = {"type": "quadratic", "params": [[0.5, -0.07]]}
    panel = {
        "vertices": vertices,
        "edges": edges,
        "rotation": [4, 5, 6],
        "translation": [3, 14, 55],
    }
    source = {
        "pattern": {
            "panels": {"p": panel},
            "stitches": [
                [{"panel": "p", "edge": 1}, {"panel": "p", "edge": 3}, "right_wrong"]
            ],
        }
    }
    data = tokenize_spec(source, 1, 4)
    row = {
        "id": "crossing",
        "edge_tokens": data["edge_tokens"],
        "stitch_pairs": torch.tensor([[1, 3]]),
    }
    return row, (data["edge_tokens"], data["stitches"].float(), data["flips"].float())


def test_predicted_crossing_damps_only_implicated_bezier_and_preserves_annotations():
    from vton3d.garment_diffusion.diffusion import decode_prediction
    from vton3d.garment_diffusion.stage2_adapter import validate_topology
    from vton3d.garment_diffusion.tokenizer import detokenize_to_spec

    _, prediction = _crossing_prediction()
    raw = decode_prediction(*prediction, repair_crossings=False)
    with pytest.raises(ValueError, match="intersecting boundary segments"):
        validate_topology(raw)
    repaired = decode_prediction(*prediction)
    p, q = [spec["pattern"]["panels"]["panel_0"] for spec in (raw, repaired)]
    assert raw["pattern"]["stitches"] == repaired["pattern"]["stitches"]
    assert p["edges"][1:] == q["edges"][1:]
    assert p["vertices"] == q["vertices"] and p["rotation"] == q["rotation"]
    assert p["translation"] == q["translation"]
    before = np.asarray(p["edges"][0]["curvature"]["params"])
    after = np.asarray(q["edges"][0]["curvature"]["params"])
    assert np.all((after[:, 1] > 0) & (after[:, 1] < before[:, 1]))
    validate_topology(repaired)
    tokens, stitches, flips = prediction
    gt = detokenize_to_spec(tokens, stitches.bool(), torch.tensor([True]), flips.bool())
    # Boolean labels preserve the source annotation. Neural edges use geometric
    # endpoint order, which is opposite on these two sides of the rectangle.
    a, b, flag = gt["pattern"]["stitches"][0]
    assert flag == "right_wrong"
    assert raw["pattern"]["stitches"] == [[a, b]]
    assert gt["pattern"]["panels"] == raw["pattern"]["panels"]


def test_straight_bowtie_is_irreparable_and_scores_stay_separate(monkeypatch):
    from vton3d.garment_diffusion import stage2_adapter
    from vton3d.garment_diffusion.diffusion import decode_prediction
    from vton3d.garment_diffusion.metrics import _Scores

    triangulations = []
    build = stage2_adapter.triangulate_panels

    def counted_build(spec):
        mesh = build(spec)
        triangulations.append(len(mesh.faces))
        return mesh

    monkeypatch.setattr(stage2_adapter, "triangulate_panels", counted_build)
    row, prediction = _crossing_prediction()
    scores = _Scores()
    scores.add(row, prediction, check_topology=True)
    row, straight = _crossing_prediction(straight=True)
    with pytest.raises(ValueError, match="intersecting boundary segments"):
        decode_prediction(*straight)
    scores.add(row, straight, check_topology=True)
    # Include a raw-valid garment in both denominators.
    clean = prediction[0].clone()
    clean[0, 0, 8] = 0
    scores.add(row, (clean, *prediction[1:]), check_topology=True)
    result = scores.metrics()
    assert result["warp_topology_valid_rate"] == pytest.approx(1 / 3)
    assert result["repaired_valid_rate"] == pytest.approx(2 / 3)
    assert len(triangulations) == 2  # One successful mesh build per usable garment.


def test_repair_refuses_to_shorten_a_sewn_curve_below_length_ratio():
    from vton3d.garment_diffusion.diffusion import decode_prediction
    from vton3d.garment_diffusion.tokenizer import native_edge_length

    _, (tokens, _, flips) = _crossing_prediction()
    raw = decode_prediction(
        tokens, torch.zeros_like(flips), flips, repair_crossings=False
    )
    panel = raw["pattern"]["panels"]["panel_0"]
    seam_length = native_edge_length(panel, 0, 100)
    # A second flat panel has a matching long edge. Straightening the first
    # curve would make this seam too short for the existing matching policy.
    q = tokens.clone()
    xy = torch.tensor([[0, 0], [seam_length, 0], [seam_length, 0.1], [0, 0.1]])
    q[0, :, :2] = xy
    q[0, :, 2:4] = torch.roll(xy, -1, dims=0) - xy
    q[0, :, 8] = 0
    prob = torch.zeros(8, 8)
    prob[0, 4] = prob[4, 0] = 1
    predicted = (torch.cat([tokens, q]), prob, torch.ones_like(prob))
    assert (
        len(
            decode_prediction(*predicted, repair_crossings=False)["pattern"]["stitches"]
        )
        == 1
    )
    with pytest.raises(ValueError, match="seam length ratio"):
        decode_prediction(*predicted)
