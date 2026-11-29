import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from vton3d.garment_diffusion.stage2_adapter import (
    build_placed_panels,
    to_stage3_spec,
    validate_topology,
)
from vton3d.stage3_drape.build_panels import triangulate_panels


@pytest.mark.parametrize("same_direction", [True, False])
def test_curve_and_seam_order_reach_stage3(same_direction):
    panel = {
        "vertices": [[0, 0], [12, 0], [0, 10]],
        "translation": [1, 5, 0],
        "rotation": [1, 2, 3],
        "edges": [
            {
                "endpoints": [0, 1],
                "curvature": {"type": "quadratic", "params": [[0.5, -0.4]]},
            },
            {"endpoints": [1, 2]},
            {"endpoints": [2, 0]},
        ],
    }
    pair = [{"panel": "a", "edge": 0}, {"panel": "b", "edge": 0}]
    if same_direction:
        pair.append("right_wrong")
    raw = {
        "pattern": {"panels": {"a": panel, "b": panel}, "stitches": [pair]},
        "properties": {"units_in_meter": 100},
    }
    converted = to_stage3_spec(raw)
    mesh = triangulate_panels(converted)
    assert converted.pattern.panels["a"].rotation == (1, 2, 3)
    assert mesh.rest_xy[:, 1].min() < -0.02
    a, b = mesh.stitches.T
    if same_direction:
        np.testing.assert_allclose(mesh.rest_xy[a], mesh.rest_xy[b], atol=1e-8)
    else:
        np.testing.assert_allclose(
            mesh.rest_xy[a, 0] + mesh.rest_xy[b, 0], 0.12, atol=1e-8
        )
    validate_topology(raw)
    placed, xyz = build_placed_panels(raw)
    expected = Rotation.from_euler("XYZ", [1, 2, 3], degrees=True).apply(
        np.column_stack([placed.rest_xy, np.zeros(len(placed.rest_xy))])
    ) + [0.01, 0.05, 0.0]
    np.testing.assert_allclose(xyz, expected)
