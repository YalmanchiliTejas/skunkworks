"""A triangle can enter a convex body while all three vertices clear the skin."""

import numpy as np
import pytest


def test_face_centroid_clipping_and_clearance():
    pytest.importorskip("warp")
    trimesh = pytest.importorskip("trimesh")
    from vton3d.stage3_drape.metrics import penetration_metrics, push_out_to_clearance

    body = trimesh.creation.icosphere(subdivisions=2, radius=1)
    vertices = np.array([[1.1, 0, 0], [-0.55, 0.9526, 0], [-0.55, -0.9526, 0]])
    faces = np.array([[0, 1, 2]])
    measured = penetration_metrics(vertices, faces, body.vertices, body.faces, "cpu")
    assert measured["interpenetration_rate"] == 0
    assert measured["face_centroid_interpenetration_rate"] == 1
    assert 970 < measured["max_face_penetration_mm"] < 1000
    assert measured["max_edge_length_mm"] == pytest.approx(1905.25, abs=0.2)

    # Test the shell with one inside point, one exterior point under the desired
    # offset, and one point already well outside. This body's +X vertex is flat
    # in neither incident face, so classify the actual post-projection distances.
    from vton3d.stage3_drape.warp_sim import inspect_body

    points = np.array([[0.999, 0, 0], [1.003, 0, 0], [1.02, 0, 0]])
    corrected, pre = push_out_to_clearance(
        points, body.vertices, body.faces, 0.0055, "cpu"
    )
    signed, _, _ = inspect_body(corrected, body.vertices, body.faces, "cpu")
    assert pre == pytest.approx(1 / 3)
    assert np.all(signed >= 0.0055 - 1e-6)
    np.testing.assert_allclose(corrected[-1], points[-1], atol=1e-7)
