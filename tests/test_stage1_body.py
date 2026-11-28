import numpy as np
import pytest

from vton3d.schemas import Camera
from vton3d.stage1_body.rasterize import project, silhouette, silhouette_iou
from vton3d.stage1_body.refine_shape import search_identity


def test_projection_and_union_at_original_resolution():
    cam = Camera(width=60, height=40, focal_length_px=20, translation_m=(0, 0, 2))
    points = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    np.testing.assert_allclose(project(points, cam), [[30, 20], [40, 20], [30, 10]])
    mask = silhouette(points, np.array([[0, 1, 2], [2, 1, 0]]), cam)
    assert mask.shape == (40, 60) and mask[18, 32] and not mask[22, 32]
    assert silhouette_iou(mask, mask) == 1
    with pytest.raises(ValueError, match="depth"):
        project(points + [0, 0, 4], cam)


def test_regularized_shape_search():
    initial = np.zeros(45, np.float32)

    def score(identity):
        return 1 - min(1, (identity[0] - 0.5) ** 2)

    from vton3d.schemas import Refinement

    fitted, raw, final = search_identity(
        initial, score, Refinement(steps=(0.5,), l2_weight=0.01), 42
    )
    assert raw == 0.75 and final == 1 and fitted[0] == 0.5
    assert not initial.any() and not fitted[1:].any()
    held, _, _ = search_identity(
        initial, score, Refinement(steps=(0.5,), l2_weight=100), 42
    )
    np.testing.assert_array_equal(held, initial)
