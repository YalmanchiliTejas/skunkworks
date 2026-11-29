import numpy as np

from vton3d.schemas import Camera
from vton3d.stage1_body.depth_pro2 import millimeters, model_for_memory
from vton3d.stage1_body.joint_fit import camera_depth, depth_residual


def test_depth_is_nearest_perspective_correct_camera_z():
    camera = Camera(width=16, height=16, focal_length_px=8, translation_m=(0, 0, 0))
    xy = np.array([[2.0, 2.0], [14.0, 2.0], [2.0, 14.0]])
    depth = np.array([1.0, 2.0, 4.0])
    camera_points = np.column_stack(((xy - 8) * depth[:, None] / 8, depth))
    xyz = camera_points * [1, -1, -1]
    vertices = np.vstack((xyz, xyz * 4))
    faces = np.array([[3, 4, 5], [0, 1, 2]])
    result = camera_depth(vertices, faces, camera)
    assert np.isclose(result[6, 6], 1 / np.mean(1 / depth))
    assert np.isinf(result[15, 15])
    np.testing.assert_equal(result, camera_depth(vertices, faces[::-1], camera))


def test_metric_offset_closes_after_warmup():
    rendered = np.full((5, 5), 2.0)
    predicted = np.full((5, 5), 2.2)
    interior = np.ones((5, 5), bool)
    interior[0] = False
    predicted[0] = 500
    warm, _ = depth_residual(rendered, predicted, interior, offset_limit=0.25)
    final, median_mm = depth_residual(rendered, predicted, interior, offset_limit=0)
    assert np.isclose(warm, 0) and final > 0
    assert np.isclose(median_mm, 200)


def test_metric_depth_encoding_and_memory_choice():
    depth = np.array([[1.2344, np.inf, np.nan, -1.0, 74.0]], dtype=float)
    np.testing.assert_array_equal(millimeters(depth), [[1234, 0, 0, 0, 0]])
    assert model_for_memory(6 * 2**30) == "apple/DepthPro2-B"
    assert model_for_memory(10 * 2**30) == "apple/DepthPro2-L"


def test_joint_shape_and_independent_camera_updates():
    import pytest

    torch = pytest.importorskip("torch")
    from vton3d.schemas import Refinement, RigState
    from vton3d.stage1_body.joint_fit import View, fit

    # Known plane on an articulated test rig. Its two independently observed
    # image locations require opposite camera shifts and the same body width.
    rest = np.array(
        [[-0.3, -0.6, 0], [0.3, -0.6, 0], [0.3, 0.6, 0], [-0.3, 0.6, 0]], np.float32
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]])

    def rig(beta, pose, expression):
        xyz = torch.as_tensor(rest, device=beta.device).clone()
        xyz[:, 0] *= 1 + beta[0, 0] * 0.4
        return xyz[None] * 100, None

    camera = Camera(width=128, height=128, focal_length_px=130, translation_m=(0, 0, 2))
    state = RigState(
        identity_coeffs=[0.0] * 45,
        model_parameters=[0.0] * 204,
        face_expr_coeffs=[0.0] * 72,
    )
    views = []
    for name, dx in (("front", -0.0225), ("profile", 0.0225)):
        observed = camera.model_copy(update={"translation_m": (dx, 0, 2)})
        target_vertices = rest.copy()
        target_vertices[:, 0] *= 1.2
        z = camera_depth(target_vertices, faces, observed)
        mask = np.isfinite(z).astype(np.uint8) * 255
        views.append(View(name, state, camera, None, mask, 0.0, None, None))
    fitted = fit(
        views, faces, rig, "cpu", Refinement(steps=[0.5, 0.25], l2_weight=0.01), 42
    )
    (a, front), (b, profile) = fitted
    assert a.identity_coeffs == b.identity_coeffs
    assert a.identity_coeffs[0] == 0.5
    assert front.translation_m[0] < 0 < profile.translation_m[0]


def test_offline_sam_backbone_uses_local_hub(tmp_path, monkeypatch):
    import pytest

    torch = pytest.importorskip("torch")
    from vton3d.stage1_body.run_sam3d import sam_hub_sources

    cached = tmp_path / "facebookresearch_dinov3_main"
    cached.mkdir()
    (cached / "hubconf.py").write_text(
        "def example(pretrained):\n    return pretrained, 17\n"
    )
    previous = torch.hub.get_dir()
    torch.hub.set_dir(str(tmp_path))
    try:
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        with sam_hub_sources():
            assert torch.hub.load(
                "facebookresearch/dinov3", "example", source="github", pretrained=False
            ) == (False, 17)
            with pytest.raises(RuntimeError, match="offline"):
                torch.hub.load("owner/unknown", "some_model")
    finally:
        torch.hub.set_dir(previous)
