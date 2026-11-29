import json

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

from vton3d.stage2_garment.extract_pattern import load_pattern
from vton3d.stage3_drape.build_panels import triangulate_panels
from vton3d.stage3_drape.uv_project import export_garment, project_texture


def photo(path, color, margin):
    mask = Image.new("L", (146, 130))
    ImageDraw.Draw(mask).polygon(
        [
            (10, 32),
            (46, 11),
            (65, 19),
            (78, 10),
            (96, 14),
            (132, 42),
            (122, 60),
            (99, 49),
            (102, 115),
            (46, 117),
            (46, 47),
            (20, 58),
        ],
        fill=255,
    )
    foreground = np.asarray(mask) != 0
    depth = distance_transform_edt(foreground)
    rgba = np.full((130, 146, 4), 255, np.uint8)
    rgba[..., :3][depth > margin] = color
    rgba[43:48, 66:74, :3] = 250  # Enclosed white chest logo.
    rgba[..., 3] = np.asarray(mask)
    Image.fromarray(rgba).save(path)
    keypoints = {
        "neck_center": [65, 19],
        "neck_left": [59, 17],
        "neck_right": [78, 10],
        "shoulder_left": [46, 11],
        "shoulder_right": [96, 14],
        "armpit_left": [46, 47],
        "armpit_right": [99, 49],
        "cuff_left_top": [10, 32],
        "cuff_left_bot": [20, 58],
        "cuff_right_top": [132, 42],
        "cuff_right_bot": [122, 60],
        "waist_left": [46, 83],
        "waist_right": [100, 83],
        "hem_left": [46, 117],
        "hem_right": [102, 115],
    }
    (path.parent / ("keypoints_" + path.stem + ".json")).write_text(
        json.dumps(keypoints)
    )
    return foreground


@pytest.mark.parametrize("has_back", [True, False])
def test_semantic_charts_only_sample_the_segmented_garment(tmp_path, has_back):
    front, back = tmp_path / "front.png", tmp_path / "back.png"
    front_mask = photo(front, (17, 19, 35), 4)
    back_mask = photo(back, (50, 24, 22), 4)
    mesh = triangulate_panels(load_pattern("t_shirt"), spacing=0.032)
    back = back if has_back else None
    texture, uv = project_texture(mesh, front, back)
    atlas = np.asarray(texture)
    original = np.asarray(Image.open(front))[..., :3]
    np.testing.assert_array_equal(
        original[front_mask], atlas[:, : original.shape[1]][front_mask]
    )
    np.testing.assert_array_equal(original[0, 0], atlas[0, 0])
    assert np.all(atlas == 250, axis=-1).any()
    positions = uv * [texture.width, -texture.height] + [-0.5, texture.height - 0.5]
    for name in np.unique(mesh.labels):
        target = front_mask if name.endswith("front") or back is None else back_mask
        offset = 0 if name.endswith("front") or back is None else front_mask.shape[1]
        occupancy = np.zeros(target.shape, np.uint8)
        triangles = mesh.faces[mesh.labels[mesh.faces[:, 0]] == name]
        xy = positions - [offset, texture.height - target.shape[0]]
        for tri in np.rint(xy[triangles]).astype(np.int32):
            cv2.fillConvexPoly(occupancy, tri, 1)
        assert occupancy.sum() > 0
        assert target[occupancy != 0].all(), name
    vertices = np.column_stack((mesh.rest_xy, np.zeros(len(uv))))
    bleed, outside = export_garment(
        tmp_path, vertices, mesh, front, back, return_quality=True
    )
    assert outside == 0.0
    assert bleed > 0  # The deliberate 4-pixel white rim is part of the supplied cutout.


def test_nearest_padding_stops_at_three_pixels_and_preserves_foreground(tmp_path):
    from vton3d.stage3_drape.uv_project import project_texture_with_quality

    path = tmp_path / "front.png"
    mask = photo(path, (17, 22, 34), 0)
    panels = triangulate_panels(load_pattern("t_shirt"), spacing=0.04)
    texture, _, bleed, outside = project_texture_with_quality(panels, path)
    original = np.asarray(Image.open(path))[..., :3]
    atlas = np.asarray(texture)
    distance, nearest = distance_transform_edt(~mask, return_indices=True)
    gutter = (~mask) & (distance <= 3)
    np.testing.assert_array_equal(original[mask], atlas[mask])
    np.testing.assert_array_equal(original[distance > 3], atlas[distance > 3])
    np.testing.assert_array_equal(original[tuple(nearest)][gutter], atlas[gutter])
    assert outside == bleed == 0.0


def test_grabcut_repairs_isolated_logo_speckles_only():
    from vton3d.stage2_garment.extract_pattern import _repair_grabcut_pinholes

    mask = np.zeros((80, 60), np.uint8)
    mask[5:-5, 5:-5] = 255
    mask[20:22, 22:26] = 0
    mask[20:30, 30:36] = 0
    mask[21:22, 5:10] = 0
    repaired = _repair_grabcut_pinholes(mask)
    assert np.all(repaired[20:22, 22:26] == 255)
    assert not repaired[20:30, 30:36].any()
    assert not repaired[21:22, 5:10].any()


@pytest.mark.parametrize(
    "color,margin,expect_bleed",
    [
        ((245, 245, 245), 22, False),
        ((18, 24, 30), 10, True),
    ],
)
def test_bleed_distinguishes_white_fabric_from_a_retained_background_rim(
    tmp_path, color, margin, expect_bleed
):
    from vton3d.stage3_drape.uv_project import project_texture_with_metrics

    front = tmp_path / "front.png"
    photo(front, color, margin)
    panels = triangulate_panels(load_pattern("t_shirt"), spacing=0.035)
    _, _, rate = project_texture_with_metrics(panels, front)
    assert (rate > 0) is expect_bleed


def test_photo_landmarks_drive_front_waist_position_and_leave_back_registered(tmp_path):
    front, back = tmp_path / "front.png", tmp_path / "back.png"
    photo(front, (17, 22, 34), 0)
    photo(back, (51, 18, 28), 0)
    mesh = triangulate_panels(load_pattern("t_shirt"), spacing=0.024)
    atlas, uv_before = project_texture(mesh, front, back)
    path = tmp_path / "keypoints_front.json"
    points = json.loads(path.read_text())
    points["waist_right"][0] -= 10
    path.write_text(json.dumps(points))
    _, uv_after = project_texture(mesh, front, back)
    right_waist = np.linalg.norm(mesh.rest_xy - [0.25, -0.62 * 0.65], axis=1)
    right_waist[mesh.labels != "front"] = np.inf
    vertex = right_waist.argmin()
    assert (uv_before[vertex, 0] - uv_after[vertex, 0]) * atlas.width > 8
    np.testing.assert_array_equal(
        uv_before[mesh.labels == "back"], uv_after[mesh.labels == "back"]
    )
