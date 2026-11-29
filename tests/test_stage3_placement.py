"""Check the sleeve tube against the actual A-pose arm in longitudinal cross-sections."""

from pathlib import Path

import numpy as np
import pytest

from vton3d.schemas import PatternSpec
from vton3d.stage1_body.artifacts import read_obj
from vton3d.stage3_drape.build_panels import place_panels, triangulate_panels


def _panels(name):
    path = (
        Path(__file__).resolve().parents[1]
        / "configs/garment_templates"
        / f"{name}.json"
    )
    return triangulate_panels(PatternSpec.model_validate_json(path.read_text()))


def test_t_shirt_edge_resolution():
    mesh = _panels("t_shirt")
    assert 4500 <= len(mesh.labels) <= 6000
    xyz = mesh.rest_xy[mesh.faces]
    lengths = np.linalg.norm(xyz - np.roll(xyz, -1, axis=1), axis=2)
    assert 0.012 <= np.median(lengths) <= 0.014


def _section(triangles, x):
    """Intersect triangles with x=constant, returning YZ line segments."""
    starts = triangles
    ends = np.roll(triangles, -1, axis=1)
    crossing = (starts[..., 0] < x) != (ends[..., 0] < x)
    a, b = starts[crossing], ends[crossing]
    t = (x - a[:, 0]) / (b[:, 0] - a[:, 0])
    return (a[:, 1:] + t[:, None] * (b - a)[:, 1:]).reshape(-1, 2, 2)


def _arm_section(body_tris, x):
    # Select the highest connected vertical interval; a leg can also intersect
    # the plane on a broad body. The A-pose separates arms from trunk here.
    section = _section(body_tris, x)
    y = section[..., 0]
    top = y.max()
    floor = top
    for low, high in sorted(zip(y.min(axis=1), y.max(axis=1)), key=lambda p: -p[1]):
        if high < floor - 1e-6:
            break
        floor = min(floor, low)
    center_y = (top + floor) / 2
    hits = _depths_at_y(section, center_y)
    return np.array([x, center_y, (hits.min() + hits.max()) / 2])


def _depths_at_y(section, y):
    a, b = section[:, 0], section[:, 1]
    crosses = (a[:, 0] < y) != (b[:, 0] < y)
    a, b = a[crosses], b[crosses]
    return a[:, 1] + (b[:, 1] - a[:, 1]) * (y - a[:, 0]) / (b[:, 0] - a[:, 0])


@pytest.mark.parametrize("template", ["t_shirt", "long_sleeve_shirt"])
def test_sleeves_enclose_and_follow_apose_arms(pytestconfig, template):
    run = pytestconfig.getoption("--run-dir")
    if run is None:
        pytest.skip(
            "Supply --run-dir to inspect sleeve alignment on an existing MHR body"
        )
    body, faces = read_obj(run / "stage1/refined/body_apose.obj")
    mesh = _panels(template)
    cloth = place_panels(mesh, body, faces)
    for side in ("left", "right"):
        sleeve = np.char.startswith(mesh.labels, f"sleeve_{side}_")
        tris = cloth[mesh.faces[sleeve[mesh.faces].all(axis=1)]]
        # Use cuts inside the sleeve, clear of its angled armhole and open cuff.
        x_min, x_max = np.min(tris[..., 0]), np.max(tris[..., 0])
        body_centers, cloth_centers = [], []
        for x in x_min + np.array([0.37, 0.5, 0.63]) * (x_max - x_min):
            arm = _arm_section(body[faces], x)
            section = _section(tris, x)
            z = _depths_at_y(section, arm[1])
            assert len(z) >= 2 and z.min() < arm[2] < z.max()
            # Every radial direction must exit the closed sleeve contour.
            # Checking just its anterior and posterior extremes also passes
            # for two parallel, unwrapped sheets.
            rel = section - arm[None, None, 1:]
            for theta in np.arange(8) * np.pi / 8:
                normal = np.array([np.cos(theta), np.sin(theta)])
                direction = np.array([-normal[1], normal[0]])
                rotated = np.stack((rel @ normal, rel @ direction), axis=-1)
                hits = _depths_at_y(rotated, 0)
                assert len(hits) >= 2 and hits.min() < 0 < hits.max()
            yz = section.reshape(-1, 2)
            cloth_centers.append(np.r_[x, (yz.min(axis=0) + yz.max(axis=0)) / 2])
            body_centers.append(arm)
        arm_axis = body_centers[-1] - body_centers[0]
        sleeve_axis = cloth_centers[-1] - cloth_centers[0]
        alignment = (
            arm_axis
            @ sleeve_axis
            / (np.linalg.norm(arm_axis) * np.linalg.norm(sleeve_axis))
        )
        assert alignment > np.cos(np.deg2rad(20))


def test_apose_sleeve_front_and_back_close_both_longitudinal_seams(pytestconfig):
    run = pytestconfig.getoption("--run-dir")
    if run is None:
        pytest.skip("Supply --run-dir for an MHR A-pose")
    body, faces = read_obj(run / "stage1/refined/body_apose.obj")
    mesh = _panels("t_shirt")
    cloth = place_panels(mesh, body, faces)
    for side in ("left", "right"):
        a, b = mesh.stitches.T
        both = np.char.startswith(
            mesh.labels[a], f"sleeve_{side}_"
        ) & np.char.startswith(mesh.labels[b], f"sleeve_{side}_")
        assert np.linalg.norm(cloth[a[both]] - cloth[b[both]], axis=1).max() < 0.001
