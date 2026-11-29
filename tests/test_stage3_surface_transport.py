import numpy as np

from vton3d.stage3_drape.transport import _nearest_four, transport


def test_body_frame_rotation_translation_and_identity_roundtrip():
    body = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
    cloth = np.array([[0.02, 0.2, -0.02], [0.3, 0.15, -0.03], [0.21, 0.41, -0.01]])
    cloth_faces = np.array([[0, 2, 1]])
    sleeve = np.ones(3, dtype=bool)
    rotation = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    offset = [0.3, -0.2, 0.8]
    np.testing.assert_allclose(
        transport(cloth, cloth_faces, sleeve, body, body, faces), cloth, atol=1e-10
    )
    moved = transport(
        cloth, cloth_faces, sleeve, body, body @ rotation.T + offset, faces
    )
    np.testing.assert_allclose(moved, cloth @ rotation.T + offset, atol=1e-10)


def test_nearest_four_include_long_face_with_distant_centroid():
    tri = np.array([[0.0, 0.0, 0.0], [9.0, 0.0, 0.0], [0.0, 9.0, 0.0]])
    small = tri * 0.01
    triangles = np.stack(
        [tri, *[small + [0.0, 0.0, h] for h in (0.1, 0.2, 0.3, 0.4, 0.5)]]
    )
    ids, dist = _nearest_four(np.array([[0.02, 0.02, 0.001]]), triangles)
    assert ids.tolist() == [[0, 1, 2, 3]]
    np.testing.assert_allclose(dist, [[0.001, 0.099, 0.199, 0.299]])


def test_sleeve_selects_facing_skin_within_the_contact_shell():
    triangle = np.array([[0, 0, 0.0], [1, 0, 0.0], [0, 1, 0.0]])
    heights = np.array([0.001, 0.0011, 0.0012, 0.0013, 0.003, 0.0031, 0.0032, 0.0033])
    triangles = (
        triangle[None] + np.column_stack((np.zeros((8, 2)), heights))[:, None, :]
    )
    normals = np.tile([0.0, 0.0, -1.0], (8, 1))
    normals[4:, 2] = 1
    ids, distance = _nearest_four(
        np.array([[0.2, 0.2, 0.0]]), triangles, np.array([[0.0, 0.0, 1.0]]), normals
    )
    np.testing.assert_array_equal(ids[0], [4, 5, 6, 7])
    np.testing.assert_allclose(distance[0], heights[4:])


def test_contact_sticks_slides_and_releases_at_the_clearance_shell():
    import trimesh
    import warp as wp

    from vton3d.stage3_drape.warp_sim import _contact

    # The upper plane of the box is at y=0.5. Penetration into the
    # clearance shell is 2 mm for the first two samples.
    box = trimesh.creation.box()
    mesh = wp.Mesh(
        points=wp.array(box.vertices, dtype=wp.vec3, device="cpu"),
        indices=wp.array(box.faces.ravel(), dtype=int, device="cpu"),
        support_winding_number=True,
    )
    predicted = np.array(
        [[0.001, 0.5035, 0.1], [0.020, 0.5035, 0.1], [0.003, 0.510, 0.1]]
    )
    previous = np.array([[0.0, 0.5055, 0.1], [0.0, 0.5055, 0.1], [0.0, 0.510, 0.1]])
    positions = wp.array(predicted, dtype=wp.vec3, device="cpu")
    velocities = wp.zeros_like(positions)
    wp.launch(
        _contact,
        len(positions),
        [
            positions,
            wp.array(previous, dtype=wp.vec3, device="cpu"),
            velocities,
            mesh.id,
            1.0,
            0.0055,
            0.25,
            1.0,
            0.01,
        ],
        device="cpu",
    )
    # Load times static friction is 2 mm. Once sliding, load times
    # kinetic friction removes only 0.5 mm. The separated point moves freely.
    np.testing.assert_allclose(positions.numpy()[:, 0], [0, 0.0195, 0.003], atol=2e-6)
    np.testing.assert_allclose(
        positions.numpy()[:, 1], [0.5055, 0.5055, 0.510], atol=2e-6
    )


def test_nearby_opposing_skin_motion_excluded_from_transfer():
    from scipy.spatial.transform import Rotation

    tri = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]])
    h = np.arange(8) * 0.001
    apose = tri[None] + np.column_stack((np.zeros((8, 2)), h))[:, None]
    posed = apose.copy()
    # Interleave two adjacent surfaces. Exactly four move with the anchor.
    other = [1, 3, 5, 7]
    posed[other] = (
        posed[other] @ Rotation.from_euler("z", 26, degrees=True).as_matrix().T
    )
    posed[other, :, 0] += 0.1
    faces = np.arange(24).reshape(-1, 3)
    cloth = tri * 0.25 + [0.02, 0.02, -0.0002]
    moved = transport(
        cloth,
        np.array([[0, 1, 2]]),
        np.ones(3, bool),
        apose.reshape(-1, 3),
        posed.reshape(-1, 3),
        faces,
    )
    np.testing.assert_allclose(moved, cloth, atol=1e-10)


def test_edge_projection_only_relaxes_overstretched_edges():
    import warp as wp

    from vton3d.stage3_drape.warp_sim import _limit_stretch

    x = wp.array(
        [[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 1.0, 0.0], [0.01, 1.0, 0.0]],
        dtype=wp.vec3,
        device="cpu",
    )
    edges = wp.array([[0, 1], [2, 3]], dtype=wp.vec2i, device="cpu")
    inv_mass = wp.array([2.0, 1.0, 1.0, 1.0], dtype=float, device="cpu")
    rest = wp.array([0.01, 0.01], dtype=float, device="cpu")
    wp.launch(_limit_stretch, 2, [x, inv_mass, edges, rest, 0, 0.8], device="cpu")
    p = x.numpy()
    assert 0.0135 < p[1, 0] - p[0, 0] < 0.05
    np.testing.assert_allclose(p[0, 0], 2 * (0.05 - p[1, 0]), atol=1e-6)
    np.testing.assert_allclose(p[2:], [[0.0, 1.0, 0.0], [0.01, 1.0, 0.0]], atol=1e-8)


def test_relative_frame_gate_is_strict_at_25_degrees():
    from scipy.spatial.transform import Rotation

    triangle = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0]])
    heights = np.arange(7) * 0.001
    faces = triangle[None] + np.column_stack((np.zeros((7, 2)), heights))[:, None]
    rotations = Rotation.from_euler(
        "y", np.array([120, 145, 144.99, 146, 140, 155, 100])[:, None], degrees=True
    ).as_matrix()
    ids, _ = _nearest_four(
        np.array([[0.002, 0.002, -0.001]]), faces, rotations=rotations
    )
    np.testing.assert_array_equal(ids[0], [0, 2, 4, 6])


def test_isolated_anchor_keeps_full_weight_when_no_compatible_neighbor_exists():
    tri = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0]])
    heights = np.arange(4) * 0.001
    faces = tri[None] + np.column_stack((np.zeros((4, 2)), heights))[:, None]
    rotations = np.tile(np.diag([-1.0, -1.0, 1.0]), (4, 1, 1))
    rotations[0] = np.eye(3)
    ids, distance = _nearest_four(
        np.array([[0.002, 0.002, -0.001]]), faces, rotations=rotations
    )
    assert ids[0, 0] == 0
    assert np.isfinite(distance[0]).tolist() == [True, False, False, False]


def test_body_regions_separate_upper_arms_from_flanks_on_mhr(pytestconfig):
    import pytest

    from vton3d.stage1_body.artifacts import read_obj
    from vton3d.stage3_drape.transport import _body_regions

    run = pytestconfig.getoption("--run-dir")
    if run is None:
        pytest.skip("Supply an MHR A-pose to check region binding")
    body, faces = read_obj(run / "stage1/refined/body_apose.obj")
    tags = _body_regions(body, faces)
    regions = body[faces].mean(axis=1)
    h = np.ptp(body[:, 1])
    mid = np.median(body[:, 0])
    for sign in [-1, 1]:
        upper_arm = ((regions[:, 0] - mid) * sign > 0.15 * h) & (
            regions[:, 1] > body[:, 1].min() + 0.68 * h
        )
        assert np.all(tags[upper_arm] == sign)
    core = (abs(regions[:, 0] - mid) < 0.04 * h) & (
        regions[:, 1] > body[:, 1].min() + 0.55 * h
    )
    assert np.all(tags[core] == 0)


def test_collision_escapes_a_gap_narrower_than_twice_the_cloth_clearance():
    import trimesh
    import warp as wp

    from vton3d.stage3_drape.warp_sim import (
        _accessible_shell,
        _project_shell,
        inspect_body,
    )

    lobes = []
    for sign in (-1, 1):
        lobe = trimesh.creation.icosphere(subdivisions=3, radius=0.05)
        lobe.apply_translation([sign * 0.051, 0.0, 0.0])
        lobes.append(lobe)
    body = trimesh.util.concatenate(lobes)
    v, f = np.asarray(body.vertices), np.asarray(body.faces)
    mesh = wp.Mesh(
        points=wp.array(v, dtype=wp.vec3, device="cpu"),
        indices=wp.array(f.ravel(), dtype=int, device="cpu"),
        support_winding_number=True,
    )
    x = wp.array([[0.0002, 0.002, 0]], dtype=wp.vec3, device="cpu")
    forward = np.array([0.0, 0.0, 1.0])
    shell = _accessible_shell(v, f, 0.0055, forward, "cpu")
    wp.launch(
        _project_shell,
        1,
        [x, mesh.id, shell.id, wp.vec3(*forward), 1.0, 0.0055],
        device="cpu",
    )
    signed = inspect_body(x.numpy(), v, f, "cpu")[0]
    assert signed[0] >= 0.0053


def test_sleeve_and_torso_keep_distinct_bindings_in_a_narrow_gap(monkeypatch):
    import importlib

    stage = importlib.import_module("vton3d.stage3_drape.transport")
    # Two flat skin patches face the camera in a folded axilla. Each is
    # subdivided into four nearby faces with its own translational motion.
    tri = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]])
    h = np.arange(8) * 0.0003
    src = tri[None] + np.column_stack((np.zeros((8, 2)), h))[:, None]
    posed = src.copy()
    posed[4:, :, 0] += 0.06
    parts = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    monkeypatch.setattr(stage, "_body_regions", lambda vertices, faces: parts)
    cloth = tri * 0.15 + [0.04, 0.025, 0.0001]
    faces = np.arange(24).reshape(-1, 3)
    for sleeve in (False, True):
        result = stage.transport(
            cloth,
            np.array([[0, 1, 2]]),
            np.full(3, sleeve),
            src.reshape(-1, 3),
            posed.reshape(-1, 3),
            faces,
        )
        np.testing.assert_allclose(
            result, cloth + [(0.06 if sleeve else 0.0), 0.0, 0.0], atol=1e-8
        )
