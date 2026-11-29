import numpy as np

from vton3d.schemas import Camera
from vton3d.stage1_body.rasterize import silhouette
from vton3d.stage4_composite.rasterize import Mesh, render_mesh, visibility


def test_closer_body_triangle_hides_only_the_overlapped_garment_pixels():
    cam = Camera(width=64, height=48, focal_length_px=30, translation_m=(0, 0, 3))
    f = np.array([[0, 1, 2]])
    body = Mesh(np.array([[-1.0, 0.5, 1.0], [0.0, 0.5, 1.0], [0.0, -0.5, 1.0]]), f)
    # Stage 1's Rx(180) makes the body depth 2 m and the garment depth 3 m.
    garment = Mesh(np.array([[-2.0, 1.0, 0.0], [2.0, 1.0, 0.0], [0.0, -1.5, 0.0]]), f)
    b, g = render_mesh(body, cam), render_mesh(garment, cam)
    vis = visibility(b.depth, g.depth)
    assert np.isfinite(g.depth[22, 28]) and not vis[22, 28]
    assert vis[22, 40]
    assert not vis[0, 0]
    for mesh, layer in [(body, b), (garment, g)]:
        np.testing.assert_array_equal(
            np.isfinite(layer.depth), silhouette(mesh.vertices, mesh.faces, cam) > 0
        )


def test_z_buffer_with_slanted_intersecting_triangles_is_order_independent():
    cam = Camera(width=40, height=40, focal_length_px=20, translation_m=(0, 0, 0))
    screen = np.array([[-0.8, -0.8], [0.8, -0.8], [0, 0.8]])

    def world(z):
        z = np.asarray(z)
        return np.column_stack([screen[:, 0] * z, -screen[:, 1] * z, -z])

    mesh = Mesh(
        np.vstack([world([1, 3, 2]), world([3, 1, 2])]), np.arange(6).reshape(2, 3)
    )
    a = render_mesh(mesh, cam)
    b = render_mesh(Mesh(mesh.vertices, mesh.faces[::-1]), cam)
    np.testing.assert_array_equal(a.depth, b.depth)
    assert 1 < a.depth[8, 9] < 1.3
    assert 1 < a.depth[8, 31] < 1.3
