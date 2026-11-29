import numpy as np


def test_crossing_faces_change_visibility_within_one_triangle():
    from vton3d.stage3_drape.audit_render import _rasterize

    # Same footprint. Red is nearer on the left, blue on the right.
    xy = np.array([[0, 0], [12, 0], [0, 12]], dtype=float)
    red = np.column_stack((xy, [1, -1, 1]))
    blue = np.column_stack((xy, [-1, 1, -1]))
    vertices = np.vstack((red, blue))
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    colors = np.array([[255, 0, 0], [0, 0, 255]])

    def render(order):
        return _rasterize(vertices, faces[order], colors[order], np.ones(6), 12, 12)

    image = render([0, 1])
    np.testing.assert_array_equal(image[1, 1], colors[0])
    np.testing.assert_array_equal(image[1, 8], colors[1])
    np.testing.assert_array_equal(image, render([1, 0]))
