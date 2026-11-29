import numpy as np

from vton3d.stage3_drape.fit import measure_fit


def test_uniform_stretch_and_signed_ease():
    flat = np.array([[0, 0], [1, 0], [0, 1], [1, 1.0]], dtype=float)
    faces = np.array([[0, 1, 2], [1, 3, 2]])
    draped = np.column_stack((flat * 1.10, np.zeros(4)))
    strain, ease, stats = measure_fit(
        flat, faces, draped, [-0.002, 0.005, 0.007, 0.009]
    )
    np.testing.assert_allclose(strain, 0.10)
    np.testing.assert_allclose(ease, [-2.0, 5.0, 7.0, 9.0])
    np.testing.assert_allclose(stats["tight_area_fraction"], 0.5)
    np.testing.assert_allclose(stats["p95_strain_pct"], 10)
    np.testing.assert_allclose(stats["mean_ease_mm"], 4.75)
