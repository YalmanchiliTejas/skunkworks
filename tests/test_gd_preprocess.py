"""Exercise split leakage and rendering with overlapping triangles in memory."""

import json

import numpy as np
import pytest

from vton3d.garment_diffusion.preprocess import official_splits, render_views


def test_official_split_rejects_leakage():
    source = {
        "training": ["garments_5000_0/default_body/rand_A"],
        "test": ["garments_5000_0/default_body/rand_A"],
        "validation": [],
    }
    with pytest.raises(ValueError, match="repeated"):
        official_splits(json.dumps(source).encode())


def test_front_and_back_resolve_different_nearest_faces():
    # Two overlapping triangles at different depths, with opposite Y centroids.
    vertices = np.array(
        [[-1, 1, 3], [1, 1, 3], [0, -1, 3], [-1, -1, -2], [1, -1, -2], [0, 1, -2]],
        float,
    )
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    colors = np.array([[180, 20, 20], [20, 20, 180]])
    front, back = (np.array(im) for im in render_views(vertices, faces, colors))
    assert front.shape == back.shape == (224, 224, 3)
    assert (front[0, 0] == 255).all() and (back[0, 0] == 255).all()
    assert front[112, 112, 0] > front[112, 112, 2]
    assert back[112, 112, 2] > back[112, 112, 0]
