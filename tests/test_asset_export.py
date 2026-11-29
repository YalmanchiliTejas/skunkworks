import json

import numpy as np
import pytest
import trimesh
from PIL import Image

from vton3d.stage4_export.export_assets import export_assets
from vton3d.stage4_export.verify_gate4 import verify


def test_portable_assets_follow_body_heading_and_retain_fit(tmp_path):
    body_dir = tmp_path / "stage1/refined"
    body_dir.mkdir(parents=True)
    stage2 = tmp_path / "stage2"
    stage2.mkdir()
    stage3 = tmp_path / "stage3"
    stage3.mkdir()

    body = trimesh.creation.icosphere(subdivisions=3)
    body.vertices *= [0.24, 0.83, 0.17]
    body.export(body_dir / "body_apose.obj")
    yaw = trimesh.transformations.rotation_matrix(0.84, [0, 1, 0])
    body.apply_transform(yaw)
    body.apply_translation([1, 2, 3])
    body.export(body_dir / "body_posed.obj")
    rgb = Image.new("RGB", (12, 8), (47, 83, 186))
    garment = trimesh.Trimesh(
        vertices=[[1.0, 1.9, 3.4], [1.1, 1.9, 3.4], [1.1, 2.2, 3.4], [1.0, 2.2, 3.4]],
        faces=[[0, 1, 2], [0, 2, 3]],
        process=False,
        visual=trimesh.visual.TextureVisuals(
            uv=[[0, 0], [1, 0], [1, 1], [0, 1]],
            material=trimesh.visual.material.PBRMaterial(baseColorTexture=rgb),
        ),
    )
    garment.export(stage3 / "draped_garment.glb")
    np.savez(
        stage3 / "fit_metrics.npz",
        vertex_strain=[0.0, 0.0, 0.05, 0.09],
        vertex_ease_mm=[35, 8, 5, 2],
    )
    (stage2 / "fabric_physics.json").write_text(
        json.dumps(
            {
                "density_kg_m2": 0.16,
                "stretch_stiffness": 450,
                "shear_stiffness": 70,
                "bend_stiffness": 0.006,
                "thickness_m": 0.001,
                "damping": 1.5,
                "friction": 0.52,
                "roughness": 0.84,
                "metallic": 0.0,
                "bump_strength": 0.15,
                "weave_scale": 32,
            }
        )
    )
    export_assets(tmp_path, seed=5, weave_normal_map=True)
    assert verify(tmp_path)["garment_vertices"] == 4
    dest = tmp_path / "stage4"
    glb = trimesh.load_scene(dest / "tryon_scene.glb", process=False)
    np.testing.assert_allclose(glb.bounds[0, 1], 0, atol=1e-5)
    # Rotating the orthogonal body axes back onto the world axes recovers its width.
    assert np.ptp(glb.geometry["mannequin"].vertices[:, 0]) == pytest.approx(
        0.48, abs=0.0002
    )
    cloth = glb.geometry["garment"]
    assert cloth.visual.material.roughnessFactor == pytest.approx(0.84)
    assert cloth.visual.material.normalTexture is not None
    np.testing.assert_array_equal(cloth.visual.material.baseColorTexture, rgb)
    overlay = trimesh.load_scene(dest / "fit_heatmap.glb", process=False)
    colors = overlay.geometry["garment"].visual.vertex_colors
    assert colors[0, 2] > colors[0, 0]
    assert colors[1, 1] > colors[1, 0]
    assert colors[2, 0] > 200 and colors[2, 1] > 120
    assert colors[3, 0] > 200 and colors[3, 1] < 50
    (dest / "garment_texture.png").unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        verify(tmp_path)


def test_orient_across_a_uv_seam_and_preserve_vertex_order():
    from vton3d.stage4_export.geometry import orient_garment

    body = trimesh.creation.box()
    a, b, c, d = np.array(
        [[0.0, 0.0, 0.6], [0.2, 0.0, 0.6], [0.2, 0.2, 0.6], [0.0, 0.2, 0.6]]
    )
    # Adjacent charts have separate vertices on their shared edge, and one
    # chart starts with inward winding. Both should face out after export.
    mesh = trimesh.Trimesh(
        vertices=[a, b, c, a, c, d], faces=[[0, 1, 2], [5, 4, 3]], process=False
    )
    result = orient_garment(mesh, body)
    np.testing.assert_array_equal(result.vertices, mesh.vertices)
    np.testing.assert_allclose(result.face_normals, [[0, 0, 1], [0, 0, 1]])
    np.testing.assert_allclose(
        result.vertex_normals[[0, 2]], result.vertex_normals[[3, 4]]
    )
