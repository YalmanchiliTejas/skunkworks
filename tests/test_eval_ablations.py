import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vton3d.eval.run_ablations import body_shape, mhr, vertex_rms
from vton3d.schemas import WarpMaterialParams
from vton3d.stage1_body.artifacts import write_obj


def test_rms_requires_corresponding_faces():
    xyz = np.zeros((3, 3))
    faces = np.array([[0, 1, 2]])
    assert vertex_rms(xyz, xyz + [0.003, 0.004, 0], faces, faces) == pytest.approx(
        0.005
    )
    with pytest.raises(ValueError, match="topology"):
        vertex_rms(xyz, xyz, faces, faces[:, ::-1])


def test_body_ablation_rejects_rigid_repositioning(tmp_path):
    runs = [tmp_path / n for n in ("a", "b")]
    triangle = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    for i, run in enumerate(runs):
        stage2 = run / "stage2"
        stage2.mkdir(parents=True)
        pattern = (
            Path(__file__).resolve().parents[1]
            / "configs/garment_templates/t_shirt.json"
        )
        (stage2 / "pattern_spec.json").write_bytes(pattern.read_bytes())
        material = WarpMaterialParams(
            density_kg_m2=0.1,
            stretch_stiffness=100,
            shear_stiffness=20,
            bend_stiffness=0.01,
            damping=1,
            friction=0.2,
            thickness_m=0.001,
        )
        (stage2 / "fabric_physics.json").write_text(material.model_dump_json())
        refined = run / "stage1/refined"
        refined.mkdir(parents=True)
        xyz = triangle if not i else triangle[:, [1, 2, 0]] + 1
        write_obj(refined / "body_apose.obj", xyz, np.array([[0, 1, 2]]))
    with pytest.raises(ValueError, match="distinct"):
        body_shape(Namespace(run_a=runs[0], run_b=runs[1]))


def test_refinement_grid_includes_both_overlays(tmp_path):
    for kind, color, metrics in [
        ("raw", "red", {"silhouette_iou_raw": 0.75, "mask_source": "sam2"}),
        (
            "refined",
            "blue",
            {
                "silhouette_iou_raw": 0.75,
                "silhouette_iou_refined": 0.8,
                "refinement": {"steps": [0.5], "l2_weight": 0.01},
            },
        ),
    ]:
        stage = tmp_path / "stage1" / kind
        stage.mkdir(parents=True)
        Image.new("RGB", (40, 80), color).save(stage / "debug_overlay.png")
        (stage / "metrics.json").write_text(
            json.dumps(dict(seed=42, latency_sec=1, **metrics))
        )
    output = mhr(Namespace(run_dir=tmp_path))
    with Image.open(output) as grid:
        assert grid.getpixel((240, 280)) == (255, 0, 0)
        assert grid.getpixel((720, 280)) == (0, 0, 255)
