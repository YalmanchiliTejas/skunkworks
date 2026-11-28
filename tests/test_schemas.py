import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from vton3d.schemas import (
    Camera,
    GarmentPatternArtifact,
    PipelineConfig,
    Refinement,
    RigState,
    ShapeMetrics,
)
from vton3d.stage2_garment.material_library import MATERIALS


def test_default_config():
    path = Path(__file__).resolve().parents[1] / "configs/pipeline_default.yaml"
    config = PipelineConfig.model_validate(yaml.safe_load(path.read_text()))
    assert config.refinement.l2_weight > 0
    assert all(step > 0 for step in config.refinement.steps)


def test_camera_json_roundtrip():
    camera = Camera(width=60, height=40, focal_length_px=70, translation_m=(1, 2, 3))
    data = json.loads(camera.model_dump_json())
    assert data["rotation_world_to_camera"] == [[1, 0, 0], [0, -1, 0], [0, 0, -1]]
    assert (data["cx"], data["cy"]) == (30, 20)
    assert Camera.model_validate(data) == camera


@pytest.mark.parametrize(
    "overrides",
    [
        {"width": 0},
        {"focal_length_px": float("inf")},
        {"translation_m": [0, 1]},
        {"rotation_world_to_camera": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]},
        {"cx": 1},
    ],
)
def test_invalid_camera(overrides):
    fields = {
        "width": 10,
        "height": 20,
        "focal_length_px": 30,
        "translation_m": (0, 0, 2),
    }
    with pytest.raises(ValidationError):
        Camera.model_validate(fields | overrides)


def test_material_priors_validate():
    assert (
        MATERIALS["denim_14oz"].area_density_kg_m2
        > MATERIALS["silk_chiffon"].area_density_kg_m2
    )
    denim = MATERIALS["denim_14oz"]
    with pytest.raises(ValidationError):
        type(denim).model_validate(denim.model_dump() | {"area_density_kg_m2": -1})


def test_garment_backend_contract():
    for backend in ("chatgarment", "vlm_garmentcode_fallback"):
        assert (
            GarmentPatternArtifact(backend=backend).pattern_spec == "pattern_spec.json"
        )
    with pytest.raises(ValidationError):
        GarmentPatternArtifact(
            backend="chatgarment", pattern_spec="../pattern_spec.json"
        )


def test_metrics_reject_invalid_iou():
    with pytest.raises(ValidationError):
        ShapeMetrics(
            seed=42,
            refinement=Refinement(steps=(0.5,), l2_weight=0.01),
            latency_sec=1,
            silhouette_iou_raw=0.6,
            silhouette_iou_refined=1.01,
        )


@pytest.mark.parametrize(
    "field,wrong",
    [
        ("identity_coeffs", [0] * 44),
        ("model_parameters", [0] * 136),
        ("face_expr_coeffs", [0] * 71),
        ("identity_coeffs", [float("nan")] * 45),
    ],
)
def test_mhr_shapes_and_finite_coefficients(field, wrong):
    values = {
        "identity_coeffs": [0] * 45,
        "model_parameters": [0] * 204,
        "face_expr_coeffs": [0] * 72,
    }
    assert len(RigState(**values).model_parameters) == 204
    with pytest.raises(ValidationError):
        RigState.model_validate(values | {field: wrong})
