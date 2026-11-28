"""Serializable contracts for the single-person pipeline (Pydantic v2)."""

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    PositiveInt,
    model_validator,
)


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)


class Refinement(Contract):
    steps: Annotated[tuple[PositiveFloat, ...], Field(min_length=1)]
    l2_weight: PositiveFloat


class PipelineConfig(Contract):
    refinement: Refinement


class Environments(Contract):
    stage1: str = Field(min_length=1)


class BodyInput(Contract):
    image: Literal["person.png"] = "person.png"
    mask: Literal["input_mask.png"] | None = None


class Camera(Contract):
    width: PositiveInt
    height: PositiveInt
    focal_length_px: PositiveFloat
    translation_m: tuple[float, float, float]
    rotation_world_to_camera: tuple[
        tuple[Literal[1], Literal[0], Literal[0]],
        tuple[Literal[0], Literal[-1], Literal[0]],
        tuple[Literal[0], Literal[0], Literal[-1]],
    ] = ((1, 0, 0), (0, -1, 0), (0, 0, -1))
    world_frame: Literal["MHR right-handed, Y up, meters"] = (
        "MHR right-handed, Y up, meters"
    )
    camera_frame: Literal["OpenCV X right, Y down, Z forward"] = (
        "OpenCV X right, Y down, Z forward"
    )
    cx: float
    cy: float

    @model_validator(mode="before")
    @classmethod
    def image_center(cls, data):
        if isinstance(data, dict) and "width" in data and "height" in data:
            data = dict(data)
            data.setdefault("cx", float(data["width"]) / 2)
            data.setdefault("cy", float(data["height"]) / 2)
        return data

    @model_validator(mode="after")
    def check_image_center(self):
        if (self.cx, self.cy) != (self.width / 2, self.height / 2):
            raise ValueError("SAM default intrinsics use the original image center")
        return self


class BodyArtifact(Contract):
    body_posed: Literal["body_posed.obj"] = "body_posed.obj"
    body_apose: Literal["body_apose.obj"] = "body_apose.obj"
    camera: Literal["camera.json"] = "camera.json"
    person_mask: Literal["person_mask.png"] = "person_mask.png"
    debug_overlay: Literal["debug_overlay.png"] = "debug_overlay.png"


IoU = Annotated[float, Field(ge=0, le=1)]


class RawMetrics(Contract):
    latency_sec: float = Field(ge=0)
    seed: int
    silhouette_iou_raw: IoU
    mask_source: Literal["input_mask.png", "sam2"]


class ShapeMetrics(Contract):
    latency_sec: float = Field(ge=0)
    silhouette_iou_raw: IoU
    silhouette_iou_refined: IoU
    seed: int
    refinement: Refinement


class WarpMaterialParams(Contract):
    """Simulation priors. Values require calibration before physical interpretation."""

    area_density_kg_m2: PositiveFloat
    tri_ke: PositiveFloat
    edge_ke: PositiveFloat
    tri_kd: Annotated[float, Field(ge=0)]
    edge_kd: Annotated[float, Field(ge=0)]


class GarmentPatternArtifact(Contract):
    backend: Literal["chatgarment", "vlm_garmentcode_fallback"]
    pattern_spec: Literal["pattern_spec.json"] = "pattern_spec.json"
    fabric_physics: Literal["fabric_physics.json"] = "fabric_physics.json"


class RigState(Contract):
    identity_coeffs: Annotated[tuple[float, ...], Field(min_length=45, max_length=45)]
    model_parameters: Annotated[
        tuple[float, ...], Field(min_length=204, max_length=204)
    ]
    face_expr_coeffs: Annotated[tuple[float, ...], Field(min_length=72, max_length=72)]
