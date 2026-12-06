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
    stage2: str = ".venvs/stage2/bin/python"
    stage3: str = ".venvs/stage3/bin/python"
    stage4: str = ".venvs/stage4/bin/python"


class BodyInput(Contract):
    image: Literal["person.png"] = "person.png"
    mask: Literal["input_mask.png"] | None = None
    profile: Literal["person_profile.png"] | None = None
    profile_mask: Literal["input_profile_mask.png"] | None = None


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
    mask_source: Literal["input_mask.png", "input_profile_mask.png", "sam2", "grabcut"]


class BodyViewMetrics(Contract):
    silhouette_iou_raw: IoU
    silhouette_iou_refined: IoU
    median_depth_error_mm: Annotated[float, Field(ge=0)] | None = None
    depth_focal_px: PositiveFloat | None = None
    depth_model: str | None = None


class ShapeMetrics(Contract):
    views: dict[str, BodyViewMetrics] | None = None
    latency_sec: float = Field(ge=0)
    silhouette_iou_raw: IoU
    silhouette_iou_refined: IoU
    seed: int
    refinement: Refinement


TemplateName = Literal["t_shirt", "long_sleeve_shirt", "sleeveless_top", "a_line_dress"]
FabricFamily = Literal["silk_chiffon", "cotton_jersey", "denim_14oz"]


class PatternChoice(Contract):
    template: TemplateName
    chest_width_cm: Annotated[float, Field(ge=32, le=72)]
    body_length_cm: Annotated[float, Field(ge=32, le=135)]


class TextilePrior(Contract):
    fabric_family: FabricFamily
    fiber_composition: str = Field(min_length=1, max_length=200)
    weave: str = Field(min_length=1, max_length=100)
    estimated_gsm: Annotated[float, Field(ge=15, le=800)]
    fit_intent: Literal["fitted", "regular", "relaxed"]


class WarpMaterialParams(Contract):
    """Areal density, membrane stiffness (N/m), bending (N m), drag (1/s)."""

    roughness: IoU = 0.8
    metallic: Literal[0.0] = 0.0
    bump_strength: IoU = 0.0
    weave_scale: PositiveFloat = 1.0  # Repeats per normalized texture coordinate.
    density_kg_m2: PositiveFloat
    stretch_stiffness: PositiveFloat
    shear_stiffness: PositiveFloat
    bend_stiffness: PositiveFloat
    damping: Annotated[float, Field(ge=0)]
    friction: Annotated[float, Field(ge=0, le=1)]
    thickness_m: Annotated[float, Field(gt=0, le=0.02)]

    @property
    def area_density_kg_m2(self):
        return self.density_kg_m2


class PatternEdge(Contract):
    endpoints: tuple[int, int]


class PatternPanel(Contract):
    translation: tuple[float, float, float]
    rotation: tuple[float, float, float]
    vertices: Annotated[tuple[tuple[float, float], ...], Field(min_length=3)]
    edges: Annotated[tuple[PatternEdge, ...], Field(min_length=3)]

    @model_validator(mode="after")
    def closed_loop(self):
        n = len(self.vertices)
        starts = [edge.endpoints[0] for edge in self.edges]
        ends = [edge.endpoints[1] for edge in self.edges]
        if sorted(starts) != list(range(n)) or ends != starts[1:] + starts[:1]:
            raise ValueError(
                "Panel edges must traverse every vertex once in a closed loop"
            )
        if len(set(self.vertices)) != n:
            raise ValueError("Panel vertices must have distinct coordinates")
        return self


class StitchEndpoint(Contract):
    same_direction: bool = False
    panel: str
    edge: Annotated[int, Field(ge=0)]


class SewingPattern(Contract):
    panels: dict[str, PatternPanel]
    panel_order: tuple[str, ...]
    stitches: Annotated[
        tuple[tuple[StitchEndpoint, StitchEndpoint], ...], Field(min_length=1)
    ]

    @model_validator(mode="after")
    def stitch_graph(self):
        if sorted(self.panel_order) != sorted(self.panels):
            raise ValueError("panel_order must list each panel once")
        sewn = set()
        for stitch in self.stitches:
            for point in stitch:
                if point.panel not in self.panels or point.edge >= len(
                    self.panels[point.panel].edges
                ):
                    raise ValueError("Stitch references a missing panel or edge")
                key = (point.panel, point.edge)
                if key in sewn:
                    raise ValueError(f"Edge sewn more than once: {key}")
                sewn.add(key)
        return self


class PatternProperties(Contract):
    units_in_meter: Literal[100] = 100
    normalized_edge_loops: Literal[True] = True
    normalize_panel_translation: Literal[False] = False
    curvature_coords: Literal["relative"] = "relative"


class PatternSpec(Contract):
    """Straight-edged, instantiated subset of the GarmentCode sewing-pattern format."""

    pattern: SewingPattern
    properties: PatternProperties
    parameters: Annotated[dict, Field(max_length=0)]
    parameter_order: Annotated[tuple, Field(max_length=0)]


class GarmentPatternArtifact(Contract):
    backend: Literal["chatgarment", "vlm_garmentcode_fallback", "garment_diffusion"]
    pattern_spec: Literal["pattern_spec.json"] = "pattern_spec.json"
    fabric_physics: Literal["fabric_physics.json"] = "fabric_physics.json"
    textile_prior: Literal["textile_prior.json"] = "textile_prior.json"
    garment_back_rgba: Literal["garment_back_rgba.png"] | None = None
    garment_rgba: Literal["garment_rgba.png"] = "garment_rgba.png"
    garment_mask: Literal["garment_mask.png"] = "garment_mask.png"


class DiffusionCandidate(Contract):
    seed: int
    conditioning: Literal["original", "contrast_lifted"]
    cfg_scale: Annotated[float, Field(ge=0)]
    panel_count: Annotated[int, Field(ge=0)]
    pruned_stitches: Annotated[int, Field(ge=0)]
    rescued_stitches: Annotated[int, Field(ge=0)]
    front_iou: IoU | None = None
    back_iou: IoU | None = None
    combined_iou: IoU | None = None
    error: str | None = None


class ExtractionMetrics(Contract):
    candidates: tuple[DiffusionCandidate, ...] = ()
    selected_candidate: Annotated[int, Field(ge=0)] | None = None
    pruned_stitches: Annotated[int, Field(ge=0)] = 0
    rescued_stitches: Annotated[int, Field(ge=0)] = 0
    uv_outside_mask_rate: IoU | None = None
    size: Literal["XS", "S", "M", "L", "XL"] | None = "M"
    measurements_px: dict[str, float] = Field(default_factory=dict)
    fitted_cm: dict[str, float] = Field(default_factory=dict)
    seed: int
    latency_sec: Annotated[float, Field(ge=0)]
    choice: PatternChoice | None = None
    diffusion_checkpoint: str | None = None
    pattern_source: str
    mask_source: Literal["provided", "alpha", "grabcut"]
    foreground_pixels: PositiveInt


class GarmentMetrics(Contract):
    seed: int
    latency_sec: Annotated[float, Field(ge=0)]
    extraction: ExtractionMetrics
    material_latency_sec: Annotated[float, Field(ge=0)]
    material_source: str
    fabric_family: FabricFamily


class RigState(Contract):
    identity_coeffs: Annotated[tuple[float, ...], Field(min_length=45, max_length=45)]
    model_parameters: Annotated[
        tuple[float, ...], Field(min_length=204, max_length=204)
    ]
    face_expr_coeffs: Annotated[tuple[float, ...], Field(min_length=72, max_length=72)]


class DrapeMetrics(Contract):
    seed: int
    latency_sec: Annotated[float, Field(ge=0)]
    warp_version: str
    device: str
    vertex_count: PositiveInt
    input_sha256: dict[str, str]
    phase_a_substeps: PositiveInt
    phase_b_substeps: PositiveInt
    phase_c_substeps: PositiveInt
    phase_a_max_seam_gap_m: Annotated[float, Field(ge=0, lt=0.003)]
    phase_b_max_seam_gap_m: Annotated[float, Field(ge=0)]
    phase_c_max_seam_gap_m: Annotated[float, Field(ge=0)]
    interpenetration_rate_pre_pushout: IoU
    interpenetration_rate_post_pushout: IoU
    interpenetration_rate: IoU
    mean_dihedral_curvature: Annotated[float, Field(ge=0)]


class DrapeMeasurement(BaseModel):
    # Stage 3 can add metrics independently. This consumer needs one field.
    mean_dihedral_curvature: Annotated[float, Field(ge=0, allow_inf_nan=False)]


class MaterialComparison(Contract):
    seed: int
    runs: dict[str, str]
    mean_dihedral_curvature: dict[str, float]
    absolute_curvature_difference_rad: Annotated[float, Field(ge=0)]
    vertex_rms_displacement_m: Annotated[float, Field(ge=0)]


class PipelineReport(Contract):
    run_id: str
    stages: dict[str, dict]
    material_ablation: MaterialComparison | None = None


class CompositeArtifact(Contract):
    final_composite: Literal["final_composite.png"] = "final_composite.png"
    coarse_composite: Literal["coarse_composite.png"] = "coarse_composite.png"
    vis_mask: Literal["vis_mask.png"] = "vis_mask.png"
    inpaint_mask: Literal["mask_inpaint.png"] = "mask_inpaint.png"
    depth: Literal["depth.png"] = "depth.png"
    normal: Literal["normal.png"] = "normal.png"
    prompt: str = Field(min_length=1)
    base_model: Literal["diffusers/stable-diffusion-xl-1.0-inpainting-0.1"] = (
        "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
    )
    vae: Literal["madebyollin/sdxl-vae-fp16-fix"] = "madebyollin/sdxl-vae-fp16-fix"
    controlnet: Literal["diffusers/controlnet-depth-sdxl-1.0"] = (
        "diffusers/controlnet-depth-sdxl-1.0"
    )
    ip_adapter: Literal["h94/IP-Adapter"] = "h94/IP-Adapter"
    control_scale: Literal[0.75] = 0.75
    adapter_scale: Literal[0.60] = 0.60


class CompositeMetrics(Contract):
    latency_sec: Annotated[float, Field(ge=0)]
    seed: int
    denoise_strength: Annotated[float, Field(gt=0, le=1)]
    unmasked_max_abs_diff: Annotated[int, Field(ge=0, le=255)]
    visible_garment_px_ratio: IoU
    offload: Literal["sequential_cpu", "model_cpu", "cuda"]


class AssetBundle(Contract):
    scene_obj: Literal["tryon_scene.obj"] = "tryon_scene.obj"
    garment_obj: Literal["draped_garment_only.obj"] = "draped_garment_only.obj"
    scene_glb: Literal["tryon_scene.glb"] = "tryon_scene.glb"
    heatmap_glb: Literal["fit_heatmap.glb"] = "fit_heatmap.glb"
    materials: Literal["tryon_scene.mtl"] = "tryon_scene.mtl"
    texture: Literal["garment_texture.png"] = "garment_texture.png"
    normal_map: Literal["weave_normal.png"] | None = None
    # Maps MHR homogeneous column vectors (meters) to the exported scene.
    world_to_scene: tuple[tuple[float, float, float, float], ...] = Field(
        min_length=4, max_length=4
    )
    input_sha256: dict[str, str]
    output_sha256: dict[str, str]


class AssetMetrics(Contract):
    latency_sec: float = Field(ge=0)
    seed: int
    body_vertices: PositiveInt
    garment_vertices: PositiveInt
