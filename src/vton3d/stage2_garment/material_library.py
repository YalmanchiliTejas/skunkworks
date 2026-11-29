"""Solver priors for reproducible ablation, independent of the image model."""

from vton3d.schemas import TextilePrior, WarpMaterialParams

# A family selects a membrane/bending/contact prior. GSM directly sets mass.
# These are research presets. Image appearance alone cannot measure stiffness.
PRIORS = {
    "silk_chiffon": TextilePrior(
        fabric_family="silk_chiffon",
        fiber_composition="silk",
        weave="plain weave",
        estimated_gsm=35,
        fit_intent="relaxed",
    ),
    "cotton_jersey": TextilePrior(
        fabric_family="cotton_jersey",
        fiber_composition="cotton",
        weave="single jersey knit",
        estimated_gsm=160,
        fit_intent="regular",
    ),
    "denim_14oz": TextilePrior(
        fabric_family="denim_14oz",
        fiber_composition="cotton",
        weave="warp-faced twill",
        estimated_gsm=475,
        fit_intent="regular",
    ),
}

# Display presets use dimensionless roughness and bump strength. weave_scale
# is thread repeats across a normalized UV tile, independent of the solver.
MATERIALS = {
    "silk_chiffon": WarpMaterialParams(
        density_kg_m2=0.035,
        stretch_stiffness=600,
        shear_stiffness=85,
        bend_stiffness=0.002,
        damping=0.6,
        friction=0.25,
        thickness_m=0.00025,
        roughness=0.35,
        metallic=0.0,
        bump_strength=0.10,
        weave_scale=96.0,
    ),
    "cotton_jersey": WarpMaterialParams(
        density_kg_m2=0.160,
        stretch_stiffness=450,
        shear_stiffness=70,
        bend_stiffness=0.006,
        damping=1.5,
        friction=0.52,
        thickness_m=0.0008,
        roughness=0.82,
        metallic=0.0,
        bump_strength=0.22,
        weave_scale=64.0,
    ),
    "denim_14oz": WarpMaterialParams(
        density_kg_m2=0.475,
        stretch_stiffness=3500,
        shear_stiffness=950,
        bend_stiffness=0.08,
        damping=2.5,
        friction=0.65,
        thickness_m=0.0014,
        roughness=0.94,
        metallic=0.0,
        bump_strength=0.45,
        weave_scale=40.0,
    ),
}


def prior_to_warp_params(prior: TextilePrior) -> WarpMaterialParams:
    values = MATERIALS[prior.fabric_family].model_dump()
    values["density_kg_m2"] = prior.estimated_gsm / 1000
    return WarpMaterialParams.model_validate(values)
