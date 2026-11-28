"""Starting priors for Warp's triangle and bending terms, pending drape calibration."""

from vton3d.schemas import WarpMaterialParams

MATERIALS = {
    "silk_chiffon": WarpMaterialParams(
        area_density_kg_m2=0.035, tri_ke=600, edge_ke=0.002, tri_kd=0.1, edge_kd=0.001
    ),
    "denim_14oz": WarpMaterialParams(
        area_density_kg_m2=0.475, tri_ke=3500, edge_ke=0.08, tri_kd=0.5, edge_kd=0.01
    ),
}
