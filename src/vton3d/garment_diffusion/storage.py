"""Common scratch boundary for the dataset, conditioning weights and generated artifacts."""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
DATASET = "chibifire/datasource-garmentcodedata-v2-parquet"
DATA_REV = "4c24cf90b078d260f41a874e13bf7096477ba2c3"
CLIP = "openai/clip-vit-large-patch14"
CLIP_REV = "32bd64288804d66eefd0ccbe215aa642df71cc41"
SPLIT_FILE = "upstream/GarmentCodeData_v2_official_train_valid_test_data_split.json"


def root():
    scratch = os.environ.get("SCRATCH")
    if not scratch or not Path(scratch).is_absolute():
        raise ValueError("Set SCRATCH to an absolute scratch filesystem path")
    target = Path(scratch).resolve() / "garment_diffusion"
    configured = Path(os.environ.get("GARMENT_DIFFUSION_ROOT", target)).resolve()
    if configured != target or target.is_relative_to(REPO):
        raise ValueError(
            "GARMENT_DIFFUSION_ROOT must be $SCRATCH/garment_diffusion outside the repository"
        )
    os.environ["GARMENT_DIFFUSION_ROOT"] = str(target)
    os.environ["HF_HOME"] = str(Path(scratch) / ".cache/huggingface")
    os.environ["PYTHONNOUSERSITE"] = "1"
    return target


def scratch_path(path):
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(root()):
        raise ValueError(f"Expected a path under {root()}, got {resolved}")
    return resolved
