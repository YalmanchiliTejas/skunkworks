from pathlib import Path


def pytest_addoption(parser):
    group = parser.getgroup("vton3d", "virtual try-on integration tests")
    group.addoption(
        "--run-dir",
        type=Path,
        help="Existing Stage 1 run for the material-sensitivity check",
    )
    group.addoption(
        "--garment",
        type=Path,
        help="Garment photo when the existing run has no extracted pattern",
    )
    group.addoption(
        "--garment-mask", type=Path, help="Optional binary mask accompanying --garment"
    )
    group.addoption(
        "--device",
        default="cuda",
        help="Warp device for material sensitivity (default: cuda)",
    )
