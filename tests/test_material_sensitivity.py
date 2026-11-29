"""Paired deterministic ablation using one photo, one pattern and one body."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _run(stage, module, run, *args):
    variable = f"VTON_{stage.upper()}_PYTHON"
    env = os.environ.copy()
    configured = yaml.safe_load((ROOT / "configs/envs.yaml").read_text())
    executable = env.get(variable) or configured.get(stage)
    if not executable:
        pytest.fail(f"Set {variable} to the isolated {stage} interpreter")
    interpreter = ROOT / executable
    if not interpreter.is_file():
        pytest.fail(f"{variable} resolves to missing {interpreter}")
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(ROOT / "src"), env.get("PYTHONPATH")])
    )
    subprocess.run(
        [
            str(interpreter),
            "-m",
            "vton3d." + module,
            "--run-dir",
            str(run),
            "--seed",
            "42",
            *args,
        ],
        check=True,
        cwd=ROOT,
        env=env,
    )


def _geometry(obj):
    vertices = []
    faces = []
    with obj.open() as stream:
        for line in stream:
            if line.startswith("v "):
                vertices.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                faces.append(tuple(int(x.split("/")[0]) for x in line.split()[1:]))
    return np.asarray(vertices), np.asarray(faces)


def test_material_sensitivity(tmp_path, pytestconfig):
    source = pytestconfig.getoption("--run-dir")
    if source is None:
        pytest.skip("Supply --run-dir to drape and compare silk_chiffon and denim_14oz")
    source = source.resolve()
    source_body = source / "stage1"
    for mesh in ["body_apose.obj", "body_posed.obj"]:
        assert (source_body / "refined" / mesh).is_file(), (
            f"Missing Stage 1 refined {mesh}"
        )

    garment = pytestconfig.getoption("--garment")
    mask = pytestconfig.getoption("--garment-mask")
    base = tmp_path / "common"
    stage2 = base / "stage2"
    if (source / "stage2/pattern_spec.json").is_file():
        shutil.copytree(source / "stage2", stage2)
    else:
        if garment is None:
            pytest.fail(
                "This run contains only Stage 1. Supply --garment PATH to extract a shared T-shirt pattern"
            )
        flags = ["--garment", str(garment.resolve()), "--template", "t_shirt"]
        if mask is not None:
            flags.extend(["--garment-mask", str(mask.resolve())])
        _run("stage2", "stage2_garment.extract_pattern", base, *flags)
    pattern = (stage2 / "pattern_spec.json").read_bytes()
    results = []
    device = ["--device", pytestconfig.getoption("--device")]
    for fabric in ["silk_chiffon", "denim_14oz"]:
        run = tmp_path / fabric
        shutil.copytree(stage2, run / "stage2")
        (run / "stage1").symlink_to(source_body, target_is_directory=True)
        _run(
            "stage2", "stage2_garment.infer_material", run, "--override-fabric", fabric
        )
        _run("stage2", "stage2_garment.verify_gate2", run)
        _run("stage3", "stage3_drape.warp_sim", run, *device)
        _run("stage3", "stage3_drape.verify_gate3", run, *device)
        assert (run / "stage2/pattern_spec.json").read_bytes() == pattern
        metrics = json.loads((run / "stage3/metrics.json").read_text())
        assert metrics["interpenetration_rate"] <= 0.02
        vertices, faces = _geometry(run / "stage3/draped_garment.obj")
        results.append((vertices, faces, metrics["mean_dihedral_curvature"]))
    silk, denim = results
    np.testing.assert_array_equal(silk[1], denim[1])
    assert silk[0].shape == denim[0].shape
    rms = np.sqrt(np.mean(np.sum((silk[0] - denim[0]) ** 2, axis=1)))
    curvature_difference = abs(silk[2] - denim[2])
    print(
        json.dumps(
            {
                "silk_mean_dihedral_rad": silk[2],
                "denim_mean_dihedral_rad": denim[2],
                "absolute_curvature_difference_rad": curvature_difference,
                "vertex_rms_displacement_m": rms,
            }
        )
    )
    assert curvature_difference > 1e-4, (
        "Paired mean dihedral angles differ by <= 0.0001 rad"
    )
    assert rms > 0.001, "Paired vertices differ by <= 1 mm RMS"
