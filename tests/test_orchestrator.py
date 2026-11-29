import os
import sys
from pathlib import Path

from PIL import Image

from vton3d import orchestrator


def test_partial_stages_preserve_refinement_and_environment(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    run = tmp_path / "existing"
    refined = run / "stage1/refined"
    refined.mkdir(parents=True)
    for name in ["body_posed.obj", "body_apose.obj", "metrics.json"]:
        (refined / name).write_text(f"Existing Stage 1 artifact {name}")

    def snapshot():
        return {
            p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in refined.iterdir()
        }

    original = snapshot()
    garment = tmp_path / "garment.png"
    Image.new("RGB", (32, 32), (5, 80, 180)).save(garment)
    calls = []
    for stage in ("stage2", "stage3"):
        executable = tmp_path / stage
        executable.write_text("#!/bin/sh\nexit 1\n")
        executable.chmod(0o700)
        monkeypatch.setenv(f"VTON_{stage.upper()}_PYTHON", str(executable))
    monkeypatch.setenv("VTON_STAGE1_PYTHON", str(tmp_path / "missing-stage1"))
    monkeypatch.setenv("PYTHONNOUSERSITE", "1")
    monkeypatch.chdir(root)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "orchestrator",
            "--stages",
            "stage2,stage3",
            "--run-dir",
            str(run),
            "--seed",
            "91",
            "--garment",
            str(garment),
            "--template",
            "t_shirt",
            "--override-fabric",
            "cotton_jersey",
        ],
    )

    def record(command, *, env, check, **kwargs):
        assert check and env["PYTHONNOUSERSITE"] == "1"
        assert str(root / "src") in env["PYTHONPATH"].split(os.pathsep)
        assert command[command.index("--seed") + 1] == "91"
        assert Path(command[command.index("--run-dir") + 1]) == run
        module = command[command.index("-m") + 1]
        calls.append((module, Path(command[0])))

    monkeypatch.setattr(orchestrator.subprocess, "run", record)
    orchestrator.main()
    modules = [m for m, _ in calls]
    assert "vton3d.stage2_garment.extract_pattern" in modules
    assert "vton3d.stage2_garment.infer_material" in modules
    assert "vton3d.stage3_drape.warp_sim" in modules
    for module, executable in calls:
        stage = module.split(".")[1].split("_")[0]
        assert executable == tmp_path / stage
    assert snapshot() == original


def test_front_and_profile_inputs_and_runtime_arguments(tmp_path, monkeypatch):
    from vton3d.schemas import BodyInput

    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    run = tmp_path / "tryon"
    for stage in (1, 2):
        monkeypatch.setenv(f"VTON_STAGE{stage}_PYTHON", sys.executable)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "checkpoints"))
    front, profile = tmp_path / "front.jpg", tmp_path / "side.jpg"
    for path, color in ((front, "red"), (profile, "blue")):
        meta = Image.Exif()
        meta[41989] = 45
        Image.new("RGB", (12, 20), color).save(path, exif=meta)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "vton",
            "--stages",
            "stage1,stage2",
            "--run-dir",
            str(run),
            "--offline",
            "--person",
            str(front),
            "--person-profile",
            str(profile),
            "--depth-model",
            "apple/DepthPro2-B",
            "--garment",
            str(front),
            "--garment-back",
            str(profile),
            "--size",
            "L",
        ],
    )
    calls = {}

    def record(cmd, *, env, **options):
        assert env["PYTHONNOUSERSITE"] == env["HF_HUB_OFFLINE"] == "1"
        assert env["HF_HOME"] == os.environ["HF_HOME"]
        calls[cmd[2]] = cmd[3:]

    monkeypatch.setattr(orchestrator.subprocess, "run", record)
    orchestrator.main()
    directory = run / "stage1"
    inputs = BodyInput.model_validate_json((directory / "input.json").read_bytes())
    with Image.open(directory / inputs.profile) as saved:
        assert saved.getexif()[41989] == 45
        assert saved.getpixel((1, 1))[2] > 240
    cmd = calls["vton3d.stage1_body.refine_shape"]
    assert (
        "--offline" in cmd
        and cmd[cmd.index("--depth-model") + 1] == "apple/DepthPro2-B"
    )
    cmd = calls["vton3d.stage2_garment.extract_pattern"]
    assert cmd[cmd.index("--garment-back") + 1] == str(profile)
    assert cmd[cmd.index("--size") + 1] == "L"
