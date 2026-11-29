import json
import os
import sys
from pathlib import Path

from vton3d import orchestrator


def test_stage4_dispatch_and_report(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("VTON_STAGE3_PYTHON", sys.executable)
    raw = tmp_path / "stage1/raw"
    refined = tmp_path / "stage1/refined"
    for path in (raw, refined):
        path.mkdir(parents=True)
    (raw / "metrics.json").write_text('{"latency_sec": 4.0}')
    (refined / "metrics.json").write_text(
        '{"latency_sec": 1.0, "silhouette_iou_raw": 0.75, "silhouette_iou_refined": 0.8}'
    )
    calls = []

    def record(cmd, *, env, cwd, check):
        assert cwd == root and check
        assert (
            env["PYTHONNOUSERSITE"] == "1" and env["HF_HOME"] == os.environ["HF_HOME"]
        )
        calls.append(cmd)

    monkeypatch.setattr(orchestrator.subprocess, "run", record)
    monkeypatch.setattr(
        sys, "argv", ["vton", "--stages", "stage4", "--run-dir", str(tmp_path)]
    )
    orchestrator.main()
    assert [cmd[2].split(".")[-1] for cmd in calls] == [
        "export_assets",
        "verify_gate4",
    ]
    assert all(cmd[0] == sys.executable for cmd in calls)
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["stages"]["stage1"]["latency_sec"] == 5
    assert "+0.0500" in (tmp_path / "report.md").read_text()
