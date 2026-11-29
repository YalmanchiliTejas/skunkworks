"""Aggregate recorded stage results and render a Markdown summary from report.json."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from vton3d.schemas import PipelineReport


def _publish(path, content):
    with NamedTemporaryFile(
        "w", dir=path.parent, delete=False, encoding="utf-8"
    ) as stream:
        stream.write(content)
    Path(stream.name).replace(path)


def _number(value, fmt=".3f"):
    return "—" if value is None else format(value, fmt)


def render_markdown(report):
    rows = [
        "| Stage | Latency (s) | Silhouette IoU Δ | Cloth vertices inside (%) | Silk–denim mean dihedral Δ (rad) |",
        "|---|---:|---:|---:|---:|",
    ]
    for stage, metrics in report.stages.items():
        delta = metrics.get("silhouette_iou_delta")
        rate = metrics.get("interpenetration_rate")
        rows.append(
            f"| {stage} | {_number(metrics.get('latency_sec'))} | {_number(delta, '+.4f')} | {_number(100 * rate if rate is not None else None)} | — |"
        )
    if report.material_ablation is not None:
        delta = report.material_ablation.absolute_curvature_difference_rad
        rows.append(f"| Material ablation | — | — | — | {_number(delta, '.6f')} |")
    return "\n".join(rows) + "\n"


def write_report(run_dir):
    run_dir = Path(run_dir)
    stages = {}
    for stage, rel in [
        ("stage1", "stage1/refined/metrics.json"),
        ("stage2", "stage2/metrics.json"),
        ("stage3", "stage3/metrics.json"),
        ("stage4", "stage4/metrics.json"),
    ]:
        path = run_dir / rel
        if path.exists():
            metrics = json.loads(path.read_text())
            if stage == "stage1":
                raw = run_dir / "stage1/raw/metrics.json"
                metrics = {
                    "refined": metrics,
                    "latency_sec": metrics["latency_sec"],
                    "silhouette_iou_delta": metrics["silhouette_iou_refined"]
                    - metrics["silhouette_iou_raw"],
                }
                if raw.exists():
                    metrics["raw"] = json.loads(raw.read_text())
                    metrics["latency_sec"] += metrics["raw"]["latency_sec"]
                else:
                    metrics["latency_sec"] = None
            stages[stage] = metrics
    ablation = run_dir / "eval/material_ablation.json"
    report = PipelineReport(
        run_id=run_dir.name,
        stages=stages,
        material_ablation=json.loads(ablation.read_text())
        if ablation.exists()
        else None,
    )
    path = run_dir / "report.json"
    _publish(path, report.model_dump_json(indent=2) + "\n")
    _publish(
        run_dir / "report.md",
        render_markdown(PipelineReport.model_validate_json(path.read_text())),
    )
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", required=True, type=Path)
    args = cli.parse_args()
    print(render_markdown(write_report(args.run_dir)), end="")


if __name__ == "__main__":
    main()
