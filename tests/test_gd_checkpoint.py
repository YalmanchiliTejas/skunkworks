"""Resume a real optimizer update following an actual POSIX signal in a child trainer."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch


def _shards(scratch):
    root = scratch / "garment_diffusion" / "shards"
    torch.manual_seed(17)
    entries = {}
    for split in ("train", "val"):
        (root / split).mkdir(parents=True)
        path = f"{split}/shard-00000.pt"
        rows = []
        for i in range(6):
            x = torch.randn(2, 3, 22)
            x[..., -1] = 1
            x[1] = 0
            rows.append(
                {
                    "id": f"{split}-{i}",
                    "edge_tokens": x,
                    "stitch_pairs": torch.tensor([[0, 2]]),
                    "stitch_flips": torch.tensor([True]),
                    "clip": torch.randn(2, 4, 1024),
                    "panel_names": ["panel_0"],
                }
            )
        torch.save(rows, root / path)
        entries[split] = [
            {
                "file": path,
                "count": 6,
                "collared_top_indices": [0],
                "dress_indices": [1],
            }
        ]
    torch.save({"mean": torch.zeros(22), "std": torch.ones(22)}, root / "norm_stats.pt")
    (root / "manifest.json").write_text(
        json.dumps({"splits": entries, "max_panels": 2, "max_edges_per_panel": 3})
    )


def test_subprocess_usr1_mid_epoch_and_exact_resume(tmp_path):
    _shards(tmp_path)
    runner = """
import os, signal, sys, torch
from vton3d.garment_diffusion import train as t
torch.set_num_threads(1)
if os.environ.get("INTERRUPT") == "1":
    # Interrupt after a genuine optimizer update; the trainer must finish its EMA/scheduler boundary.
    def emit_signal(opt,args,kwargs):
        os.kill(os.getpid(), signal.SIGUSR1)
    from torch.optim.optimizer import register_optimizer_step_post_hook
    register_optimizer_step_post_hook(emit_signal)
if os.environ.get("INTERRUPT") == "2":
    original = t.overfit_metrics
    def interrupt_before_eval(*args, **kwargs):
        os.kill(os.getpid(), signal.SIGTERM)
        return original(*args, **kwargs)
    t.overfit_metrics = interrupt_before_eval
t.main()
"""
    env = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "HF_HUB_OFFLINE": "1",
        "SCRATCH": str(tmp_path),
        "GARMENT_DIFFUSION_ROOT": str(tmp_path / "garment_diffusion"),
        "HF_HOME": str(tmp_path / ".cache/huggingface"),
        "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
    }
    for key in ("GD_SIGNAL_READY_FILE", "INTERRUPT"):
        env.pop(key, None)
    base = [
        sys.executable,
        "-c",
        runner,
        "--epochs",
        "2",
        "--device",
        "cpu",
        "--dim",
        "16",
        "--batch-size",
        "2",
        "--microbatch-size",
        "1",
        "--eval-samples",
        "2",
        "--eval-every",
        "2",
        "--auto-resume",
    ]
    out = tmp_path / "garment_diffusion" / "checkpoints"

    def run(name, stop=False, extra=()):
        return subprocess.run(
            [*base, "--run-name", name, *extra],
            env={**env, "INTERRUPT": str(int(stop))},
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )

    result = run("interrupted", True)
    assert result.returncode == 99, (result.stdout, result.stderr)
    run_dir = out / "interrupted"
    assert not (run_dir / "training_complete.flag").exists()
    checkpoint = torch.load(run_dir / "latest.pt", weights_only=True)
    assert (checkpoint["step"], checkpoint["next_epoch"], checkpoint["next_batch"]) == (
        1,
        1,
        1,
    )
    assert checkpoint["epoch_totals"]["loss"] > 0
    assert {
        "optimizer",
        "ema",
        "scheduler",
        "scaler",
        "rng",
        "numpy_rng",
        "python_rng",
        "model",
        "best_metric",
    } <= checkpoint.keys()
    prefix = (run_dir / "metrics.jsonl").read_bytes()
    assert json.loads(prefix.splitlines()[-1])["event"] == "preempt_checkpoint_saved"
    incompatible = run("interrupted", extra=("--microbatch-size", "2"))
    assert (
        incompatible.returncode != 0
        and "original shard manifest" in incompatible.stderr
    )
    result = run("interrupted", 2)
    assert result.returncode == 99, (result.stdout, result.stderr)
    boundary = torch.load(run_dir / "latest.pt", weights_only=True)
    assert (boundary["step"], boundary["next_epoch"], boundary["next_batch"]) == (
        6,
        2,
        3,
    )
    assert not (run_dir / "training_complete.flag").exists()
    for name in ("interrupted", "reference"):
        result = run(name)
        assert result.returncode == 0, (result.stdout, result.stderr)
    assert (run_dir / "metrics.jsonl").read_bytes().startswith(prefix)
    assert (run_dir / "training_complete.flag").exists()
    a, b = [
        torch.load(out / name / "latest.pt", weights_only=True)
        for name in ("reference", "interrupted")
    ]
    assert a["step"] == b["step"] == 6
    assert a["scheduler"] == b["scheduler"]
    assert a["history"][0]["ema_decay"] == pytest.approx(4 / 13)
    for group in ("model", "ema"):
        for key in a[group]:
            assert torch.equal(a[group][key], b[group][key]), (group, key)
    for i, state in a["optimizer"]["state"].items():
        for key, value in state.items():
            torch.testing.assert_close(
                value, b["optimizer"]["state"][i][key], atol=0, rtol=0
            )
    assert torch.equal(a["rng"], b["rng"])
    assert [r["loss"] for r in a["history"]] == [r["loss"] for r in b["history"]]


def test_best_validation_tiebreak_uses_unrounded_scores():
    from vton3d.garment_diffusion.train import _improves

    assert _improves(1.0, 0.3, None, 0.0)
    assert _improves(1.0, 0.3, 1.0, 0.2)
    assert _improves(0.9999999, 0.0, 1.0, 1.0)
    assert not _improves(1.0000001, 1.0, 1.0, 0.0)
    assert not _improves(None, 1.0, None, 0.0)


def test_failed_checkpoint_write_preserves_previous_weights(tmp_path, monkeypatch):
    from vton3d.garment_diffusion.train import atomic_save

    allocated = tmp_path / "garment_diffusion" / "checkpoints" / "durability"
    allocated.mkdir(parents=True)
    destination = allocated / "latest.pt"
    atomic_save(destination, {"step": 7})

    def interrupt_write(state, file):
        file.write(b"partial checkpoint")
        raise OSError("simulated scratch failure")

    monkeypatch.setattr(torch, "save", interrupt_write)
    with pytest.raises(OSError, match="scratch failure"):
        atomic_save(destination, {"step": 8})
    assert torch.load(destination, weights_only=True) == {"step": 7}
    assert not destination.with_name("latest.pt.tmp").exists()


def test_rng_snapshot_restores_all_cpu_streams():
    import random

    import numpy as np

    from vton3d.garment_diffusion.train import _random_state, _restore_random_state

    device = torch.device("cpu")
    previous = _random_state(device)
    try:
        random.seed(974)
        np.random.seed(97)
        torch.manual_seed(623)
        random.gauss(0, 1)
        np.random.standard_normal()
        state = _random_state(device)
        expected = random.gauss(0, 1), np.random.standard_normal(), torch.rand(1)
        _restore_random_state(state, device)
        actual = random.gauss(0, 1), np.random.standard_normal(), torch.rand(1)
        assert expected[:2] == actual[:2]
        assert torch.equal(expected[2], actual[2])
    finally:
        _restore_random_state(previous, device)


def test_microbatch_gradients_equal_logical_batch_for_mixed_panel_sizes():
    from vton3d.garment_diffusion.train import (
        diffusion_losses,
        logical_loss_counts,
        seam_losses,
    )

    torch.manual_seed(31)
    clean = torch.randn(4, 3, 8, 5)
    active = (
        torch.arange(24)[None, :] < torch.tensor([24, 12, 3, 2])[:, None]
    ).reshape(4, 3, 8)
    clean[..., -1] = active
    truth = torch.zeros(4, 24, 24, dtype=torch.bool)
    rows = []
    for i, seams in enumerate((4, 4, 1, 0)):
        a = 2 * torch.arange(seams)
        truth[i, a, a + 1] = truth[i, a + 1, a] = True
        rows.append(
            {"edge_tokens": clean[i], "stitch_pairs": torch.stack((a, a + 1), dim=1)}
        )
    flip = truth.clone()
    counts = logical_loss_counts(rows)
    edge = torch.randn_like(clean, requires_grad=True)
    stitch = torch.randn(4, 24, 24, requires_grad=True)
    orientation = torch.randn_like(stitch, requires_grad=True)
    direct = sum(diffusion_losses(edge, clean, active)) + sum(
        seam_losses(stitch, orientation, active, truth, flip)
    )
    expected = torch.autograd.grad(direct, (edge, stitch, orientation))
    accumulated = 0.0
    for group in (slice(0, 1), slice(1, 3), slice(3, 4)):
        accumulated += sum(
            diffusion_losses(edge[group], clean[group], active[group], counts)
        )
        accumulated += sum(
            seam_losses(
                stitch[group],
                orientation[group],
                active[group],
                truth[group],
                flip[group],
                counts,
            )
        )
    gradients = torch.autograd.grad(accumulated, (edge, stitch, orientation))
    torch.testing.assert_close(direct, accumulated)
    for a, b in zip(expected, gradients, strict=True):
        torch.testing.assert_close(a, b)


def test_journal_recovers_only_uncommitted_tail(tmp_path):
    from vton3d.garment_diffusion.train import append_event, published_epochs

    run = tmp_path / "garment_diffusion" / "checkpoints" / "journal"
    run.mkdir(parents=True)
    path = run / "metrics.jsonl"
    append_event(path, {"event": "epoch", "epoch": 1})
    complete = path.read_bytes()
    with path.open("ab") as stream:
        stream.write(b'{"event":"epoch"')
    assert published_epochs(path) == {1}
    assert path.read_bytes() == complete


def test_shard_cursor_and_validation_membership(tmp_path):
    from vton3d.garment_diffusion.train import TrainingSet, select_validation_rows

    _shards(tmp_path)
    shards = tmp_path / "garment_diffusion" / "shards"
    manifest = json.loads((shards / "manifest.json").read_text())
    for split, entries in manifest["splits"].items():
        first = entries[0]
        rows = torch.load(shards / first["file"], weights_only=True)
        torch.save(rows[:3], shards / first["file"])
        second = f"{split}/shard-00001.pt"
        torch.save(rows[3:], shards / second)
        first["count"] = 3
        entries.append({**first, "file": second})
    (shards / "manifest.json").write_text(json.dumps(manifest))
    dataset = TrainingSet(shards, manifest["splits"]["train"], 0, 23)

    def batches(cursor):
        return [
            [row["id"] for row in batch] for batch in dataset.batches(2, 24, cursor)
        ]

    expected = batches(0)
    for cursor in range(4):
        assert batches(cursor) == expected[cursor:]
    selected = [r["id"] for r in select_validation_rows(shards, 4, 42)]
    assert len(set(selected)) == 4 and all(i.startswith("val-") for i in selected)
    assert selected == [r["id"] for r in select_validation_rows(shards, 4, 42)]
