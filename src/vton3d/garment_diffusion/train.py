"""Train the garment DiT on the official training split with an optional fixed overfit set."""

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import random
import signal
import time
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .diffusion import alpha_schedule, amp
from .metrics import overfit_metrics
from .model import GarmentDiT, ModelConfig
from .tokenizer import (
    FEATURE_DIM,
    X0_LIMIT,
    normalize_tokens,
    panel_permutation,
    x0_norm_stats,
)


def permute_panels(
    tokens, stitches, flips, panel_order="shuffle_active", generator=None
):
    """Reorder entire panel blocks and both axes of each flattened stitch matrix."""
    batch, _, n, dim = tokens.shape
    order = panel_permutation(tokens, panel_order, generator)
    tokens = tokens.gather(1, order[:, :, None, None].expand(-1, -1, n, dim))
    flat = (order[:, :, None] * n + torch.arange(n, device=tokens.device)).flatten(1)
    idx = torch.arange(batch, device=tokens.device)[:, None, None]
    return (
        tokens,
        stitches[idx, flat[:, :, None], flat[:, None]],
        flips[idx, flat[:, :, None], flat[:, None]],
    )


@dataclass(frozen=True)
class LossCounts:
    edge_weight: float
    eligible_pairs: int
    positive_pairs: int


def logical_loss_counts(rows):
    """Denominators before splitting the optimizer batch into device-sized chunks."""
    activity = torch.stack([row["edge_tokens"][..., -1] > 0.5 for row in rows])
    edge_counts = activity.flatten(1).sum(1)
    active = int(edge_counts.sum())
    return LossCounts(
        edge_weight=active + 0.2 * (activity.numel() - active),
        eligible_pairs=int((edge_counts * (edge_counts - 1) // 2).sum()),
        positive_pairs=sum(len(row["stitch_pairs"]) for row in rows),
    )


def diffusion_losses(predicted, clean, active, counts=None):
    """Supervise normalized x0 for every slot, including the zero-padding target."""
    weights = torch.where(active, 1.0, 0.2)
    squared = (predicted.float() - clean).square()
    denom = weights.sum() if counts is None else counts.edge_weight
    geometry = (squared[..., :-1].mean(-1) * weights).sum() / denom
    activity = (squared[..., -1] * weights).sum() / denom
    return geometry, activity


def seam_losses(stitch_logits, flip_logits, active, truth, flips, counts=None):
    edges = active.flatten(1)
    eligible = (edges[:, :, None] & edges[:, None, :]).triu(1)
    labels = truth[eligible].float()
    eligible_count = labels.numel() if counts is None else counts.eligible_pairs
    positives = (
        labels.sum() if counts is None else labels.new_tensor(counts.positive_pairs)
    )
    weight = ((eligible_count - positives) / positives.clamp_min(1)).clamp(20, 50)
    seam = F.binary_cross_entropy_with_logits(
        stitch_logits[eligible].float(), labels, pos_weight=weight, reduction="sum"
    ) / max(eligible_count, 1)
    sewn = eligible & truth
    flip = F.binary_cross_entropy_with_logits(
        flip_logits[sewn].float(), flips[sewn].float(), reduction="sum"
    ) / positives.clamp_min(1)
    return seam, flip


def training_loss(
    model,
    clean,
    clip,
    truth,
    flips,
    schedule,
    t_stitch=0,
    cond_dropout=0.1,
    back_dropout=0.15,
    counts=None,
):
    batch, device = len(clean), clean.device
    ts = torch.randint(len(schedule), (batch,), device=device)
    alpha = schedule[ts, None, None, None]
    noisy = alpha.sqrt() * clean + (1 - alpha).sqrt() * torch.randn_like(clean)
    if cond_dropout or back_dropout:
        uncond = torch.rand(batch, device=device) < cond_dropout
        drop_back = uncond | (torch.rand(batch, device=device) < back_dropout)
        context = model.condition(clip[:, 0], clip[:, 1], uncond, drop_back)
    else:
        context = model.condition(clip[:, 0], clip[:, 1])
    predicted, _ = model(noisy, ts, context)
    active = clean[..., -1] > 0.5
    geometry, occupancy = diffusion_losses(predicted, clean, active, counts)

    # Default to teacher-forced clean geometry. Optionally use detached low-noise
    # reconstructions for robustness; both paths use the same t=0 feature pass as DDIM.
    seam_input = clean
    if t_stitch:
        low = (ts > 0) & (ts <= t_stitch)
        seam_input = torch.where(
            low[:, None, None, None],
            predicted.detach().float().clamp(-X0_LIMIT, X0_LIMIT),
            clean,
        )
    _, clean_hidden = model(seam_input, torch.zeros_like(ts), context)
    seam, flip = seam_losses(
        *model.affinities(clean_hidden), active, truth, flips, counts
    )
    parts = {"geometry": geometry, "activity": occupancy, "seam": seam, "flip": flip}
    return sum(parts.values()), {key: value.detach() for key, value in parts.items()}


def ema_decay(step, target=0.999):
    return min(target, (1 + step) / (10 + step))


def lr_multiplier(step, total_steps, warmup_steps, decay_start):
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = max(0, step - decay_start) / max(1, total_steps - 1 - decay_start)
    return (1 + math.cos(math.pi * min(1, progress))) / 2


class TrainingSet:
    """Read one mmap-backed shard at a time. Keep only the small overfit set resident."""

    def __init__(self, shards, entries, overfit_n, seed):
        self.shards = shards
        self.entries = entries
        self.fixed = []
        self.count = sum(e["count"] for e in entries)
        if self.count < 1:
            raise ValueError("No garments in official training split")
        if overfit_n:
            rng = random.Random(seed)
            if not 2 <= overfit_n <= self.count:
                raise ValueError(f"--overfit-n must be between 2 and {self.count}")
            candidates = [
                (s, i) for s, e in enumerate(entries) for i in range(e["count"])
            ]
            rng.shuffle(candidates)
            chosen = []
            for field in ("collared_top_indices", "dress_indices"):
                eligible = {(s, i) for s, e in enumerate(entries) for i in e[field]}
                pick = next(
                    (c for c in candidates if c in eligible and c not in chosen), None
                )
                if pick is None:
                    raise ValueError(
                        f"The training shards need distinct collared top and dress examples ({field})"
                    )
                chosen.append(pick)
            stratified = set(chosen)
            chosen.extend(c for c in candidates if c not in stratified)
            current = -1
            for s, i in sorted(chosen[:overfit_n]):
                if s != current:
                    rows = self.load(s)
                    current = s
                self.fixed.append(rows[i])
            self.count = len(self.fixed)

    def load(self, shard):
        e = self.entries[shard]
        path = (self.shards / e["file"]).resolve()
        if not path.is_relative_to(self.shards):
            raise ValueError(f"Invalid shard path {path}")
        rows = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        if len(rows) != e["count"]:
            raise ValueError(f"Count mismatch in {path}")
        return rows

    def batches(self, size, seed, start_batch=0):
        rng = random.Random(seed)
        if self.fixed:
            rows = rng.sample(self.fixed, len(self.fixed))
            for i in range(start_batch * size, len(rows), size):
                yield rows[i : i + size]
            return
        skip = start_batch * size
        pending = []
        for shard in rng.sample(range(len(self.entries)), len(self.entries)):
            count = self.entries[shard]["count"]
            indices = rng.sample(range(count), count)
            if skip >= count:
                skip -= count
                continue
            rows = self.load(shard)
            for i in indices[skip:]:
                pending.append(rows[i])
                if len(pending) == size:
                    yield pending
                    pending = []
            skip = 0
        if pending:
            yield pending


def select_validation_rows(shards, count, seed):
    """Sample distinct rows uniformly from the official validation split, once per run."""
    entries = json.loads((shards / "manifest.json").read_text())["splits"]["val"]
    if not entries:
        raise ValueError("Validation split is empty")
    for entry in entries:
        if not (shards / entry["file"]).resolve().is_relative_to(shards / "val"):
            raise ValueError(
                f"Validation shard outside official split: {entry['file']}"
            )
    dataset = TrainingSet(shards, entries, 0, seed)
    indices = sorted(
        random.Random(seed).sample(range(dataset.count), min(count, dataset.count))
    )
    rows = []
    offset = cursor = 0
    for shard, entry in enumerate(entries):
        end = offset + entry["count"]
        if cursor < len(indices) and indices[cursor] < end:
            contents = dataset.load(shard)
            while cursor < len(indices) and indices[cursor] < end:
                rows.append(contents[indices[cursor] - offset])
                cursor += 1
        offset = end
    return rows


def prepare_batch(rows, stats, device, panel_order="shuffle_active", generator=None):
    x = torch.stack([r["edge_tokens"] for r in rows]).to(device)
    length = x.shape[1] * x.shape[2]
    truth = torch.zeros(len(rows), length, length, dtype=torch.bool)
    flips = torch.zeros_like(truth)
    for i, r in enumerate(rows):
        a, b = r["stitch_pairs"].long().T
        truth[i, a, b] = truth[i, b, a] = True
        flips[i, a, b] = flips[i, b, a] = r["stitch_flips"]
    x, truth, flips = permute_panels(
        x, truth.to(device), flips.to(device), panel_order, generator
    )
    x = normalize_tokens(x, stats)
    return x, torch.stack([r["clip"] for r in rows]).to(device), truth, flips


def _fsync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def _atomic_file(path, mode):
    # The run lock serializes writers; a stale .tmp after power loss is safe to replace.
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open(mode) as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_save(path, state):
    with _atomic_file(path, "wb") as stream:
        torch.save(state, stream)


def append_event(path, record):
    line = json.dumps(record, allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line)
        stream.flush()
        os.fsync(stream.fileno())
    _fsync_directory(path.parent)


def published_epochs(journal):
    """Retain every committed JSONL record; discard only an unterminated crash fragment."""
    epochs = set()
    if journal.exists():
        with journal.open("r+b") as stream:
            while True:
                start = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if not line.endswith(b"\n"):
                    stream.truncate(start)
                    stream.flush()
                    os.fsync(stream.fileno())
                    break
                event = json.loads(line)
                if event.get("event") == "epoch":
                    epochs.add(event["epoch"])
    return epochs


def write_metrics(out, history):
    """Compatibility snapshots for prior consumers. The JSONL journal is append-only."""
    with _atomic_file(out / "metrics.json", "w") as file:
        json.dump(history, file, indent=2, allow_nan=False)
    with _atomic_file(out / "metrics.csv", "w") as file:
        cols = dict.fromkeys(k for row in history for k in row)
        writer = csv.DictWriter(file, fieldnames=cols)
        writer.writeheader()
        for row in history:
            writer.writerow(
                {k: json.dumps(v) if isinstance(v, dict) else v for k, v in row.items()}
            )


class _StopRequest:
    def __init__(self):
        self.signum = None

    def handle(self, signum, frame):
        self.signum = signum


@contextmanager
def _signals(out):
    stop = _StopRequest()
    previous = {
        sig: signal.signal(sig, stop.handle) for sig in (signal.SIGUSR1, signal.SIGTERM)
    }
    try:
        ready = os.environ.get("GD_SIGNAL_READY_FILE")
        if ready:
            marker = Path(ready).resolve()
            if marker.parent != out.resolve():
                raise ValueError(
                    "GD_SIGNAL_READY_FILE must be inside the current checkpoint run"
                )
            marker.touch()
        yield stop
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def _random_state(device):
    algorithm, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "python_rng": random.getstate(),
        # Save NumPy's uint32 array as a CPU tensor to support safe weights_only loading.
        "numpy_rng": (
            algorithm,
            torch.from_numpy(keys.astype(np.int64)),
            pos,
            has_gauss,
            cached,
        ),
    }


def _restore_random_state(state, device):
    torch.set_rng_state(state["rng"])
    if state["cuda_rng"] is not None and device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda_rng"], device)
    if "python_rng" in state:  # old x0 checkpoints only included torch RNG.
        random.setstate(state["python_rng"])
        algorithm, keys, pos, has_gauss, cached = state["numpy_rng"]
        np.random.set_state(
            (algorithm, keys.numpy().astype(np.uint32), pos, has_gauss, cached)
        )


def _improves(vertex, topology, best_vertex, best_topology):
    return (
        vertex is not None
        and math.isfinite(vertex)
        and (best_vertex is None or (vertex, -topology) < (best_vertex, -best_topology))
    )


def train(args, root_path, out):
    with _signals(out) as stop:
        _run(args, root_path, out, stop)


def _run(args, root_path, out, stop):
    shards = (root_path / "shards").resolve(strict=True)
    if not shards.is_relative_to(root_path):
        raise ValueError("Shards must resolve inside GARMENT_DIFFUSION_ROOT")
    manifest_raw = (shards / "manifest.json").read_bytes()
    manifest = json.loads(manifest_raw)
    digest = hashlib.sha256(manifest_raw).hexdigest()
    stats = x0_norm_stats(
        torch.load(shards / "norm_stats.pt", weights_only=True, map_location="cpu")
    )
    dataset = TrainingSet(
        shards, manifest["splits"]["train"], args.overfit_n, args.seed
    )
    full = not args.overfit_n
    val_rows = (
        select_validation_rows(shards, args.eval_samples, args.seed) if full else []
    )
    validation_ids = [row["id"] for row in val_rows]
    if full and not val_rows:
        raise ValueError(
            "Full training requires garments in the official validation split"
        )
    cfg = ModelConfig(
        manifest["max_panels"],
        manifest["max_edges_per_panel"],
        FEATURE_DIM,
        dim=args.dim,
    )
    last = out / "latest.pt"
    complete = out / "training_complete.flag"
    if complete.exists() and not last.is_file():
        raise ValueError("Completion flag exists without a final latest.pt")
    resume = args.resume or (args.auto_resume and last.exists())
    if last.exists() != resume:
        raise ValueError(
            f"{last}: use --auto-resume for an existing run or choose a fresh --run-name"
        )
    if args.device == "cuda" and (
        not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError(
            "Training requires a CUDA GPU with bfloat16 support. Use --device cpu for debugging."
        )
    device = torch.device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed % (1 << 32))
    torch.manual_seed(args.seed)
    model = GarmentDiT(cfg).to(device)
    ema = deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    # bf16 AMP does not require dynamic loss scaling. Include its state in every checkpoint.
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    batches = math.ceil(dataset.count / args.batch_size)
    total_steps = batches * args.epochs
    warmup = min(args.warmup_steps, total_steps)
    decay_start = max(warmup, total_steps // 2 if not full else 0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_multiplier(step, total_steps, warmup, decay_start)
    )
    stats_device = {k: stats[k].to(device) for k in ("mean", "std")}
    schedule = alpha_schedule(cfg.timesteps, device)
    every = args.eval_every if full else args.sample_every
    microbatch = min(args.microbatch_size, args.batch_size)

    run_config = {
        k: getattr(args, k)
        for k in (
            "overfit_n",
            "batch_size",
            "seed",
            "lr",
            "warmup_steps",
            "t_stitch",
            "panel_order",
            "cond_dropout",
            "back_dropout",
            "epochs",
        )
    }
    run_config.update(
        microbatch_size=microbatch, eval_every=every, eval_samples=args.eval_samples
    )
    best_vertex, best_topology = None, 0.0
    history, totals = [], {}
    epoch, next_batch, step = 1, 0, 0
    elapsed = 0.0
    lr = optimizer.param_groups[0]["lr"]
    if resume:
        ck = torch.load(last, weights_only=True, map_location="cpu", mmap=True)
        if ck.get("prediction_type", "epsilon") != "x0":
            raise ValueError(
                "Start a fresh x0 run. Epsilon checkpoints cannot resume x0 training."
            )
        if "validation_ids" in ck and ck["validation_ids"] != validation_ids:
            raise ValueError("Resume requires the same fixed validation garment IDs")
        old_config = ck["run_config"]
        if "microbatch_size" not in old_config and microbatch != args.batch_size:
            raise ValueError(
                f"Legacy checkpoint used native batches; resume with --microbatch-size {args.batch_size}"
            )
        comparable = {k: run_config[k] for k in old_config if k in run_config}
        if (
            ck["manifest_sha256"] != digest
            or ck["model_config"] != asdict(cfg)
            or old_config != comparable
            or any(not torch.equal(ck["norm_stats"][k], stats[k]) for k in stats)
        ):
            raise ValueError(
                "Resume requires the original shard manifest, normalization and training configuration"
            )
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck.get("scaler", {}))
        history = ck["history"]
        epoch = ck.get("next_epoch", ck["epoch"] + 1)
        if complete.exists() and epoch <= args.epochs:
            raise ValueError(
                "Completion flag disagrees with unfinished checkpoint cursor"
            )
        next_batch = ck.get("next_batch", 0)
        step = ck.get("step", (epoch - 1) * batches + next_batch)
        if step != (epoch - 1) * batches + next_batch or not 0 <= next_batch <= batches:
            raise ValueError("Inconsistent checkpoint epoch and optimizer step cursor")
        totals = {k: v.to(device) for k, v in ck.get("epoch_totals", {}).items()}
        elapsed = ck.get("epoch_elapsed_sec", 0.0)
        lr = ck.get("last_lr", optimizer.param_groups[0]["lr"])
        best_vertex, best_topology = ck.get("best_metric"), ck.get("best_topology", 0.0)
        _restore_random_state(ck, device)
        del ck
    else:
        id_file = "validation_ids.json" if full else "overfit_ids.json"
        identifiers = validation_ids if full else [row["id"] for row in dataset.fixed]
        with _atomic_file(out / id_file, "w") as file:
            json.dump(identifiers, file, indent=2)

    journal = out / "metrics.jsonl"
    published = published_epochs(journal)
    print(
        f"{'Resuming' if resume else 'Starting'} {args.run_name}: epoch {epoch}, "
        f"next batch {next_batch}, step {step}/{total_steps}, "
        f"{dataset.count} training garments, batch {args.batch_size}, microbatch {microbatch}",
        flush=True,
    )

    def publish(report):
        if report["epoch"] not in published:
            append_event(journal, {"event": "epoch", **report})
            published.add(report["epoch"])

    for report in history:
        publish(report)

    started = time.monotonic()

    def save(path, last_epoch):
        atomic_save(
            path,
            {
                "prediction_type": "x0",
                "model_config": asdict(cfg),
                "run_config": run_config,
                "model": model.state_dict(),
                "ema": ema.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": last_epoch,
                "step": step,
                "next_epoch": epoch,
                "next_batch": next_batch,
                "epoch_totals": {k: v.detach().cpu() for k, v in totals.items()},
                "epoch_elapsed_sec": elapsed + (time.monotonic() - started)
                if next_batch
                else 0.0,
                "last_lr": lr,
                "best_metric": best_vertex,
                "best_topology": best_topology,
                "norm_stats": stats,
                "manifest_sha256": digest,
                "validation_ids": validation_ids,
                "history": history,
                **_random_state(device),
            },
        )

    def preempt_if_requested():
        if stop.signum is not None:
            saved_epoch = epoch if next_batch else epoch - 1
            save(last, saved_epoch)
            append_event(
                journal,
                {
                    "event": "preempt_checkpoint_saved",
                    "epoch": epoch,
                    "step": step,
                    "next_batch": next_batch,
                    "signal": signal.Signals(stop.signum).name,
                },
            )
            print(
                f"Saved {last} at optimizer step {step} (epoch {epoch}, next batch {next_batch})",
                flush=True,
            )
            raise SystemExit(99)

    while epoch <= args.epochs:
        preempt_if_requested()
        for rows in dataset.batches(
            args.batch_size, args.seed + epoch, start_batch=next_batch
        ):
            preempt_if_requested()
            optimizer.zero_grad(set_to_none=True)
            counts = logical_loss_counts(rows) if len(rows) > microbatch else None
            for j in range(0, len(rows), microbatch):
                chunk = rows[j : j + microbatch]
                clean, clip, stitches, flips = prepare_batch(
                    chunk, stats_device, device, args.panel_order
                )
                with amp(device):
                    loss, parts = training_loss(
                        model,
                        clean,
                        clip,
                        stitches,
                        flips,
                        schedule,
                        args.t_stitch,
                        args.cond_dropout,
                        args.back_dropout,
                        counts,
                    )
                scaler.scale(loss).backward()
                for key, val in {"loss": loss.detach(), **parts}.items():
                    totals[key] = totals.get(key, 0.0) + len(rows) * val
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            lr = optimizer.param_groups[0]["lr"]
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            next_batch += 1
            with torch.no_grad():
                torch._foreach_lerp_(
                    list(ema.parameters()),
                    list(model.parameters()),
                    1 - ema_decay(step),
                )
            preempt_if_requested()
        if next_batch != batches:
            raise RuntimeError(
                "Training shard iterator ended before its declared garment count"
            )
        report = {k: float(v) / dataset.count for k, v in totals.items()}
        report.update(
            epoch=epoch,
            step=step,
            lr=lr,
            garments=dataset.count,
            ema_decay=ema_decay(step),
            prediction_type="x0",
        )
        improved = False
        if epoch % every == 0 or epoch == args.epochs:
            preempt_if_requested()
            rows = (
                val_rows
                if full
                else (
                    dataset.fixed
                    if epoch == args.epochs
                    else dataset.fixed[: args.eval_samples]
                )
            )
            metrics = overfit_metrics(
                ema,
                rows,
                stats,
                out,
                epoch,
                microbatch,
                args.seed,
                args.panel_order,
                check_stop=preempt_if_requested,
            )
            preempt_if_requested()
            report["eval_weights"] = "ema"
            if full:
                report.update({f"val_{k}": v for k, v in metrics.items()})
                vertex, topology = (
                    metrics["vertex_l2_cm"],
                    metrics["warp_topology_valid_rate"],
                )
                if _improves(vertex, topology, best_vertex, best_topology):
                    best_vertex, best_topology, improved = vertex, topology, True
            else:
                report.update(metrics)
        report["latency_sec"] = elapsed + time.monotonic() - started
        history.append(report)
        finished = epoch
        epoch, next_batch, totals, elapsed = epoch + 1, 0, {}, 0.0
        if improved:
            save(out / "best.pt", finished)
        if improved or not full or finished % 10 == 0 or finished == args.epochs:
            save(last, finished)
        publish(report)
        write_metrics(out, history)
        print(json.dumps(report, allow_nan=False), flush=True)
        started = time.monotonic()
        preempt_if_requested()
    preempt_if_requested()
    # Also repair a missing marker after a crash between final latest.pt and marker publication.
    write_metrics(out, history)
    with _atomic_file(complete, "w") as file:
        json.dump({"epoch": args.epochs, "step": step}, file)
        file.write("\n")


def parse_args(argv=None):

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overfit-n", type=int, default=0)
    parser.add_argument("--run-name")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Require an existing latest.pt and resume it",
    )
    parser.add_argument(
        "--auto-resume", action="store_true", help="Resume latest.pt if present"
    )
    parser.add_argument("--epochs", type=int)
    parser.add_argument(
        "--panel-order",
        choices=("shuffle_active", "spatial_sort"),
        default="spatial_sort",
    )
    parser.add_argument(
        "--eval-samples",
        type=int,
        help="Fixed validation samples (32 pilot, 16 intermediate overfit).",
    )
    parser.add_argument("--eval-every", "--sample-every", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument(
        "--microbatch-size",
        type=int,
        default=8,
        help="Garments per forward pass within an optimizer batch",
    )
    parser.add_argument(
        "--dim",
        type=int,
        default=512,
        help="Hidden width (512 pilot, 768 larger model)",
    )
    parser.add_argument(
        "--t-stitch",
        type=int,
        default=0,
        help="Use predicted x0 for seam training up to this noise step (default: clean ground truth).",
    )
    parser.add_argument("--lr", type=float)
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args(argv)
    overfit = bool(args.overfit_n)
    if args.batch_size is None:
        args.batch_size = 8 if overfit else 64
    if args.eval_samples is None:
        args.eval_samples = 16 if overfit else 32
    if args.eval_every is None:
        args.eval_every = 10 if overfit else 20
    args.sample_every = args.eval_every
    if args.epochs is None:
        args.epochs = 600 if overfit else 350
    if args.lr is None:
        args.lr = 3e-4 if overfit else 2e-4
    if args.warmup_steps is None:
        args.warmup_steps = 50 if overfit else 1000
    args.cond_dropout = 0.0 if overfit else 0.1
    args.back_dropout = 0.0 if overfit else 0.15
    if (
        min(
            args.epochs,
            args.sample_every,
            args.batch_size,
            args.eval_samples,
            args.microbatch_size,
        )
        <= 0
        or args.overfit_n < 0
        or args.warmup_steps < 0
        or not 0 <= args.t_stitch < 1000
        or not math.isfinite(args.lr)
        or not args.lr > 0
    ):
        parser.error("Invalid count, learning rate or diffusion timestep")
    name = args.run_name or (
        f"overfit-{args.overfit_n}-x0" if args.overfit_n else "pilot-full"
    )
    if Path(name).name != name or name in {".", "..", ""}:
        parser.error("--run-name must be a single directory name")
    args.run_name = name
    return args


def main():
    from .storage import root

    args = parse_args()
    base = root().resolve()
    out = (base / "checkpoints" / args.run_name).resolve()
    if not out.is_relative_to(base):
        raise ValueError("Checkpoint output must stay in GARMENT_DIFFUSION_ROOT")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args, base, out)


if __name__ == "__main__":
    main()
