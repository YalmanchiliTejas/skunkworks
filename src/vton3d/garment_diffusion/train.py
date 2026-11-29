"""Train the garment DiT on the official training split with an optional fixed overfit set."""

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import random
import time
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial import QhullError
from torch.nn import functional as F

from .diffusion import alpha_schedule, amp, decode_prediction, sample_tokens
from .model import GarmentDiT, ModelConfig


def permute_panels(tokens, stitches, flips):
    """Permute complete panel blocks and both axes of each flattened stitch matrix."""
    batch, m, n, dim = tokens.shape
    valid = tokens[..., -1].bool().any(-1)
    slots = torch.arange(m, device=tokens.device)
    priorities = torch.where(
        valid, torch.rand(batch, m, device=tokens.device), slots + 2.0
    )
    order = priorities.argsort(1)
    tokens = tokens.gather(1, order[:, :, None, None].expand(-1, -1, n, dim))
    flat = (order[:, :, None] * n + torch.arange(n, device=tokens.device)).flatten(1)
    idx = torch.arange(batch, device=tokens.device)[:, None, None]
    return (
        tokens,
        stitches[idx, flat[:, :, None], flat[:, None]],
        flips[idx, flat[:, :, None], flat[:, None]],
    )


def training_loss(model, clean, clip, truth, flips, schedule, t_stitch):
    batch = len(clean)
    dev = clean.device
    valid = clean[..., -1].bool()
    ts = torch.randint(len(schedule), (batch,), device=dev)
    # Stratify low noise to give the seam heads supervision even with small batches.
    if batch > 1:
        ts[0] = torch.randint(t_stitch + 1, (), device=dev)
    a = schedule[ts]
    alpha = a[:, None, None, None]
    noise = torch.randn_like(clean)
    noisy = alpha.sqrt() * clean + (1 - alpha).sqrt() * noise
    # Full conditioning dropout learns the baseline for CFG. Independently drop 15%
    # of available back views on conditional examples for front-only inference.
    uncond = torch.rand(batch, device=dev) < 0.10
    back_missing = uncond | (torch.rand(batch, device=dev) < 0.15)
    context = model.condition(clip[:, 0], clip[:, 1], uncond, back_missing)
    eps, hidden = model(noisy, ts, context, a)
    sq = (eps.float() - noise).square()
    weights = valid.float() + (~valid).float() * 0.03
    geometry = (sq[..., :-1].mean(-1) * weights).sum() / weights.sum().clamp_min(1)
    activity = sq[..., -1]
    active_loss = (activity * valid).sum() / valid.sum().clamp_min(1)
    inactive_loss = (activity * ~valid).sum() / (~valid).sum().clamp_min(1)
    occupancy = (active_loss + inactive_loss) / (1 + (~valid).any())
    low = ts <= t_stitch
    s, f = model.affinities(hidden[low])
    s, f = s.float(), f.float()
    active = valid[low].flatten(1)
    allowed = (active[:, :, None] & active[:, None, :]).triu(1)
    positive = truth[low] & allowed
    negative = ~truth[low] & allowed
    # Balanced focal means keep O(L^2) free-edge pairs from drowning out the seams.
    pos_loss = F.softplus(-s) * torch.sigmoid(-s).square()
    neg_loss = F.softplus(s) * torch.sigmoid(s).square()
    seam = (pos_loss * positive).sum() / positive.sum().clamp_min(1)
    seam = seam + (neg_loss * negative).sum() / negative.sum().clamp_min(1)
    flip_bce = F.binary_cross_entropy_with_logits(
        f, flips[low].float(), reduction="none"
    )
    orientation = (flip_bce * positive).sum() / positive.sum().clamp_min(1)
    parts = {
        "geometry": geometry,
        "activity": occupancy,
        "seam": seam,
        "flip": orientation,
    }
    return sum(parts.values()), {key: value.detach() for key, value in parts.items()}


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

    def batches(self, size, seed):
        rng = random.Random(seed)
        if self.fixed:
            rows = rng.sample(self.fixed, len(self.fixed))
            for i in range(0, len(rows), size):
                yield rows[i : i + size]
            return
        pending = []
        for shard in rng.sample(range(len(self.entries)), len(self.entries)):
            rows = self.load(shard)
            for i in rng.sample(range(len(rows)), len(rows)):
                pending.append(rows[i])
                if len(pending) == size:
                    yield pending
                    pending = []
        if pending:
            yield pending


def prepare_batch(rows, stats, device):
    x = torch.stack([r["edge_tokens"] for r in rows]).to(device)
    valid = x[..., -1] > 0.5
    x = ((x - stats["mean"]) / stats["std"]) * valid[..., None]
    length = x.shape[1] * x.shape[2]
    truth = torch.zeros(len(rows), length, length, dtype=torch.bool)
    flips = torch.zeros_like(truth)
    for i, r in enumerate(rows):
        a, b = r["stitch_pairs"].long().T
        truth[i, a, b] = truth[i, b, a] = True
        flips[i, a, b] = flips[i, b, a] = r["stitch_flips"]
    x, truth, flips = permute_panels(x, truth.to(device), flips.to(device))
    return x, torch.stack([r["clip"] for r in rows]).to(device), truth, flips


def match_panels(target, prediction):
    """Match panels independently of slot identities; compare vertices in edge order."""
    nt = target[..., -1].bool().sum(-1).tolist()
    npred = prediction[..., -1].bool().sum(-1).tolist()
    nt, npred = [n for n in nt if n], [n for n in npred if n]
    cost = np.empty((len(nt), len(npred)))
    distances = {}
    for i, n in enumerate(nt):
        for j, k in enumerate(npred):
            m = min(n, k)
            # Translation disambiguates e.g. front/back panels sharing a 2D contour.
            xy = np.linalg.norm(target[i, :m, :2] - prediction[j, :m, :2], axis=1)
            placement = np.linalg.norm(target[i, 0, 12:15] - prediction[j, 0, 12:15])
            cost[i, j] = xy.mean() + placement + 0.10 * abs(n - k)
            distances[i, j] = xy
    pairs = list(zip(*linear_sum_assignment(cost)))
    count_ok = len(nt) == len(npred)
    edges_ok = count_ok and all(nt[i] == npred[j] for i, j in pairs)
    matched = np.concatenate([distances[p] for p in pairs]) if pairs else np.empty(0)
    return count_ok, edges_ok, matched, {j: i for i, j in pairs}


@torch.inference_mode()
def overfit_metrics(model, rows, stats, out, epoch, batch_size, seed):
    from .stage2_adapter import validate_topology
    from .tokenizer import tokenize_spec

    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    result = Counter()
    failure_counts = Counter()
    directory = out / "samples" / f"epoch-{epoch:05d}"
    directory.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        clip = torch.stack([r["clip"] for r in batch]).to(device)
        tensors = sample_tokens(
            model,
            stats,
            clip[:, 0],
            clip[:, 1],
            steps=50,
            cfg_scale=1.0,
            generator=generator,
        )
        for k, (row, args) in enumerate(zip(batch, zip(*tensors))):
            expected = set(
                map(tuple, row["stitch_pairs"].long().sort(dim=1).values.tolist())
            )
            result["truth_pairs"] += len(expected)
            error = None
            try:
                spec = decode_prediction(*args)
                (directory / f"{start + k:04d}_specification.json").write_text(
                    json.dumps(spec)
                )
                target = row["edge_tokens"]
                m, n = target.shape[:2]
                enc = tokenize_spec(spec, m, n)
                panel_ok, edge_ok, distances, mapping = match_panels(
                    target, enc["edge_tokens"]
                )
                result.update(
                    panel_ok=int(panel_ok),
                    edge_ok=int(edge_ok),
                    distance_cm=float(distances.sum()) * 100,
                    vertices=len(distances),
                )
                predicted = enc["stitches"].triu(1).nonzero().tolist()
                result["pred_pairs"] += len(predicted)
                for a, b in predicted:
                    if a // n in mapping and b // n in mapping:
                        mapped = tuple(
                            sorted(
                                (
                                    mapping[a // n] * n + a % n,
                                    mapping[b // n] * n + b % n,
                                )
                            )
                        )
                        result["tp"] += mapped in expected
                validate_topology(spec)
                result["warp_ok"] += 1
            except (
                ValueError,
                IndexError,
                ArithmeticError,
                QhullError,
                np.linalg.LinAlgError,
            ) as exc:
                error = f"{type(exc).__name__}: {exc}"
                failure_counts[error.splitlines()[0][:160]] += 1
            if error:
                (directory / f"{start + k:04d}_error.json").write_text(
                    json.dumps({"id": row["id"], "error": error})
                )
    total = len(rows)
    denom = result["truth_pairs"] + result["pred_pairs"]
    return {
        "panel_count_acc": result["panel_ok"] / total,
        "edge_count_acc": result["edge_ok"] / total,
        "vertex_l2_cm": result["distance_cm"] / result["vertices"]
        if result["vertices"]
        else None,
        "vertex_pairs_evaluated": result["vertices"],
        "stitch_f1": 2 * result["tp"] / denom if denom else None,
        "warp_topology_valid_rate": result["warp_ok"] / total,
        "sampled_garments": total,
        "sample_failures": dict(failure_counts),
    }


def atomic_save(path, state):
    temporary = path.with_suffix(".partial")
    torch.save(state, temporary)
    os.replace(temporary, path)


def write_metrics(out, history):
    path = out / "metrics.json"
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(history, indent=2, allow_nan=False))
    os.replace(temporary, path)
    path = out / "metrics.csv"
    cols = dict.fromkeys(k for row in history for k in row)
    with temporary.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=cols)
        writer.writeheader()
        for row in history:
            writer.writerow(
                {k: json.dumps(v) if isinstance(v, dict) else v for k, v in row.items()}
            )
    os.replace(temporary, path)


def train(args, root_path, out):
    shards = (root_path / "shards").resolve(strict=True)
    if not shards.is_relative_to(root_path):
        raise ValueError("Shards must resolve inside GARMENT_DIFFUSION_ROOT")
    manifest_raw = (shards / "manifest.json").read_bytes()
    manifest = json.loads(manifest_raw)
    digest = hashlib.sha256(manifest_raw).hexdigest()
    stats = torch.load(shards / "norm_stats.pt", weights_only=True, map_location="cpu")
    dataset = TrainingSet(
        shards, manifest["splits"]["train"], args.overfit_n, args.seed
    )
    from .tokenizer import FEATURE_DIM

    cfg = ModelConfig(
        manifest["max_panels"],
        manifest["max_edges_per_panel"],
        FEATURE_DIM,
        dim=args.dim,
    )
    last = out / "latest.pt"
    if last.exists() != args.resume:
        raise ValueError(
            f"{last}: use --resume for an existing run or choose a fresh --run-name"
        )
    if args.device == "cuda" and (
        not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError(
            "Training requires a CUDA GPU with bfloat16 support. Use --device cpu for debugging."
        )
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    model = GarmentDiT(cfg).to(device)
    ema = deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    batches = math.ceil(dataset.count / args.batch_size)
    total_steps = batches * args.epochs
    warmup = min(args.warmup_steps, max(1, total_steps // 10))

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup - 1)
        return (1 + math.cos(math.pi * min(1, progress))) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    stats_device = {k: stats[k].to(device) for k in ("mean", "std")}
    schedule = alpha_schedule(cfg.timesteps, device)
    start, history = 0, []
    # Verify data and optimizer/schedule inputs at resume, before taking another step.
    run_config = {
        k: getattr(args, k)
        for k in (
            "overfit_n",
            "batch_size",
            "seed",
            "lr",
            "warmup_steps",
            "t_stitch",
            "epochs",
        )
    }
    if args.resume:
        ck = torch.load(last, weights_only=True, map_location="cpu", mmap=True)
        if (
            ck["manifest_sha256"] != digest
            or ck["model_config"] != asdict(cfg)
            or ck["run_config"] != run_config
        ):
            raise ValueError(
                "Resume requires the original shard manifest and training configuration"
            )
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(ck["cuda_rng"], device)
        start, history = ck["epoch"], ck["history"]
        del ck
        write_metrics(out, history)
    elif dataset.fixed:
        (out / "overfit_ids.json").write_text(
            json.dumps([r["id"] for r in dataset.fixed], indent=2)
        )
    for epoch in range(start + 1, args.epochs + 1):
        now = time.monotonic()
        totals = {}
        for rows in dataset.batches(args.batch_size, args.seed + epoch):
            clean, clip, stitches, flips = prepare_batch(rows, stats_device, device)
            optimizer.zero_grad(set_to_none=True)
            with amp(device):
                loss, parts = training_loss(
                    model, clean, clip, stitches, flips, schedule, args.t_stitch
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            with torch.no_grad():
                torch._foreach_lerp_(
                    list(ema.parameters()), list(model.parameters()), 0.001
                )
            for key, v in {"loss": loss.detach(), **parts}.items():
                totals[key] = totals.get(key, 0.0) + len(rows) * v
        report = {k: float(v) / dataset.count for k, v in totals.items()}
        report.update(epoch=epoch, step=epoch * batches, lr=lr, garments=dataset.count)
        if dataset.fixed and (epoch % args.sample_every == 0 or epoch == args.epochs):
            report.update(
                overfit_metrics(
                    ema, dataset.fixed, stats, out, epoch, args.batch_size, args.seed
                )
            )
        report["latency_sec"] = time.monotonic() - now
        history.append(report)
        atomic_save(
            last,
            {
                "model_config": asdict(cfg),
                "run_config": run_config,
                "model": model.state_dict(),
                "ema": ema.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "scheduler": scheduler.state_dict(),
                "norm_stats": {k: stats[k] for k in ("mean", "std")},
                "manifest_sha256": digest,
                "history": history,
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device)
                if device.type == "cuda"
                else None,
            },
        )
        write_metrics(out, history)
        print(json.dumps(report, allow_nan=False), flush=True)


def main():
    from .storage import root

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overfit-n", type=int, default=0)
    parser.add_argument("--run-name")
    parser.add_argument(
        "--resume", action="store_true", help="Resume latest.pt at an epoch boundary"
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--sample-every", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--dim",
        type=int,
        default=512,
        help="Hidden width (512 pilot, 768 larger model)",
    )
    parser.add_argument("--t-stitch", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if (
        min(args.epochs, args.sample_every, args.batch_size) <= 0
        or args.overfit_n < 0
        or args.warmup_steps < 0
        or not 0 <= args.t_stitch < 1000
        or not args.lr > 0
    ):
        parser.error("Invalid count, learning rate or diffusion timestep")
    name = args.run_name or (f"overfit-{args.overfit_n}" if args.overfit_n else "pilot")
    if Path(name).name != name or name in {".", "..", ""}:
        parser.error("--run-name must be a single directory name")
    base = root().resolve()
    out = (base / "checkpoints" / name).resolve()
    if not out.is_relative_to(base):
        parser.error("Checkpoint output must stay in GARMENT_DIFFUSION_ROOT")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args, base, out)


if __name__ == "__main__":
    main()
