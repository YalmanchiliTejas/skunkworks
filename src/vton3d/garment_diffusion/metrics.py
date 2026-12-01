"""Compare decoded sewing geometry after matching panels in garment space."""

import json
from collections import Counter
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial import QhullError
from scipy.spatial.transform import Rotation

from .diffusion import decode_prediction, reconstruct_tokens, sample_tokens
from .stage2_adapter import BoundaryCrossing, repair_predicted_spec, validate_topology
from .tokenizer import normalize_tokens, panel_permutation


@dataclass
class _Panel:
    edge_ids: np.ndarray
    xy: np.ndarray
    centroid: np.ndarray


def _token_panels(tokens):
    tokens = np.asarray(tokens)
    stride = tokens.shape[1]
    panels = []
    for slot, block in enumerate(tokens):
        active = np.flatnonzero(block[:, -1] > 0.5)
        if not active.size:
            continue
        rows = block[active]
        xy = rows[:, :2]
        axes = rows[0, 15:21].reshape(2, 3)
        centroid = xy.mean(0) @ axes + rows[0, 12:15]
        panels.append(_Panel(slot * stride + active, xy, centroid))
    return panels


def _decoded_panels(spec, stride):
    pattern = spec["pattern"]
    units = spec["properties"]["units_in_meter"]
    panels, slots = [], {}
    for slot, name in enumerate(pattern["panel_order"]):
        panel = pattern["panels"][name]
        starts = [edge["endpoints"][0] for edge in panel["edges"]]
        xy = np.asarray(panel["vertices"], dtype=float)[starts] / units
        rotation = Rotation.from_euler("XYZ", panel["rotation"], degrees=True)
        centroid = (
            rotation.apply([*xy.mean(0), 0]) + np.asarray(panel["translation"]) / units
        )
        panels.append(_Panel(slot * stride + np.arange(len(xy)), xy, centroid))
        slots[name] = slot

    pairs = [
        (slots[a["panel"]] * stride + a["edge"], slots[b["panel"]] * stride + b["edge"])
        for a, b, *_ in pattern["stitches"]
    ]
    return panels, pairs


def _match(target, predicted):
    """Hungarian cost in metres: placed centroid distance and ordered local contour error."""
    distances, edge_map = [], {}
    if target and predicted:
        count_t = np.array([len(p.xy) for p in target])
        count_p = np.array([len(p.xy) for p in predicted])
        # Centering the contour makes the shape term independent of the local origin.
        # The assignment preserves the native edge index/traversal within each panel.
        common = np.minimum(count_t[:, None], count_p[None, :])
        width = int(common.max())

        def contours(panels):
            data = np.zeros((len(panels), width, 2))
            for i, panel in enumerate(panels):
                values = panel.xy[:width] - panel.xy.mean(0)
                data[i, : len(values)] = values
            return data

        delta = contours(target)[:, None] - contours(predicted)[None, :]
        active = np.arange(width) < common[..., None]
        shape = (np.linalg.norm(delta, axis=-1) * active).sum(-1) / common
        centers = np.stack([p.centroid for p in target])[:, None] - np.stack(
            [p.centroid for p in predicted]
        )
        cost = (
            np.linalg.norm(centers, axis=-1)
            + shape
            + 0.10 * np.abs(count_t[:, None] - count_p)
        )
        left, right = linear_sum_assignment(cost)
        for i, j in zip(left, right):
            p, q = target[i], predicted[j]
            n = common[i, j]
            distances.extend(np.linalg.norm(p.xy[:n] - q.xy[:n], axis=1))
            edge_map.update(zip(q.edge_ids[:n], p.edge_ids[:n]))
        edges_ok = (
            len(target) == len(predicted) and (count_t[left] == count_p[right]).all()
        )
    else:
        edges_ok = not target and not predicted
    return (
        len(target) == len(predicted),
        bool(edges_ok),
        np.asarray(distances),
        edge_map,
    )


def match_panels(target, prediction):
    return _match(_token_panels(target), _token_panels(prediction))


def stitch_hits(predicted, truth, edge_map):
    return sum(
        tuple(sorted((edge_map[a], edge_map[b]))) in truth
        for a, b in predicted
        if a in edge_map and b in edge_map
    )


_INVALID = (ValueError, IndexError, ArithmeticError, QhullError, np.linalg.LinAlgError)


class _Scores:
    def __init__(self):
        self.counts = Counter()
        self.errors = Counter()

    def add(self, row, prediction, sample_path=None, *, check_topology=False):
        expected = {tuple(sorted(pair)) for pair in row["stitch_pairs"].tolist()}
        c = self.counts
        c["samples"] += 1
        c["truth_pairs"] += len(expected)
        check_topology = check_topology or sample_path is not None
        c["topology_trials"] += int(check_topology)
        try:
            spec = decode_prediction(*prediction, repair_crossings=False)
            if sample_path is not None:
                sample_path.with_name(
                    sample_path.name + "_specification.json"
                ).write_text(json.dumps(spec))
            target = row["edge_tokens"]
            panels, pairs = _decoded_panels(spec, target.shape[1])
            c["pred_pairs"] += len(pairs)
            panel_ok, edge_ok, distances, mapping = _match(
                _token_panels(target), panels
            )
            c.update(
                panel_ok=int(panel_ok),
                edge_ok=int(edge_ok),
                vertices=len(distances),
                distance_cm=float(distances.sum()) * 100,
                tp=stitch_hits(pairs, expected, mapping),
            )
            if check_topology:
                try:
                    validate_topology(spec)
                except BoundaryCrossing as crossing:
                    # Polygonization raised before triangulation. A raw success
                    # already counts as usable and never needs another mesh build.
                    usable = repair_predicted_spec(spec, crossing)
                    validate_topology(usable)
                    if sample_path is not None:
                        sample_path.with_name(
                            sample_path.name + "_repaired_specification.json"
                        ).write_text(json.dumps(usable))
                else:
                    c["warp_ok"] += 1
                c["repaired_ok"] += 1
        except _INVALID as exc:
            message = f"{type(exc).__name__}: {exc}"
            self.errors[message.splitlines()[0][:160]] += 1
            if sample_path is not None:
                sample_path.with_name(sample_path.name + "_error.json").write_text(
                    json.dumps({"id": row["id"], "error": message})
                )

    def metrics(self):
        c = self.counts
        n = c["samples"]
        denom = c["truth_pairs"] + c["pred_pairs"]
        topology = {}
        if c["topology_trials"]:
            topology = {
                "warp_topology_valid_rate": c["warp_ok"] / c["topology_trials"],
                "repaired_valid_rate": c["repaired_ok"] / c["topology_trials"],
            }
        return {
            **topology,
            "panel_count_acc": c["panel_ok"] / n,
            "edge_count_acc": c["edge_ok"] / n,
            "vertex_l2_cm": c["distance_cm"] / c["vertices"] if c["vertices"] else None,
            "vertex_pairs_evaluated": c["vertices"],
            "stitch_f1": 2 * c["tp"] / denom if denom else None,
        }


@torch.inference_mode()
def overfit_metrics(
    model,
    rows,
    stats,
    out,
    epoch,
    batch_size,
    seed,
    panel_order="shuffle_active",
    *,
    check_stop=None,
):
    """Evaluate fixed-seed pure-noise DDIM and one t=10 noised-ground-truth reconstruction."""

    if not rows:
        raise ValueError("Overfit evaluation requires at least one garment")
    start_time = perf_counter()
    time_ddim = time_recon = 0.0
    device = next(model.parameters()).device
    sample_rng = torch.Generator(device=device).manual_seed(seed)
    recon_rng = torch.Generator(device=device).manual_seed(seed)
    directory = out / "samples" / f"epoch-{epoch:05d}"
    directory.mkdir(parents=True, exist_ok=True)
    ddim, recon = _Scores(), _Scores()
    for start in range(0, len(rows), batch_size):
        if check_stop:
            check_stop()
        batch = rows[start : start + batch_size]
        clip = torch.stack([r["clip"] for r in batch]).to(device)
        mark = perf_counter()
        predictions = sample_tokens(
            model,
            stats,
            clip[:, 0],
            clip[:, 1],
            steps=50,
            cfg_scale=1.0,
            generator=sample_rng,
        )
        for k, (row, values) in enumerate(zip(batch, zip(*predictions))):
            if check_stop:
                check_stop()
            ddim.add(row, values, directory / f"{start + k:04d}")
        time_ddim += perf_counter() - mark
        mark = perf_counter()
        raw = torch.stack([row["edge_tokens"] for row in batch]).to(device)
        order = panel_permutation(raw, panel_order, recon_rng)
        raw = raw[torch.arange(len(raw), device=device)[:, None], order]
        clean = normalize_tokens(raw, stats)
        predictions = reconstruct_tokens(
            model,
            stats,
            clean,
            clip[:, 0],
            clip[:, 1],
            timestep=10,
            generator=recon_rng,
        )
        for row, values in zip(batch, zip(*predictions)):
            if check_stop:
                check_stop()
            recon.add(row, values)
        time_recon += perf_counter() - mark
    return {
        **ddim.metrics(),
        **{f"recon_{k}": v for k, v in recon.metrics().items()},
        "sampled_garments": len(rows),
        "sample_failures": dict(ddim.errors),
        "recon_failures": dict(recon.errors),
        "eval_sec": perf_counter() - start_time,
        "ddim_eval_sec": time_ddim,
        "recon_eval_sec": time_recon,
    }
