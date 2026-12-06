"""DDPM forward process and deterministic DDIM with front-only and unconditional branches."""

import math
from contextlib import nullcontext
from itertools import pairwise

import torch

from .model import GarmentDiT, ModelConfig
from .tokenizer import X0_LIMIT, denormalize_tokens


def alpha_schedule(timesteps, device):
    if timesteps < 2:
        raise ValueError("At least two diffusion timesteps are required")
    t = torch.linspace(0, 1, timesteps, dtype=torch.float64, device=device)
    alpha = torch.cos((t + 0.008) / 1.008 * math.pi * 0.5).square()
    alpha = (alpha / alpha[0]).float()
    # t=0 is clean; the final training state exactly matches the N(0,I) sampler prior.
    alpha[0], alpha[-1] = 1, 0
    return alpha


def amp(device):
    return (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )


def load_sampler(checkpoint, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    target = state.get("prediction_type", "epsilon")
    if target != "x0":
        raise ValueError(
            f"Checkpoint prediction_type={target!r} is incompatible with this x0 sampler. "
            "Use an x0-trained checkpoint, or the original epsilon sampler for a legacy checkpoint."
        )
    model = GarmentDiT(ModelConfig(**state["model_config"]))
    model.load_state_dict(state["ema"])
    return model.to(device).eval(), state["norm_stats"]


def _readout(model, stats, x0, conditioned):
    """Classify stitches at the actual clean geometry that will be detokenized."""
    ts = torch.zeros(x0.shape[0], dtype=torch.long, device=x0.device)
    _, hidden = model(x0, ts, conditioned)
    stitch, flip = model.affinities(hidden)
    raw = denormalize_tokens(x0, stats)
    return raw.cpu(), stitch.float().sigmoid().cpu(), flip.float().sigmoid().cpu()


@torch.inference_mode()
def sample_tokens(
    model,
    stats,
    front,
    back=None,
    steps=50,
    cfg_scale=1.0,
    generator=None,
    *,
    seeds=None,
):
    cfg = model.config
    if not 1 <= steps < cfg.timesteps:
        raise ValueError(f"DDIM steps must be between 1 and {cfg.timesteps - 1}")
    device = next(model.parameters()).device
    batch = front.shape[0]
    scales = torch.as_tensor(cfg_scale, dtype=torch.float32)
    if (
        scales.shape not in ((), (batch,))
        or not torch.isfinite(scales).all()
        or (scales < 0).any()
    ):
        raise ValueError(
            "CFG scale must be finite and nonnegative, scalar or one per sample"
        )
    guided = bool((scales != 1).any())
    scales = scales.to(device).reshape(-1, 1, 1, 1)
    shape = (cfg.max_panels, cfg.max_edges_per_panel, cfg.feature_dim)
    if seeds is None:
        x = torch.randn((batch, *shape), device=device, generator=generator)
    else:
        if generator is not None or len(seeds) != batch:
            raise ValueError("Provide one seed per candidate and omit generator")
        x = torch.stack(
            [
                torch.randn(
                    shape,
                    device=device,
                    generator=torch.Generator(device=device).manual_seed(seed),
                )
                for seed in seeds
            ]
        )
    alpha = alpha_schedule(cfg.timesteps, device)
    signal, noise = alpha.sqrt(), (1 - alpha).sqrt()
    # Include the clean endpoint as a destination only. No division by sigma(0).
    times = torch.linspace(cfg.timesteps - 1, 0, steps + 1).round().long().tolist()
    with amp(device):
        conditioned = model.condition(
            front.to(device), None if back is None else back.to(device)
        )
        unconditioned = model.unconditional(batch) if guided else None
        for t, prev in pairwise(times):
            ts = torch.full((batch,), t, device=device, dtype=torch.long)
            predicted, _ = model(x, ts, conditioned)
            x0 = predicted.float()
            if unconditioned is not None:
                null, _ = model(x, ts, unconditioned)
                x0 = null.float() + scales * (x0 - null.float())
            x0 = x0.clamp(-X0_LIMIT, X0_LIMIT)
            if prev:
                epsilon = (x - signal[t] * x0) / noise[t]
                x = signal[prev] * x0 + noise[prev] * epsilon
        return _readout(model, stats, x0, conditioned)


@torch.inference_mode()
def reconstruct_tokens(
    model, stats, clean, front, back=None, timestep=10, generator=None
):
    """One x0 prediction from q(x_t | normalized target); this is a teacher-forced metric."""
    device = next(model.parameters()).device
    if not 0 <= timestep < model.config.timesteps:
        raise ValueError("Reconstruction timestep is outside the training schedule")
    clean = clean.to(device).float()
    alpha = alpha_schedule(model.config.timesteps, device)[timestep]
    noise = torch.randn(clean.shape, device=device, generator=generator)
    noisy = alpha.sqrt() * clean + (1 - alpha).sqrt() * noise
    ts = torch.full((len(clean),), timestep, device=device, dtype=torch.long)
    with amp(device):
        condition = model.condition(
            front.to(device), None if back is None else back.to(device)
        )
        x0, _ = model(noisy, ts, condition)
        return _readout(model, stats, x0.float().clamp(-X0_LIMIT, X0_LIMIT), condition)


def decode_prediction(
    tokens, stitches, flips, *, repair_crossings=True, diagnostics=None
):
    from .tokenizer import detokenize_to_spec

    # Project each panel's noisy occupancy bits to the nearest legal filled prefix.
    # Two curved edges can form a lens, so retain two-edge closed contours.
    tokens = tokens.clone()
    activity = tokens[..., -1]
    prefix_gain = (2 * activity - 1).cumsum(dim=1)
    prefix_gain[:, 0] = -torch.inf
    gain, last = prefix_gain.max(dim=1)
    panel_mask = gain > 0
    if diagnostics is not None:
        diagnostics["panel_count"] = int(panel_mask.sum())
    if not panel_mask.any():
        raise ValueError("The sample contains no active panels")
    edge_indices = torch.arange(tokens.shape[1], device=tokens.device)
    tokens[..., -1] = panel_mask[:, None] & (edge_indices <= last[:, None])
    return detokenize_to_spec(
        tokens,
        stitches,
        panel_mask,
        flip_probs=flips,
        repair_crossings=repair_crossings,
        diagnostics=diagnostics,
    )


def sample_patterns(
    model, stats, front, back=None, steps=50, cfg_scale=1.0, generator=None
):
    predictions = sample_tokens(model, stats, front, back, steps, cfg_scale, generator)
    return [decode_prediction(*row) for row in zip(*predictions)]
