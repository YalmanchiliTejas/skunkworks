"""DDPM forward process and deterministic DDIM with front-only and unconditional branches."""

import math
from contextlib import nullcontext

import torch

from .model import GarmentDiT, ModelConfig


def alpha_schedule(timesteps, device):
    if timesteps < 2:
        raise ValueError("At least two diffusion timesteps are required")
    t = torch.arange(timesteps + 1, dtype=torch.float64, device=device) / timesteps
    alpha = torch.cos((t + 0.008) / 1.008 * math.pi * 0.5).square()
    # Limit the final SNR to avoid extreme amplification from a nearly zero denominator.
    return (alpha[1:] / alpha[0]).clamp_min(1e-5).float()


def amp(device):
    return (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )


def load_sampler(checkpoint, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    model = GarmentDiT(ModelConfig(**state["model_config"]))
    model.load_state_dict(state["ema"])
    return model.to(device).eval(), state["norm_stats"]


@torch.inference_mode()
def sample_tokens(
    model, stats, front, back=None, steps=50, cfg_scale=2.0, generator=None
):
    cfg = model.config
    if not 2 <= steps <= cfg.timesteps:
        raise ValueError(f"DDIM steps must be between 2 and {cfg.timesteps}")
    if not math.isfinite(cfg_scale) or cfg_scale < 0:
        raise ValueError("CFG scale must be finite and nonnegative")
    device = next(model.parameters()).device
    front = front.to(device)
    back = None if back is None else back.to(device)
    batch = front.shape[0]
    shape = (batch, cfg.max_panels, cfg.max_edges_per_panel, cfg.feature_dim)
    x = torch.randn(shape, device=device, generator=generator)
    alpha = alpha_schedule(cfg.timesteps, device)
    times = torch.linspace(cfg.timesteps - 1, 0, steps).round().long().tolist()
    with amp(device):
        conditioned = model.condition(front, back)
        drop = torch.ones(batch, dtype=torch.bool, device=device)
        unconditioned = (
            None if cfg_scale == 1 else model.condition(front, None, drop_front=drop)
        )
        for i, t in enumerate(times):
            ts = torch.full((batch,), t, device=device, dtype=torch.long)
            a = alpha[t]
            epsilon, _ = model(x, ts, conditioned, a.expand(batch))
            epsilon = epsilon.float()
            if unconditioned is not None:
                null, _ = model(x, ts, unconditioned, a.expand(batch))
                epsilon = null.float() + cfg_scale * (epsilon - null.float())
            x0 = ((x - (1 - a).sqrt() * epsilon) / a.sqrt()).clamp(-20, 20)
            if i + 1 < steps:
                prev = alpha[times[i + 1]]
                x = prev.sqrt() * x0 + (1 - prev).sqrt() * epsilon
        # Read the stitch heads on the final denoised embeddings at near-zero noise.
        _, hidden = model(x0, torch.zeros_like(ts), conditioned, alpha[0].expand(batch))
        stitch, flip = model.affinities(hidden)
    raw = x0 * stats["std"].to(device) + stats["mean"].to(device)
    return raw.cpu(), stitch.float().sigmoid().cpu(), flip.float().sigmoid().cpu()


def decode_prediction(tokens, stitches, flips):
    from .tokenizer import detokenize_to_spec

    # Project each panel's noisy occupancy bits to the nearest legal filled prefix.
    # Two curved edges can form a lens, so retain two-edge closed contours.
    tokens = tokens.clone()
    activity = tokens[..., -1]
    prefix_gain = (2 * activity - 1).cumsum(dim=1)
    prefix_gain[:, 0] = -torch.inf
    gain, last = prefix_gain.max(dim=1)
    panel_mask = gain > 0
    if not panel_mask.any():
        raise ValueError("The sample contains no active panels")
    edge_indices = torch.arange(tokens.shape[1], device=tokens.device)
    tokens[..., -1] = panel_mask[:, None] & (edge_indices <= last[:, None])
    return detokenize_to_spec(tokens, stitches, panel_mask, flip_probs=flips)


def sample_patterns(
    model, stats, front, back=None, steps=50, cfg_scale=2.0, generator=None
):
    predictions = sample_tokens(model, stats, front, back, steps, cfg_scale, generator)
    return [decode_prediction(*row) for row in zip(*predictions)]
