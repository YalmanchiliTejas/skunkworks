"""Template-free garment diffusion, with separate identities for panel and edge slots."""

import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    max_panels: int
    max_edges_per_panel: int
    feature_dim: int
    dim: int = 512
    depth: int = 12
    heads: int = 8
    clip_dim: int = 1024
    timesteps: int = 1000


class DiTBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.self_norm = nn.LayerNorm(dim)
        self.cross_norm = nn.LayerNorm(dim)
        self.ff_norm = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim)
        )

    def forward(self, edges, context, edge_padding, view_padding):
        q = self.self_norm(edges)
        edges = (
            edges
            + self.self_attn(
                q, q, q, key_padding_mask=edge_padding, need_weights=False
            )[0]
        )
        edges = (
            edges
            + self.cross_attn(
                self.cross_norm(edges),
                context,
                context,
                key_padding_mask=view_padding,
                need_weights=False,
            )[0]
        )
        return edges + self.ff(self.ff_norm(edges))


class SymmetricAffinity(nn.Module):
    """A signed bilinear form for undirected stitch or orientation logits."""

    def __init__(self, dim):
        super().__init__()
        width = min(128, dim)
        self.left = nn.Linear(dim, width)
        self.right = nn.Linear(dim, width)
        self.scale = 0.5 / math.sqrt(width)

    def forward(self, hidden):
        affinity = self.left(hidden) @ self.right(hidden).transpose(-1, -2)
        return (affinity + affinity.transpose(-1, -2)) * self.scale


class GarmentDiT(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        d = config.dim
        if min(config.max_panels, config.max_edges_per_panel, config.depth) < 1:
            raise ValueError("Panel count, edge count and block depth must be positive")
        if d < 4 or d % 2 or d % config.heads:
            raise ValueError(
                "Hidden dim must be even and divisible by the number of heads"
            )
        self.edge_input = nn.Linear(config.feature_dim, d)
        self.panel_emb = nn.Parameter(torch.randn(config.max_panels, d) * 0.02)
        self.edge_emb = nn.Parameter(torch.randn(config.max_edges_per_panel, d) * 0.02)
        self.view_emb = nn.Parameter(torch.randn(2, d) * 0.02)
        self.null_view = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.clip_proj = nn.Sequential(
            nn.LayerNorm(config.clip_dim), nn.Linear(config.clip_dim, d)
        )
        self.register_buffer(
            "freqs", torch.exp(-math.log(10000) * torch.arange(d // 2) / (d // 2))
        )
        self.time_mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(
            DiTBlock(d, config.heads) for _ in range(config.depth)
        )
        self.output_norm = nn.LayerNorm(d)
        self.epsilon = nn.Linear(d, config.feature_dim)
        self.stitch = SymmetricAffinity(d)
        self.flip = SymmetricAffinity(d)

    def condition(self, front, back=None, drop_front=None, drop_back=None):
        """Missing views are key-masked. Null is the sole key for unconditional CFG."""
        b, p = front.shape[:2]
        device = front.device
        absent = torch.zeros(b, device=device, dtype=torch.bool)
        front_missing = absent if drop_front is None else drop_front
        context = [
            self.null_view.expand(b, 1, -1),
            self.clip_proj(front.to(self.view_emb.dtype)) + self.view_emb[0],
        ]
        back_missing = (
            torch.ones_like(absent)
            if back is None
            else (absent if drop_back is None else drop_back)
        )
        masks = [
            (~(front_missing & back_missing))[:, None],
            front_missing[:, None].expand(-1, p),
        ]
        if back is not None:
            context.append(
                self.clip_proj(back.to(self.view_emb.dtype)) + self.view_emb[1]
            )
            masks.append(back_missing[:, None].expand(-1, back.shape[1]))
        return torch.cat(context, 1), torch.cat(masks, 1)

    def forward(self, noisy, timestep, condition, alpha):
        """The same noisy-activity padding rule is available during training and sampling."""
        phase = timestep.float()[:, None] * self.freqs[None]
        t_emb = self.time_mlp(torch.cat((phase.cos(), phase.sin()), -1))
        hidden = (
            self.edge_input(noisy)
            + self.panel_emb[:, None]
            + self.edge_emb[None, :]
            + t_emb[:, None, None]
        ).flatten(1, 2)
        # Mask only when the noise level makes the activity bit informative.
        # Padded queries still predict activity and can become active on the next update.
        activity = noisy[..., -1].flatten(1, 2)
        edge_padding = (activity < 0.5 * alpha[:, None].sqrt()) & (alpha[:, None] > 0.9)
        edge_padding = edge_padding & ~edge_padding.all(dim=1, keepdim=True)
        context, view_padding = condition
        for block in self.blocks:
            hidden = block(hidden, context, edge_padding, view_padding)
        hidden = self.output_norm(hidden)
        return self.epsilon(hidden).reshape_as(noisy), hidden

    def affinities(self, hidden):
        return self.stitch(hidden), self.flip(hidden)
