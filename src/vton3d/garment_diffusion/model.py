"""Template-free garment diffusion, with separate identities for panel and edge slots."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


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
        self.heads = heads
        self.cross_q = nn.Linear(dim, dim)
        self.cross_kv = nn.Linear(dim, dim * 2)
        self.cross_out = nn.Linear(dim, dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim)
        )

    def split_heads(self, x):
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def project_context(self, context):
        k, v = self.cross_kv(context).chunk(2, dim=-1)
        return self.split_heads(k), self.split_heads(v)

    def forward(self, edges, keys, values, view_mask):
        q = self.self_norm(edges)
        # Activity is a denoising target. Every slot may send and receive information.
        edges = edges + self.self_attn(q, q, q, need_weights=False)[0]
        query = self.split_heads(self.cross_q(self.cross_norm(edges)))
        attended = F.scaled_dot_product_attention(
            query, keys, values, attn_mask=view_mask
        )
        edges = edges + self.cross_out(attended.transpose(1, 2).flatten(2))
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
        self.x0_head = nn.Linear(d, config.feature_dim)
        self.stitch = SymmetricAffinity(d)
        self.flip = SymmetricAffinity(d)

    def condition(self, front, back=None, drop_front=None, drop_back=None):
        """Missing views are key-masked. Null is the sole key for unconditional CFG."""
        front_features = (
            self.clip_proj(front.to(self.view_emb.dtype)) + self.view_emb[0]
        )
        views = [front_features]
        if back is not None:
            views.append(
                self.clip_proj(back.to(self.view_emb.dtype)) + self.view_emb[1]
            )
        # Observed-only inference and overfit training need neither a null token nor a mask.
        mask = None
        if drop_front is not None or drop_back is not None:
            batch = front.shape[0]
            present = torch.ones(batch, device=front.device, dtype=torch.bool)
            front_valid = present if drop_front is None else ~drop_front
            back_valid = (
                ~present
                if back is None
                else (present if drop_back is None else ~drop_back)
            )
            allowed = [
                (~(front_valid | back_valid))[:, None],
                front_valid[:, None].expand(-1, front.shape[1]),
            ]
            if back is not None:
                allowed.append(back_valid[:, None].expand(-1, back.shape[1]))
            views.insert(0, self.null_view.expand(batch, -1, -1))
            # PyTorch SDPA uses True for permitted attention keys.
            mask = torch.cat(allowed, dim=1)[:, None, None, :]
        return self.prepare_context(torch.cat(views, dim=1), mask)

    def prepare_context(self, context, mask=None):
        """Cache each layer's image keys and values across all DDIM iterations."""
        return tuple(block.project_context(context) for block in self.blocks), mask

    def unconditional(self, batch):
        return self.prepare_context(self.null_view.expand(batch, -1, -1))

    def forward(self, noisy, timestep, condition):
        """Predict normalized clean edge tokens and return their per-slot embeddings."""
        phase = timestep.float()[:, None] * self.freqs[None]
        t_emb = self.time_mlp(torch.cat((phase.cos(), phase.sin()), -1))
        hidden = (
            self.edge_input(noisy)
            + self.panel_emb[:, None]
            + self.edge_emb[None, :]
            + t_emb[:, None, None]
        ).flatten(1, 2)
        layer_contexts, view_mask = condition
        for block, (keys, values) in zip(self.blocks, layer_contexts, strict=True):
            hidden = block(hidden, keys, values, view_mask)
        hidden = self.output_norm(hidden)
        return self.x0_head(hidden).reshape_as(noisy), hidden

    def affinities(self, hidden):
        return self.stitch(hidden), self.flip(hidden)
