"""Regressions for panel permutation and conditioning with missing views."""

import pytest

torch = pytest.importorskip("torch")
from vton3d.garment_diffusion.model import GarmentDiT, ModelConfig
from vton3d.garment_diffusion.train import permute_panels


def test_panel_permutations_carry_both_seam_axes():
    x = torch.zeros(6, 4, 3, 2)
    x[:, :3, :, 1] = 1
    x[..., 0] = torch.arange(12).reshape(4, 3)
    seams = torch.zeros(6, 12, 12, dtype=torch.bool)
    seams[:, 1, 8] = seams[:, 8, 1] = True
    flips = seams.clone()
    moved, pairs, orientation = permute_panels(x, seams, flips)
    for edges, adjacency, directions in zip(moved, pairs, orientation):
        assert not edges[-1, :, -1].any()
        assert (edges[:, 1:, 0] - edges[:, :-1, 0] == 1).all()
        a, b = adjacency.triu(1).nonzero().tolist()[0]
        assert set(edges[..., 0].reshape(-1)[[a, b]].tolist()) == {1, 8}
        assert directions[a, b] and directions[b, a]


def test_front_only_matches_masked_back_and_affinity_is_symmetric():
    torch.manual_seed(14)
    model = GarmentDiT(
        ModelConfig(2, 3, 22, dim=16, depth=1, heads=2, clip_dim=8)
    ).eval()
    front, back = torch.randn(2, 2, 4, 8)
    x = torch.randn(2, 2, 3, 22)
    t, alpha = torch.zeros(2, dtype=torch.long), torch.ones(2)
    missing = torch.ones(2, dtype=torch.bool)
    with torch.no_grad():
        _, hidden = model(x, t, model.condition(front), alpha)
        _, masked = model(x, t, model.condition(front, back, drop_back=missing), alpha)
        torch.testing.assert_close(hidden, masked)
        for matrix in model.affinities(hidden):
            torch.testing.assert_close(matrix, matrix.transpose(1, 2))
        _, uncond = model(x, t, model.condition(front, back, missing, missing), alpha)
        assert torch.isfinite(uncond).all()
