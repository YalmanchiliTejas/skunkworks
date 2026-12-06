"""Regression coverage for the x0 sampler and its clean topology readout."""

import pytest

torch = pytest.importorskip("torch")
from vton3d.garment_diffusion.diffusion import (
    alpha_schedule,
    load_sampler,
    reconstruct_tokens,
    sample_tokens,
)
from vton3d.garment_diffusion.model import GarmentDiT, ModelConfig


def tiny_model():
    config = ModelConfig(2, 3, 5, dim=8, heads=2, depth=2, timesteps=21, clip_dim=4)
    model = GarmentDiT(config).eval()
    with torch.no_grad():
        model.x0_head.weight.zero_()
        model.x0_head.bias.fill_(12.0)
    return model


def test_ddim_endpoints_clean_stitch_pass_and_cached_image_keys():
    model = tiny_model()
    alpha = alpha_schedule(model.config.timesteps, "cpu")
    assert alpha[0] == 1 and alpha[-1] == 0 and torch.all(alpha[:-1] > alpha[1:])
    states = []
    model.register_forward_pre_hook(
        lambda mod, args: states.append((args[0].clone(), args[1][0].item()))
    )
    projections = []
    for block in model.blocks:
        block.cross_kv.register_forward_hook(lambda *args: projections.append(1))
    stats = {"mean": torch.ones(5), "std": torch.full((5,), 2.0)}
    front = torch.ones(1, 2, 4)
    out, stitch, flip = sample_tokens(
        model, stats, front, steps=4, generator=torch.Generator().manual_seed(4)
    )
    assert torch.all(out[..., :-1] == 13.0)
    assert torch.all(out[..., -1] == 6.0)
    assert [t for _, t in states] == [20, 15, 10, 5, 0]
    torch.testing.assert_close(
        states[1][0], (1 - alpha[15]).sqrt() * states[0][0] + alpha[15].sqrt() * 6
    )
    torch.testing.assert_close(states[-1][0], torch.full_like(states[-1][0], 6.0))
    assert len(projections) == len(model.blocks)
    for p in stitch, flip:
        assert p.shape == (1, 6, 6)
        torch.testing.assert_close(p, p.transpose(1, 2))


def test_reconstruction_uses_target_only_to_form_the_noisy_input():
    model = tiny_model()
    shape = (1, 2, 3, 5)
    clean = torch.randn(shape)
    inputs = []
    model.register_forward_pre_hook(
        lambda _, args: inputs.append((args[0].clone(), args[1].item()))
    )
    stats = {"mean": torch.zeros(5), "std": torch.ones(5)}
    raw, _, _ = reconstruct_tokens(
        model,
        stats,
        clean,
        torch.ones(1, 2, 4),
        timestep=10,
        generator=torch.Generator().manual_seed(82),
    )
    a = alpha_schedule(21, "cpu")[10]
    noise = torch.randn(shape, generator=torch.Generator().manual_seed(82))
    torch.testing.assert_close(inputs[0][0], a.sqrt() * clean + (1 - a).sqrt() * noise)
    assert [t for _, t in inputs] == [10, 0]
    torch.testing.assert_close(inputs[1][0], raw)
    torch.testing.assert_close(raw, torch.full_like(clean, 6.0))


def test_legacy_epsilon_checkpoints_are_diagnosed(tmp_path, monkeypatch):
    # The test allocation has its own scratch root, including its tiny checkpoint.
    monkeypatch.setenv("SCRATCH", str(tmp_path))
    directory = tmp_path / "garment_diffusion" / "checkpoints"
    directory.mkdir(parents=True)
    path = directory / "old.pt"
    torch.save({"model_config": {}}, path)
    with pytest.raises(ValueError, match="epsilon"):
        load_sampler(path, "cpu")


def test_clean_self_attention_can_read_currently_inactive_slots():
    torch.manual_seed(3)
    model = tiny_model()
    x = torch.randn(1, 2, 3, 5)
    x[..., -1] = 1
    x[0, 1, 2, -1] = 0
    changed = x.clone()
    changed[0, 1, 2, :-1] += 4.0
    ts = torch.zeros(1, dtype=torch.long)
    condition = model.condition(torch.zeros(1, 2, 4))
    with torch.inference_mode():
        _, original = model(x, ts, condition)
        _, perturbed = model(changed, ts, condition)
    assert not torch.allclose(original[:, 0], perturbed[:, 0])


def test_mixed_guidance_and_seeds_match_individual_samples():
    model = GarmentDiT(tiny_model().config).eval()
    stats = {"mean": torch.zeros(5), "std": torch.ones(5)}
    front = torch.randn(2, 2, 4)
    scales, seeds = [2.0, 2.5], [42, 43]
    batched = sample_tokens(model, stats, front, steps=2, cfg_scale=scales, seeds=seeds)
    for i, (cfg, seed) in enumerate(zip(scales, seeds)):
        single = sample_tokens(
            model,
            stats,
            front[i : i + 1],
            steps=2,
            cfg_scale=cfg,
            generator=torch.Generator().manual_seed(seed),
        )
        for actual, expected in zip(batched, single):
            torch.testing.assert_close(actual[i], expected[0], atol=2e-5, rtol=2e-5)
