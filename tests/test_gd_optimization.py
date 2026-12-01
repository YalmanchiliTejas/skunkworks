import pytest
import torch

from vton3d.garment_diffusion.train import (
    diffusion_losses,
    ema_decay,
    lr_multiplier,
    parse_args,
    seam_losses,
)


def test_all_slot_loss_and_active_pair_gradients():
    pred = torch.ones(1, 1, 4, 2, requires_grad=True)
    clean = torch.zeros_like(pred)
    clean[0, 0, :3, -1] = 1
    active = clean[..., -1].bool()
    geometry, occupancy = diffusion_losses(pred, clean, active)
    (geometry + occupancy).backward()
    assert pred.grad[0, 0, 3, 0] / pred.grad[0, 0, 0, 0] == pytest.approx(0.2)
    assert pred.grad[0, 0, 3, -1] > 0

    s = torch.zeros(1, 4, 4, requires_grad=True)
    f = torch.zeros_like(s, requires_grad=True)
    gt = torch.zeros_like(s, dtype=torch.bool)
    gt[:, 0, 1] = gt[:, 1, 0] = True
    seam, orient = seam_losses(s, f, active, gt, gt)
    (seam + orient).backward()
    assert s.grad[0, 0, 1] / s.grad[0, 0, 2] == pytest.approx(-20)
    assert not s.grad[:, 3, :].any() and not s.grad[:, :, 3].any()
    assert f.grad.count_nonzero() == 1


def test_overfit_defaults_scheduling_and_ema():
    args = parse_args(["--overfit-n", "64"])
    assert (args.epochs, args.lr, args.warmup_steps, args.eval_samples) == (
        600,
        3e-4,
        50,
        16,
    )
    assert args.panel_order == "spatial_sort"
    assert args.cond_dropout == args.back_dropout == 0
    assert lr_multiplier(0, 4800, 50, 2400) == pytest.approx(1 / 50)
    assert lr_multiplier(49, 4800, 50, 2400) == lr_multiplier(2400, 4800, 50, 2400) == 1
    assert 0 < lr_multiplier(3500, 4800, 50, 2400) < 1
    assert lr_multiplier(4799, 4800, 50, 2400) == 0
    assert ema_decay(800) == pytest.approx(801 / 810)
    assert ema_decay(100_000) == pytest.approx(0.999)
    assert parse_args(["--overfit-n", "64", "--epochs", "40"]).epochs == 40
    full = parse_args([])
    assert (full.epochs, full.batch_size, full.lr, full.warmup_steps) == (
        350,
        64,
        2e-4,
        1000,
    )
    assert (full.panel_order, full.eval_every, full.eval_samples) == (
        "spatial_sort",
        20,
        32,
    )
    assert (full.cond_dropout, full.back_dropout) == (0.10, 0.15)


def test_overfit_seams_read_clean_t0_and_both_views():
    from vton3d.garment_diffusion.diffusion import alpha_schedule
    from vton3d.garment_diffusion.model import GarmentDiT, ModelConfig
    from vton3d.garment_diffusion.train import training_loss

    torch.manual_seed(27)
    model = GarmentDiT(ModelConfig(2, 3, 22, dim=16, depth=1, heads=2, clip_dim=8))
    clean = torch.randn(2, 2, 3, 22)
    clean[..., -1] = 1
    clean[:, 1] = 0
    clip = torch.randn(2, 2, 3, 8)
    truth = torch.zeros(2, 6, 6, dtype=torch.bool)
    truth[:, 0, 2] = truth[:, 2, 0] = True
    seen = []
    hook = model.register_forward_pre_hook(lambda _, args: seen.append(args))
    loss, parts = training_loss(
        model,
        clean,
        clip,
        truth,
        truth,
        alpha_schedule(1000, "cpu"),
        cond_dropout=0,
        back_dropout=0,
    )
    hook.remove()
    assert len(seen) == 2 and not torch.equal(seen[0][0], clean)
    torch.testing.assert_close(seen[1][0], clean)
    assert not seen[1][1].any()
    _, view_mask = seen[1][2]
    assert view_mask is None
    assert torch.isfinite(loss) and parts["seam"] > 0
    loss.backward()
    assert model.x0_head.weight.grad.abs().sum() > 0
    assert model.stitch.left.weight.grad.abs().sum() > 0
