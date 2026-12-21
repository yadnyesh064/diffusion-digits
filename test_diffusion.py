import torch

from diffusion import (T, UNet, diffusion_loss, load_digits_tensor, make_schedule, q_sample,
                       sample)


def test_schedule_ends_in_pure_noise():
    s = make_schedule(T)
    assert len(s["betas"]) == T
    assert s["abar"][0] > 0.99          # barely noised at the start
    assert s["abar"][-1] < 1e-3         # nothing of the image left at the end
    assert torch.all(s["abar"][1:] < s["abar"][:-1])   # monotonically decreasing


def test_closed_form_matches_step_by_step():
    """x_t from one jump has the same mean/variance as applying q(x_t | x_{t-1}) t times."""
    s = make_schedule(T)
    torch.manual_seed(0)
    x0 = torch.full((20000, 1, 1, 1), 0.7)
    t = 150
    x = x0.clone()
    for i in range(t + 1):
        x = (1 - s["betas"][i]).sqrt() * x + s["betas"][i].sqrt() * torch.randn_like(x)
    jump, _ = q_sample(x0, torch.full((20000,), t), s)
    assert abs(x.mean() - jump.mean()) < 0.02
    assert abs(x.std() - jump.std()) < 0.02


def test_data_range_and_shape():
    x, y = load_digits_tensor()
    assert x.shape == (1797, 1, 8, 8)
    assert x.min() >= -1 and x.max() <= 1
    assert set(y.tolist()) == set(range(10))


def test_unet_preserves_shape_and_loss_is_finite():
    m = UNet()
    x = torch.randn(5, 1, 8, 8)
    assert m(x, torch.randint(0, T, (5,))).shape == x.shape
    loss = diffusion_loss(m, x.clamp(-1, 1), make_schedule(T))
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None for p in m.parameters())


def test_sampling_is_reproducible_and_bounded():
    m = UNet().eval()
    s = make_schedule(T)
    a, snaps = sample(m, s, n=3, seed=1, keep=[399, 0])
    b, _ = sample(m, s, n=3, seed=1)
    assert torch.equal(a, b)
    assert a.shape == (3, 1, 8, 8) and a.abs().max() <= 1
    assert set(snaps) == {399, 0}


def test_training_reduces_loss():
    torch.manual_seed(0)
    x, _ = load_digits_tensor()
    s = make_schedule(T)
    m = UNet()
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
    losses = []
    for _ in range(60):
        loss = diffusion_loss(m, x[torch.randint(0, len(x), (128,))], s)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    assert sum(losses[-10:]) / 10 < sum(losses[:10]) / 10
