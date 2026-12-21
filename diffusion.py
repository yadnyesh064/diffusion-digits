"""A tiny diffusion model (DDPM) small enough to train on a laptop CPU.

Forward process (no training needed):   q(x_t | x_{t-1}) = N(sqrt(1 - beta_t) x_{t-1}, beta_t I)
Closed form for any step:              x_t = sqrt(abar_t) x_0 + sqrt(1 - abar_t) * eps
Training: a small U-Net guesses eps from (x_t, t); the loss is MSE(eps, guess).
Sampling: start from pure noise and walk the guesses backwards from t = T-1 down to 0.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

T = 400                      # number of noise steps (t = 0 .. 399)
IMG = 8                      # 8x8 grayscale digits


# ---------------------------------------------------------------- data
def load_digits_tensor():
    """sklearn's 1,797 handwritten digits as a tensor in [-1, 1], shape (N, 1, 8, 8), plus labels."""
    from sklearn.datasets import load_digits
    d = load_digits()
    x = torch.tensor(d.images, dtype=torch.float32) / 16.0   # 0..1
    return (x * 2 - 1).unsqueeze(1), torch.tensor(d.target)


# ---------------------------------------------------------------- schedule
def make_schedule(T=T, beta_start=None, beta_end=None, device="cpu"):
    """Linear beta schedule. Defaults scale DDPM's 1e-4..0.02 (for 1000 steps) to T steps,
    so that abar_T is ~0 and the last step really is pure static."""
    beta_start = beta_start if beta_start is not None else 1e-4 * 1000 / T
    beta_end = beta_end if beta_end is not None else 0.02 * 1000 / T
    betas = torch.linspace(beta_start, beta_end, T, dtype=torch.float64)
    alphas = 1.0 - betas
    abar = torch.cumprod(alphas, 0)
    abar_prev = torch.cat([torch.ones(1, dtype=torch.float64), abar[:-1]])
    s = dict(
        betas=betas,
        alphas=alphas,
        abar=abar,
        sqrt_ab=abar.sqrt(),
        sqrt_1m=(1 - abar).sqrt(),
        # variance of the true reverse step q(x_{t-1} | x_t, x_0)
        post_var=betas * (1 - abar_prev) / (1 - abar),
    )
    return {k: v.float().to(device) for k, v in s.items()}


def q_sample(x0, t, sched, noise=None):
    """Forward process in one jump: x_t = sqrt(abar_t) x0 + sqrt(1 - abar_t) * noise."""
    if noise is None:
        noise = torch.randn_like(x0)
    sab = sched["sqrt_ab"][t].view(-1, 1, 1, 1)
    s1m = sched["sqrt_1m"][t].view(-1, 1, 1, 1)
    return sab * x0 + s1m * noise, noise


# ---------------------------------------------------------------- model
def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=1)


class Block(nn.Module):
    """conv -> norm -> SiLU (+ time embedding) -> conv -> norm -> SiLU, with a residual connection."""

    def __init__(self, cin, cout, tdim):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.n1 = nn.GroupNorm(8, cout)
        self.t = nn.Linear(tdim, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.n2 = nn.GroupNorm(8, cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = F.silu(self.n1(self.c1(x)))
        h = h + self.t(temb)[:, :, None, None]
        h = F.silu(self.n2(self.c2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    """Small U-Net for 8x8 images: 8x8 -> 4x4 -> 2x2 -> back up, with skip connections."""

    def __init__(self, ch=64, tdim=128):
        super().__init__()
        self.tdim = tdim
        self.temb = nn.Sequential(nn.Linear(tdim, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.inc = nn.Conv2d(1, ch, 3, padding=1)
        self.d1 = Block(ch, ch, tdim)
        self.down1 = nn.Conv2d(ch, ch * 2, 3, stride=2, padding=1)
        self.d2 = Block(ch * 2, ch * 2, tdim)
        self.down2 = nn.Conv2d(ch * 2, ch * 2, 3, stride=2, padding=1)
        self.mid = Block(ch * 2, ch * 2, tdim)
        self.up2 = nn.ConvTranspose2d(ch * 2, ch * 2, 4, stride=2, padding=1)
        self.u2 = Block(ch * 4, ch * 2, tdim)
        self.up1 = nn.ConvTranspose2d(ch * 2, ch, 4, stride=2, padding=1)
        self.u1 = Block(ch * 2, ch, tdim)
        self.out = nn.Conv2d(ch, 1, 1)

    def forward(self, x, t):
        temb = self.temb(timestep_embedding(t, self.tdim))
        h0 = self.inc(x)
        h1 = self.d1(h0, temb)                         # 8x8
        h2 = self.d2(self.down1(h1), temb)             # 4x4
        m = self.mid(self.down2(h2), temb)             # 2x2
        u2 = self.u2(torch.cat([self.up2(m), h2], 1), temb)
        u1 = self.u1(torch.cat([self.up1(u2), h1], 1), temb)
        return self.out(u1)                            # predicted noise, same shape as x


# ---------------------------------------------------------------- training
def diffusion_loss(model, x0, sched):
    """Pick a random step per image, add that much noise, and score the model's noise guess."""
    t = torch.randint(0, len(sched["betas"]), (x0.shape[0],), device=x0.device)
    xt, noise = q_sample(x0, t, sched)
    return F.mse_loss(model(xt, t), noise)


class EMA:
    """Exponential moving average of the weights. Sampling from it gives cleaner images."""

    def __init__(self, model, decay=0.995):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                self.shadow[k].copy_(v)

    def copy_to(self, model):
        model.load_state_dict(self.shadow)


# ---------------------------------------------------------------- sampling
@torch.no_grad()
def sample(model, sched, n=16, seed=None, keep=None, device="cpu"):
    """Start from pure noise and denoise step by step (DDPM ancestral sampling).

    keep: optional iterable of timesteps whose intermediate x_t should be returned.
    Returns (final images in [-1, 1], {t: x_t} for the requested steps).
    """
    gen = torch.Generator(device=device)
    if seed is not None:
        gen.manual_seed(seed)
    x = torch.randn(n, 1, IMG, IMG, generator=gen, device=device)
    keep = set(keep or [])
    snaps = {}
    Tn = len(sched["betas"])
    for t in reversed(range(Tn)):
        if t in keep:
            snaps[t] = x.clone()
        tt = torch.full((n,), t, device=device, dtype=torch.long)
        eps = model(x, tt)
        beta, alpha, sqrt_1m = sched["betas"][t], sched["alphas"][t], sched["sqrt_1m"][t]
        mean = (x - beta / sqrt_1m * eps) / alpha.sqrt()
        if t > 0:
            noise = torch.randn(x.shape, generator=gen, device=device)
            x = mean + sched["post_var"][t].sqrt() * noise
        else:
            x = mean
    if 0 in keep:
        snaps[0] = x.clone()
    return x.clamp(-1, 1), snaps


def to_numpy_images(x):
    """(N, 1, H, W) in [-1, 1] -> (N, H, W) in [0, 1]."""
    return ((x.squeeze(1).cpu().numpy() + 1) / 2).clip(0, 1)
