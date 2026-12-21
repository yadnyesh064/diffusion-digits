"""Make the three figures: noising grid, denoising trajectory, and 16 samples from scratch.

    python make_figures.py                  # uses checkpoints/model.pt, writes figures/*.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from diffusion import (T, UNet, load_digits_tensor, make_schedule, q_sample, sample,
                       to_numpy_images)

BG, FG = "#14181d", "#eef1f4"


def style(fig):
    fig.patch.set_facecolor(BG)


def show(ax, img):
    ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def noising_grid(path, seed=3):
    x, y = load_digits_tensor()
    sched = make_schedule(T)
    idx = int((y == 3).nonzero()[0])
    x0 = x[idx:idx + 1]
    steps = [0, 40, 100, 180, 260, 399]
    g = torch.Generator().manual_seed(seed)
    noise = torch.randn(x0.shape, generator=g)
    fig, axes = plt.subplots(2, 3, figsize=(6.4, 4.6))
    style(fig)
    fig.suptitle("adding noise, step by step", color=FG, fontsize=12, x=0.08, ha="left")
    for ax, t in zip(axes.ravel(), steps):
        xt, _ = q_sample(x0, torch.tensor([t]), sched, noise=noise)
        # show the raw values around the usual [-1, 1] range
        show(ax, ((xt.squeeze().numpy() + 1) / 2).clip(0, 1))
        ax.set_title(f"t = {t}", color="#9aa5b1", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=200, facecolor=BG)
    plt.close(fig)


def trajectory(model, sched, path, seed=7):
    steps = [399, 300, 200, 120, 60, 0]
    _, snaps = sample(model, sched, n=1, seed=seed, keep=steps)
    fig, axes = plt.subplots(1, 6, figsize=(8, 1.9))
    style(fig)
    for ax, t in zip(axes, steps):
        show(ax, to_numpy_images(snaps[t])[0].clip(0, 1))
        ax.set_title(f"t={t}", color="#9aa5b1", fontsize=8)
    fig.suptitle("pure noise in, new digits out", color=FG, fontsize=11, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(path, dpi=200, facecolor=BG)
    plt.close(fig)


def sample_grid(model, sched, path, seed=11):
    out, _ = sample(model, sched, n=16, seed=seed)
    imgs = to_numpy_images(out)
    fig, axes = plt.subplots(2, 8, figsize=(8, 2.3))
    style(fig)
    for ax, im in zip(axes.ravel(), imgs):
        show(ax, im)
    fig.suptitle("16 samples the model made from scratch", color=FG, fontsize=11, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=200, facecolor=BG)
    plt.close(fig)
    return imgs


def loss_curve(ckpt, path):
    h = np.array(ckpt["history"])
    fig, ax = plt.subplots(figsize=(6, 3))
    style(fig); ax.set_facecolor(BG)
    ax.plot(h[:, 0], h[:, 1], color="#6fe07a")
    ax.set_xlabel("training step", color=FG); ax.set_ylabel("noise-prediction MSE", color=FG)
    ax.tick_params(colors=FG)
    for s in ax.spines.values():
        s.set_color("#2b333d")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=BG)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/model.pt")
    p.add_argument("--out", default="figures")
    args = p.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.ckpt, map_location="cpu")
    model = UNet(); model.load_state_dict(ckpt["model"]); model.eval()
    sched = make_schedule(ckpt["T"])

    noising_grid(out / "noising.png")
    trajectory(model, sched, out / "denoising.png")
    sample_grid(model, sched, out / "samples.png")
    loss_curve(ckpt, out / "loss.png")
    print("wrote", sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()
