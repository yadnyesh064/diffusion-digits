"""Sanity-check sample quality using distance to the real digits.

For every image we measure the distance to its nearest real digit:
  * real digits  -> nearest *other* real digit   (the natural spread of the data)
  * generated    -> nearest real digit           (should be similar, if samples look like real digits)
  * random noise -> nearest real digit           (should be far away)
We also check novelty: exact copies of training images would have distance ~0.
"""
import numpy as np
import torch
from sklearn.datasets import load_digits

from diffusion import UNet, make_schedule, sample, to_numpy_images


def nn_dist(a, ref, exclude_self=False):
    d = np.sqrt(((a[:, None, :] - ref[None, :, :]) ** 2).sum(-1))
    if exclude_self:
        np.fill_diagonal(d, np.inf)
    return d.min(1)


def main(n=400, ckpt_path="checkpoints/model.pt"):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = UNet(); model.load_state_dict(ckpt["model"]); model.eval()
    sched = make_schedule(ckpt["T"])

    real = load_digits().data / 16.0
    rng = np.random.default_rng(0)
    gen = to_numpy_images(sample(model, sched, n=n, seed=123)[0]).reshape(n, 64)
    noise = rng.random((n, 64))

    # real -> nearest *other* real image: ignore the zero distance to itself
    dmat = np.sqrt(((real[:n, None, :] - real[None, :, :]) ** 2).sum(-1))
    dmat[np.arange(n), np.arange(n)] = np.inf
    r = dmat.min(1)
    g = nn_dist(gen, real)
    z = nn_dist(noise, real)

    print(f"{'':>14} {'median':>7} {'mean':>7}   (distance to nearest real digit, lower = more digit-like)")
    for name, v in [("real digits", r), ("generated", g), ("random noise", z)]:
        print(f"{name:>14} {np.median(v):7.2f} {v.mean():7.2f}")
    print(f"generated images that are near-copies of a training image (distance < 0.5): {(g < 0.5).mean() * 100:.1f}%")
    print(f"mean pixel value  real {real.mean():.3f}  generated {gen.mean():.3f}")


if __name__ == "__main__":
    main()
