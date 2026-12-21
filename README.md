# Diffusion image generator

A tiny diffusion model (DDPM, the idea behind Stable Diffusion) that learns to **clean up noise**, and in doing so learns to **create handwritten digits out of pure static**. It is small enough to train on a laptop CPU in about 15 minutes.

![samples](figures/samples.png)

## The idea in three steps

**1. Ruin images on purpose (no training needed).** Over 400 tiny steps, add a little Gaussian noise each time until nothing is left.

```
q(x_t | x_{t-1}) = N( sqrt(1 - beta_t) * x_{t-1},  beta_t * I )
```

Because the noise is Gaussian you can jump straight to any step in one line:

```python
noise = torch.randn_like(x0)
xt = sqrt_ab[t] * x0 + sqrt_1m[t] * noise      # x_t = sqrt(abar_t) x_0 + sqrt(1 - abar_t) eps
```

![noising](figures/noising.png)

**2. Teach a small U-Net to reverse it.** At every step the network guesses the noise that was added. The loss is simply the gap between the real noise and its guess:

```python
t = torch.randint(0, T, (batch,))
xt, noise = q_sample(x0, t, sched)
loss = F.mse_loss(model(xt, t), noise)
```

**3. Generate.** Start from random static and apply the learned denoiser 400 times, from `t = 399` down to `t = 0`. A brand-new image appears step by step.

![denoising](figures/denoising.png)

## Run it

```bash
pip install -r requirements.txt

python train.py                # ~6000 steps, about 15-17 min on 2 CPU cores
python make_figures.py         # writes figures/*.png from checkpoints/model.pt
python evaluate.py             # numeric quality check
python -m pytest -q            # tests
```

`python train.py --steps 200` is a 30-second smoke test. A trained checkpoint is included in `checkpoints/model.pt`, so you can run `make_figures.py` straight away.

## What is in here

| File | Purpose |
|---|---|
| `diffusion.py` | Noise schedule, forward process, U-Net (1.98M params), loss, EMA weights, DDPM sampler |
| `train.py` | Training loop (AdamW, cosine learning rate, EMA) |
| `make_figures.py` | Noising grid, denoising trajectory, 16-sample grid, loss curve |
| `evaluate.py` | Nearest-neighbour quality check |
| `test_diffusion.py` | Tests for the schedule, closed-form noising, model shapes, sampling, training |

**Data:** scikit-learn's built-in handwritten digits (1,797 images, 8x8 pixels), so there is nothing to download. The same code works for pixel-art sprites: replace `load_digits_tensor()` with your own tensor in `[-1, 1]` and change `IMG` and the U-Net depth to fit.

## Results

Trained for 6,000 steps (about 17 minutes on 2 CPU cores). Training loss fell from about 0.11 to 0.065.

Quality check with `evaluate.py`, on 400 generated images, measuring the distance to the nearest real digit (lower means more digit-like):

| | median distance |
|---|---|
| real digit to its nearest *other* real digit | 1.02 |
| **generated** digit to nearest real digit | **0.95** |
| random noise to nearest real digit | 3.55 |

Only 0.5% of generated images are near-copies of a training image, and the average brightness matches the real data (0.305 vs 0.305). Samples are mostly recognizable digits, with the odd smudge: at 8x8 pixels and under 2M parameters that is expected.

## Notes and limits

- This check shows the samples look like the data and are not copies. It does not prove sample diversity is perfect, and it is a different thing from the usual FID score.
- The model is **unconditional**: it makes random digits, not "a 7" on request. Adding a class label as an extra input to the U-Net (plus classifier-free guidance) is the natural next step.
- Sampling uses all 400 steps. DDIM-style sampling can do it in about 40.
- Training is seeded (`--seed`) but CPU results can still differ slightly between machines.
