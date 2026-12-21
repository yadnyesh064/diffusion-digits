"""Train the tiny diffusion model on handwritten digits.

    python train.py                       # ~6000 steps, a few minutes on a laptop CPU
    python train.py --steps 200           # quick smoke test
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from diffusion import EMA, T, UNet, diffusion_loss, load_digits_tensor, make_schedule


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="checkpoints/model.pt")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    x, _ = load_digits_tensor()
    sched = make_schedule(T)
    model = UNet()
    ema = EMA(model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{len(x)} images, {n_params:,} parameters, T={T}")

    history, running, start = [], 0.0, time.time()
    for step in range(1, args.steps + 1):
        lr = args.lr * 0.5 * (1 + math.cos(math.pi * step / args.steps))   # cosine decay
        for g in opt.param_groups:
            g["lr"] = lr
        batch = x[torch.randint(0, len(x), (args.batch,))]
        loss = diffusion_loss(model, batch, sched)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema.update(model)
        running += loss.item()
        if step % 100 == 0:
            history.append((step, running / 100))
            running = 0.0
        if step % 500 == 0 or step == args.steps:
            print(f"step {step:5d}  loss {history[-1][1]:.4f}  ({time.time() - start:.0f}s)", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ema.copy_to(model)
    torch.save({"model": model.state_dict(), "T": T, "history": history, "steps": args.steps}, out)
    out.with_suffix(".json").write_text(json.dumps({"history": history, "params": n_params, "T": T}))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
