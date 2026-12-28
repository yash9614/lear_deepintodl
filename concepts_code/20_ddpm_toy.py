# Demonstrates: a tiny DDPM on a ring of 8 Gaussians: forward noising, noise-prediction loss and ancestral sampling.
# Related note: docs/DIFFUSION_MODELS.md | docs/DL_DIAGRAMS.md diagram 49
# Related interview Qs: D7.238-D7.239 (DDPM training and sampling), B8.45 (diffusion vs GANs and VAEs) (docs/DL_INTERVIEW_QUESTIONS.md)
"""
20 - A tiny DDPM (denoising diffusion probabilistic model) on 2-D toy data.

Concepts (docs/DIFFUSION_MODELS.md):
1. Forward process: x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps, with a linear
   beta schedule. Large t means almost pure noise.
2. A small MLP with a sinusoidal time embedding predicts the noise eps from (x_t, t).
3. Training loss: || eps - eps_theta(x_t, t) ||^2 (simple DDPM objective).
4. Ancestral sampling: start from x_T ~ N(0, I) and step down to x_0 with
   x_{t-1} = (x_t - beta_t / sqrt(1 - alpha_bar_t) * eps_theta(x_t, t)) / sqrt(alpha_t) + sigma_t * z.

The data is a mixture of 8 Gaussians on a ring, so a good sampler must recover all 8 modes.

Run:     python 20_ddpm_toy.py            (~5-10 s on CPU)
         python 20_ddpm_toy.py --steps 1500
Expect:  the noise-prediction loss falls well below its untrained value; generated points land on
         the ring, all 8 modes are covered, and the mode shares are close to uniform (1/8).
Docs:    docs/DIFFUSION_MODELS.md | docs/DL_DIAGRAMS.md (DDPM diagram) | Interview Q&A D7
"""
import argparse
import math
import time

import numpy as np
import torch
import torch.nn as nn

N_MODES = 8
RADIUS = 2.0
MODE_STD = 0.12


def make_data(n, rng):
    centres = np.stack(
        [RADIUS * np.cos(2 * np.pi * np.arange(N_MODES) / N_MODES),
         RADIUS * np.sin(2 * np.pi * np.arange(N_MODES) / N_MODES)], axis=1)
    idx = rng.integers(0, N_MODES, size=n)
    return centres[idx] + MODE_STD * rng.normal(size=(n, 2)), centres


def assign_modes(x, centres):
    d = ((x[:, None, :] - centres[None]) ** 2).sum(-1)
    nearest = d.argmin(1)
    on_ring = np.sqrt(d.min(1)) < 4 * MODE_STD  # within 4 std of the nearest centre
    return nearest, on_ring


class TimeMLP(nn.Module):
    def __init__(self, hidden=128, t_dim=32):
        super().__init__()
        self.t_dim = t_dim
        self.net = nn.Sequential(
            nn.Linear(2 + t_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 2),
        )

    def time_embed(self, t):
        half = self.t_dim // 2
        freqs = torch.exp(-math.log(1000.0) * torch.arange(half, device=t.device) / half)
        ang = t.float()[:, None] * freqs[None]
        return torch.cat([ang.sin(), ang.cos()], dim=1)

    def forward(self, x, t):
        return self.net(torch.cat([x, self.time_embed(t)], dim=1))


class Schedule:
    def __init__(self, T=200, beta_start=1e-4, beta_end=0.08):
        self.T = T
        self.beta = torch.linspace(beta_start, beta_end, T)
        self.alpha = 1.0 - self.beta
        self.alpha_bar = torch.cumprod(self.alpha, dim=0)

    def q_sample(self, x0, t, eps):
        ab = self.alpha_bar[t][:, None]
        return ab.sqrt() * x0 + (1 - ab).sqrt() * eps


@torch.no_grad()
def ancestral_sample(model, sch, n):
    x = torch.randn(n, 2)
    for t in reversed(range(sch.T)):
        tt = torch.full((n,), t, dtype=torch.long)
        eps = model(x, tt)
        mean = (x - sch.beta[t] / (1 - sch.alpha_bar[t]).sqrt() * eps) / sch.alpha[t].sqrt()
        if t > 0:
            x = mean + sch.beta[t].sqrt() * torch.randn_like(x)
        else:
            x = mean
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=3000, help="training steps")
    ap.add_argument("--T", type=int, default=200, help="diffusion steps")
    args = ap.parse_args()

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    start = time.time()

    data, centres = make_data(4096, rng)
    data_t = torch.tensor(data, dtype=torch.float32)
    sch = Schedule(T=args.T)
    model = TimeMLP()

    print("== 1. Forward noising ==")
    x0 = data_t[:2048]
    for t in (0, sch.T // 4, sch.T // 2, sch.T - 1):
        xt = sch.q_sample(x0, torch.full((len(x0),), t), torch.randn_like(x0))
        print(f"t={t:3d}: alpha_bar={sch.alpha_bar[t]:.4f}  mean |x_t| per dim std={xt.std():.3f}")
    assert sch.alpha_bar[-1] < 0.05, "the last step should be close to pure noise"

    print("\n== 2. Training: noise prediction ==")
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    losses = []
    bs = 256
    for step in range(args.steps):
        idx = torch.randint(0, len(data_t), (bs,))
        x0b = data_t[idx]
        t = torch.randint(0, sch.T, (bs,))
        eps = torch.randn_like(x0b)
        xt = sch.q_sample(x0b, t, eps)
        loss = ((eps - model(xt, t)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    first = float(np.mean(losses[:50]))
    last = float(np.mean(losses[-200:]))
    print(f"steps={args.steps}  mean loss first 50 steps: {first:.4f}  last 200 steps: {last:.4f}")
    for k in range(0, args.steps, max(1, args.steps // 6)):
        chunk = losses[k:k + max(1, args.steps // 6)]
        print(f"  steps {k:5d}-{k + len(chunk):5d}: mean loss {np.mean(chunk):.4f}")
    assert last < 0.8 * first, "loss should drop during training"

    print("\n== 3. Ancestral sampling ==")
    samples = ancestral_sample(model, sch, 2048).numpy()
    real = data[:2048]
    s_mode, s_on = assign_modes(samples, centres)
    r_mode, r_on = assign_modes(real, centres)
    s_share = np.bincount(s_mode[s_on], minlength=N_MODES) / max(1, s_on.sum())
    r_share = np.bincount(r_mode[r_on], minlength=N_MODES) / max(1, r_on.sum())
    print(f"data:    mean radius {np.linalg.norm(real, axis=1).mean():.3f}, on-ring share {r_on.mean():.3f}")
    print(f"samples: mean radius {np.linalg.norm(samples, axis=1).mean():.3f}, on-ring share {s_on.mean():.3f}")
    print("mode shares data:   ", np.round(r_share, 3).tolist())
    print("mode shares samples:", np.round(s_share, 3).tolist())
    covered = int((s_share > 0.02).sum())
    print(f"modes covered by samples (>2% each): {covered}/{N_MODES}")
    print(f"elapsed: {time.time() - start:.1f} s")
    assert s_on.mean() > 0.85, "most samples should land on the ring"
    assert covered == N_MODES, "all modes should be covered"
    print("\nall checks passed")


if __name__ == "__main__":
    main()
