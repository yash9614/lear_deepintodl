# Demonstrates: the score function, Langevin dynamics and denoising score matching in 1-D.
# Related note: docs/DL_CONCEPTS_CHEATSHEET.md section 27 | docs/DL_MATH.md section 20 | docs/DL_DIAGRAMS.md diagram 40 | docs/DIFFUSION_MODELS.md
# Related interview Qs: D4.29 (Langevin without the normalizing constant), D5.40 (ladder of noise levels), B8.45 (diffusion vs GANs and VAEs) (docs/DL_INTERVIEW_QUESTIONS.md)
"""
16 - Score functions, Langevin dynamics and denoising score matching in 1-D.

Concepts (Fundamentals of Deep Learning, ch. 10):
1. Langevin dynamics x <- x + eta * score(x) + sqrt(2 eta) * noise samples a bimodal density
   using only its score (here the exact score of a Gaussian mixture).
2. A small MLP learns the score of the noise-perturbed data by denoising score matching:
   target = -(x_noisy - x) / sigma^2.  Langevin sampling with the LEARNED score recovers the modes.

Run:     python 16_score_matching_and_langevin.py   (~5 s on CPU)
Expect:  both modes (-2 and 2) are found with the exact and the learned score; the mode weights are
         not recovered (a known limitation of Langevin dynamics on separated modes).
Docs:    cheat sheet §27 | DL_MATH §20 | diagram 40 | docs/pdf_notes/fundamentals_of_dl/10_generative_models.md
"""
import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
rng = np.random.default_rng(0)

MU = np.array([-2.0, 2.0])
SIG = 0.5
W = np.array([0.3, 0.7])  # mixture weights


def sample_data(n):
    comp = rng.choice(2, size=n, p=W)
    return rng.normal(MU[comp], SIG)


def exact_score(x):  # d/dx log p(x) for the mixture
    comps = W * np.exp(-0.5 * ((x[:, None] - MU) / SIG) ** 2) / SIG
    p = comps.sum(1)
    dp = (comps * (-(x[:, None] - MU) / SIG ** 2)).sum(1)
    return dp / p


def langevin(score_fn, n=4000, steps=500, eta=0.01):
    x = rng.normal(0, 4, n)
    for _ in range(steps):
        x = x + eta * score_fn(x) + np.sqrt(2 * eta) * rng.normal(size=n)
    return x


def summarize(tag, s):
    left = np.mean(s < 0)
    print(f"{tag:34s} mean={s.mean():5.2f} frac(x<0)={left:.2f} (target 0.30)  modes: "
          f"{np.mean(s[s < 0]):5.2f} / {np.mean(s[s >= 0]):4.2f} (target -2 / 2)")


data = sample_data(4000)
summarize("data", data)
summarize("Langevin, exact score", langevin(exact_score))
print("  -> the two MODES are found, but their relative WEIGHTS are not (0.30/0.70): the chain starts from N(0,4) and almost never hops")
print("     across the low-density gap, so mode weights come from where chains start. This is why practical score-based models")
print("     use several noise levels (annealed Langevin / diffusion).")

# denoising score matching: perturb data with Gaussian noise of std SIGMA_N, regress the score
SIGMA_N = 0.3
net = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))
opt = torch.optim.Adam(net.parameters(), lr=2e-3)
for step in range(2500):
    x = torch.tensor(sample_data(512), dtype=torch.float32)[:, None]
    eps = torch.randn_like(x)
    x_noisy = x + SIGMA_N * eps
    target = -(x_noisy - x) / SIGMA_N ** 2          # = -eps / sigma
    loss = ((net(x_noisy) - target) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 500 == 0:  # the loss floor is high: the target -eps/sigma contains irreducible noise (E[target^2] = 1/sigma^2 = 11.1)
        print(f"  dsm step {step:4d} loss {loss.item():.3f}")


def learned_score(x):
    with torch.no_grad():
        return net(torch.tensor(x, dtype=torch.float32)[:, None])[:, 0].numpy()


summarize("Langevin, learned score (DSM)", langevin(learned_score))
print("(The learned score is for the data blurred by sigma=0.3, so modes are slightly wider than the data.)")
