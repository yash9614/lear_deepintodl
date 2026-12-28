# Demonstrates: a minimal GAN training loop, the non-saturating loss, detach(), and a mode-collapse check.
# Related note: docs/DL_CONCEPTS_CHEATSHEET.md section 20 | docs/DL_MATH.md section 15 | docs/DL_DIAGRAMS.md diagram 19
# Related interview Qs: A9.2 (GAN idea), B8.43-B8.44 (mode collapse, non-saturating loss), C1.10 and D4.28 (optimal discriminator) (docs/DL_INTERVIEW_QUESTIONS.md)
"""
10 - A minimal GAN that learns a 1-D bimodal distribution.

Concepts: generator G(z) vs discriminator D(x), the minimax game, the
non-saturating generator loss, alternating updates, detach() for the D step,
and mode collapse (watch whether both modes are produced).

Run:     python 10_gan_1d.py   (~10 s on CPU)
Expect:  generated samples match the two real modes with a ~50/50 split (no mode collapse).
Docs:    cheat sheet §20 | DL_MATH §15 | diagram 19 (see docs/README.md)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)


def real_batch(n):
    """Mixture of N(-2, 0.3) and N(+2, 0.3)."""
    mode = torch.randint(0, 2, (n, 1)).float()
    return (mode * 4 - 2) + 0.3 * torch.randn(n, 1)


Z = 4
G = nn.Sequential(nn.Linear(Z, 32), nn.LeakyReLU(0.2), nn.Linear(32, 32), nn.LeakyReLU(0.2), nn.Linear(32, 1))
D = nn.Sequential(nn.Linear(1, 32), nn.LeakyReLU(0.2), nn.Linear(32, 32), nn.LeakyReLU(0.2), nn.Linear(32, 1))  # logits
opt_g = torch.optim.Adam(G.parameters(), lr=1e-3, betas=(0.5, 0.999))
opt_d = torch.optim.Adam(D.parameters(), lr=1e-3, betas=(0.5, 0.999))
ones, zeros = torch.ones(128, 1), torch.zeros(128, 1)


def describe(x):
    left, right = (x < 0).float().mean().item(), (x >= 0).float().mean().item()
    return f"mean {x.mean():+.2f} std {x.std():.2f} | share left {left:.2f} right {right:.2f}"


for step in range(1, 3001):
    # 1) Discriminator: real -> 1, fake -> 0. detach() so this step doesn't update G.
    fake = G(torch.randn(128, Z)).detach()
    loss_d = F.binary_cross_entropy_with_logits(D(real_batch(128)), ones) + \
             F.binary_cross_entropy_with_logits(D(fake), zeros)
    opt_d.zero_grad(); loss_d.backward(); opt_d.step()

    # 2) Generator: non-saturating loss, i.e. maximize log D(G(z)) by labelling fakes as real.
    loss_g = F.binary_cross_entropy_with_logits(D(G(torch.randn(128, Z))), ones)
    opt_g.zero_grad(); loss_g.backward(); opt_g.step()

    if step % 1000 == 0:
        with torch.no_grad():
            print(f"step {step}: loss_D {loss_d.item():.3f} loss_G {loss_g.item():.3f} | fake: {describe(G(torch.randn(2000, Z)))}")

print(f"real data reference:                     {describe(real_batch(2000))}")
print("If the fake 'share left/right' is near 0/1, the generator collapsed to one mode (mode collapse).")
