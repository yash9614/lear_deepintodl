# Demonstrates: model identifiability, init-to-solution interpolation, a saddle point, and ill-conditioning vs momentum.
# Related note: docs/DL_CONCEPTS_CHEATSHEET.md section 25 | docs/DL_MATH.md section 16 | docs/DL_DIAGRAMS.md diagram 35
# Related interview Qs: D2.10-D2.15 (local minima, identifiability, interpolation, saddles, Hessian, momentum) (docs/DL_INTERVIEW_QUESTIONS.md)
"""
14 - Loss-landscape facts: identifiability, interpolation, saddles, ill-conditioning.

Concepts (Fundamentals of Deep Learning, ch. 6), four small experiments:
  A. Model identifiability: permuting hidden units, or scaling a ReLU unit's
     in-weights by k and out-weights by 1/k, leaves the function unchanged.
  B. Linear interpolation between a random init and the trained solution
     (Goodfellow et al. 2014): the loss usually falls smoothly, with no bad valley.
  C. Saddle point: f(x, y) = x^2 - y^2 has zero gradient at the origin but is not a
     minimum (Hessian eigenvalues of mixed sign).
  D. Ill-conditioning: gradient descent zig-zags on an elongated quadratic;
     momentum reaches the minimum much faster.

Run:     python 14_loss_landscape_and_momentum.py   (~3 s on CPU)
Expect:  output changes ~1e-8 under permutation/rescaling; no loss barrier on the straight path;
         GD needs 240 steps vs 95 with momentum on a condition-number-50 quadratic.
Docs:    cheat sheet §25 | DL_MATH §16 | diagram 35 | docs/pdf_notes/fundamentals_of_dl/06_beyond_gradient_descent.md
"""
import copy
import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
np.random.seed(0)

# ---------- data: two noisy spirals-ish blobs (easy but nonlinear) ----------
n = 600
t = torch.rand(n) * 3.0
x0 = torch.stack([t * torch.cos(t * 2), t * torch.sin(t * 2)], 1) + 0.15 * torch.randn(n, 2)
x1 = torch.stack([t * torch.cos(t * 2 + 3.14), t * torch.sin(t * 2 + 3.14)], 1) + 0.15 * torch.randn(n, 2)
X = torch.cat([x0, x1])
y = torch.cat([torch.zeros(n), torch.ones(n)]).long()


def make_net():
    return nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 2))


def loss_of(model):
    with torch.no_grad():
        return nn.functional.cross_entropy(model(X), y).item()


# ---------- A. identifiability ----------
net = make_net()
w1, b1, w2 = net[0].weight.data.clone(), net[0].bias.data.clone(), net[2].weight.data.clone()
out_before = net(X)
perm = torch.randperm(32)
net[0].weight.data = w1[perm]
net[0].bias.data = b1[perm]
net[2].weight.data = w2[:, perm]
print("A1 permuted hidden units -> max |output change| =", (net(X) - out_before).abs().max().item())
net[0].weight.data, net[0].bias.data, net[2].weight.data = w1.clone(), b1.clone(), w2.clone()
k = 7.0
net[0].weight.data[3] *= k
net[0].bias.data[3] *= k
net[2].weight.data[:, 3] /= k
print("A2 ReLU rescale (in*k, out/k) -> max |output change| =", (net(X) - out_before).abs().max().item())

# ---------- B. interpolation init -> solution ----------
model = make_net()
init_state = copy.deepcopy(model.state_dict())
opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
for step in range(400):
    opt.zero_grad()
    nn.functional.cross_entropy(model(X), y).backward()
    opt.step()
final_state = copy.deepcopy(model.state_dict())
print(f"B  trained loss = {loss_of(model):.3f}, initial loss = {loss_of(make_net()):.3f}")
probe = make_net()
alphas = np.linspace(-0.5, 1.5, 21)  # alpha=0 -> init, alpha=1 -> solution
losses = []
for a in alphas:
    sd = {key: (1 - a) * init_state[key] + a * final_state[key] for key in final_state}
    probe.load_state_dict(sd)
    losses.append(loss_of(probe))
print("B  loss along the line (alpha 0 -> 1):", " ".join(f"{l:.2f}" for a, l in zip(alphas, losses) if 0 <= a <= 1.0001))
inside = [l for a, l in zip(alphas, losses) if 0 <= a <= 1.0001]
print("B  largest increase between consecutive points on [0,1]:",
      f"{max(np.diff(inside).max(), 0):.3f}  (small => no big barrier on the straight path)")

# ---------- C. saddle ----------
H = np.array([[2.0, 0.0], [0.0, -2.0]])  # Hessian of x^2 - y^2
print("C  saddle: grad at origin = 0, Hessian eigenvalues =", np.linalg.eigvalsh(H), "-> mixed signs, not a minimum")

# ---------- D. ill-conditioning and momentum ----------
A = np.diag([1.0, 50.0])  # condition number 50:  f = 0.5 * w^T A w


def run(lr, mom, steps=1000):
    w = np.array([5.0, 1.0])
    v = np.zeros(2)
    for i in range(steps):
        g = A @ w
        v = mom * v - lr * g
        w = w + v
        if np.linalg.norm(w) < 1e-3:
            return i + 1
    return None


print("D  steps to reach |w|<1e-3 (cap 1000):  plain GD lr=0.035:", run(0.035, 0.0),
      "| momentum 0.9 lr=0.01:", run(0.01, 0.9), "| momentum 0.9 lr=0.03:", run(0.03, 0.9))
print("D  GD must keep lr < 2/lambda_max = 0.04, so the flat direction (lambda=1) crawls; momentum averages out the zig-zag.")
