# Demonstrates: Xavier vs Kaiming initialization, vanishing/exploding gradients, and gradient clipping.
# Related note: docs/DL_CONCEPTS_CHEATSHEET.md section 15 | docs/DL_MATH.md section 13 | docs/DL_DIAGRAMS.md diagram 35
# Related interview Qs: B2.7-B2.10 (initialization, detecting vanishing/exploding gradients, clipping), C1.8 (Kaiming derivation), A2.8 (docs/DL_INTERVIEW_QUESTIONS.md)
"""
02 - Weight initialization, vanishing/exploding gradients, gradient clipping.

Concepts: why init scale matters, Xavier/Glorot vs Kaiming/He, sigmoid vs ReLU
in deep stacks, per-layer gradient norms, clip_grad_norm_.

Run:     python 02_weight_init_and_gradient_flow.py   (~2 s on CPU)
Expect:  per-layer gradient norms collapse with tiny weights or sigmoid, stay healthy with ReLU + Kaiming; clipping rescales the global norm to 1.
Docs:    cheat sheet §15 | DL_MATH §13 | diagram 35 (see docs/README.md)
"""
import torch
import torch.nn as nn

torch.manual_seed(0)
DEPTH, WIDTH = 20, 256
x = torch.randn(512, WIDTH)


def make_net(act, init):
    layers = []
    for _ in range(DEPTH):
        lin = nn.Linear(WIDTH, WIDTH)
        if init == "normal_1":              # naive: N(0, 1) -> explodes
            nn.init.normal_(lin.weight, 0, 1.0)
        elif init == "small_0.01":          # naive: tiny weights -> vanishes
            nn.init.normal_(lin.weight, 0, 0.01)
        elif init == "xavier":              # Var(w) = 2 / (fan_in + fan_out); for tanh/sigmoid
            nn.init.xavier_normal_(lin.weight)
        elif init == "kaiming":             # Var(w) = 2 / fan_in; for ReLU
            nn.init.kaiming_normal_(lin.weight, nonlinearity="relu")
        nn.init.zeros_(lin.bias)
        layers += [lin, act()]
    return nn.Sequential(*layers)


def report(act, init):
    net = make_net(act, init)
    out = net(x)
    out.pow(2).mean().backward()
    first = net[0].weight.grad.norm().item()
    last = net[-2].weight.grad.norm().item()
    print(f"{act.__name__:8s} + {init:10s} | output std {out.std().item():10.3e} | "
          f"grad norm first layer {first:10.3e} | last layer {last:10.3e}")


print(f"Deep MLP: {DEPTH} layers x {WIDTH} units\n")
for act, init in [(nn.Tanh, "normal_1"), (nn.Tanh, "small_0.01"), (nn.Tanh, "xavier"),
                  (nn.Sigmoid, "xavier"), (nn.ReLU, "small_0.01"), (nn.ReLU, "xavier"),
                  (nn.ReLU, "kaiming")]:
    report(act, init)

print("""
Read it like this:
- tiny weights  -> activations and first-layer gradients shrink toward 0 (vanishing)
- N(0,1)        -> tanh saturates (outputs pinned near +-1) and gradient norms swing by
                   orders of magnitude between layers (here they explode toward the input)
- sigmoid       -> derivative <= 0.25, so gradients shrink layer after layer
- ReLU + Kaiming keeps the signal scale roughly constant through depth
""")

# ---------------------------------------------------------------------------
# Gradient clipping: rescale the global gradient norm when it is too large.
# ---------------------------------------------------------------------------
torch.manual_seed(0)
net = nn.Sequential(*[m for _ in range(6) for m in (nn.Linear(WIDTH, WIDTH), nn.ReLU())])
for m in net:
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, 0, 0.2)    # ~3x too large per layer -> big but finite gradients
loss = net(x).pow(2).mean()
loss.backward()
total_before = nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
total_after = torch.sqrt(sum(p.grad.norm() ** 2 for p in net.parameters()))
print(f"Gradient clipping: global norm before {total_before:.3e}, after {total_after:.3f}")
print("Use it in the loop between loss.backward() and optimizer.step() (common for RNNs/Transformers).")
