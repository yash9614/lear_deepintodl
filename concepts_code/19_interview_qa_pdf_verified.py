# Demonstrates: numerical checks for Interview Q&A Section D6: gradient flow, identical initialization, parameter counts, padding, dropout scaling, softmax + CE gradient.
# Related note: docs/DL_INTERVIEW_QUESTIONS.md Section D6 | docs/DL_DIAGRAMS.md diagrams 44-48
# Related interview Qs: D6.214-D6.237 (docs/DL_INTERVIEW_QUESTIONS.md)
"""
19 - Checks for interview Q&A Section D6 (2020 interview compilation, corrected).

Checks:
1. Vanishing gradients: gradient norm at the first layer of a deep stack,
   sigmoid vs ReLU (sigmoid saturates, so its gradient shrinks much faster).
2. Identical initialization: hidden units that start equal stay equal and get
   equal gradients; random initialization breaks the symmetry.
3. Parameter counts: conv layer, linear biases, LSTM 4*(m*h + h*h + 2*h) and
   GRU 3*(m*h + h*h + 2*h) in PyTorch (two bias vectors per gate).
4. Padding: valid vs same, and a 7x7 filter on a 5x5 input (needs padding).
5. Inverted dropout: kept units are scaled by 1/(1-p), so the mean is preserved
   and eval mode is the identity.
6. Softmax + cross-entropy gradient equals p - y (finite differences).
7. Dying ReLU: a unit negative for every input gets zero gradient; Leaky ReLU does not.
8. Convolution is translation-equivariant: shifting the input shifts the output.
9. Perplexity of a uniform model over V tokens is V.
10. GAN generator gradients: non-saturating loss vs minimax loss when D rejects fakes.
11. LSTM cell state vs hidden state: h = o * tanh(c), so |h| <= |tanh(c)|.

Run:     python 19_interview_qa_pdf_verified.py   (~5 s on CPU)
Expect:  every assertion passes and "all checks passed" is printed.
Docs:    docs/DL_INTERVIEW_QUESTIONS.md (Section D6, questions 214-237)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


print("== 1. Vanishing gradients: sigmoid vs tanh vs ReLU ==")
DEPTH, WIDTH = 10, 64


def first_layer_grad(act):
    torch.manual_seed(0)
    layers = []
    for _ in range(DEPTH):
        lin = nn.Linear(WIDTH, WIDTH)
        # Xavier-like scale keeps the forward signal comparable across activations
        nn.init.xavier_normal_(lin.weight)
        layers += [lin, act()]
    net = nn.Sequential(*layers)
    x = torch.randn(32, WIDTH)
    y = torch.randint(0, WIDTH, (32,))
    loss = F.cross_entropy(net(x), y)
    loss.backward()
    return layers[0].weight.grad.norm().item()


g_sig = first_layer_grad(nn.Sigmoid)
g_tanh = first_layer_grad(nn.Tanh)
g_relu = first_layer_grad(nn.ReLU)
print(f"first-layer grad norm, {DEPTH} layers: sigmoid {g_sig:.3e} | tanh {g_tanh:.3e} | ReLU {g_relu:.3e}")
assert g_sig < g_relu / 10, "sigmoid should vanish relative to ReLU"
print("(tanh is reported for reference; its derivative reaches 1 near zero, so it shrinks less than sigmoid)")

print("\n== 2. Identical initialization keeps units identical ==")


def hidden_rows_equal(identical):
    torch.manual_seed(1)
    net = nn.Sequential(nn.Linear(4, 6), nn.Tanh(), nn.Linear(6, 1))
    if identical:
        with torch.no_grad():
            net[0].weight.fill_(0.3)
            net[0].bias.fill_(0.1)
            # outgoing weights must be equal too, otherwise the units get different gradients
            net[2].weight.fill_(0.5)
    x, y = torch.randn(16, 4), torch.randn(16, 1)
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    for _ in range(5):
        opt.zero_grad()
        F.mse_loss(net(x), y).backward()
        opt.step()
    w = net[0].weight.detach()
    return torch.allclose(w, w[0:1].expand_as(w))


same_init = hidden_rows_equal(True)
rand_init = hidden_rows_equal(False)
print(f"all hidden units identical after 5 steps: identical init {same_init}, random init {rand_init}")
assert same_init and not rand_init

print("\n== 3. Parameter counts ==")
lin = nn.Linear(4, 8)
conv = nn.Conv2d(3, 8, kernel_size=3)
print(f"Linear(4, 8) biases: {lin.bias.numel()} | Conv2d(3, 8, 3) biases: {conv.bias.numel()} | conv params: {n_params(conv)}")
assert lin.bias.numel() == 8 and conv.bias.numel() == 8
assert n_params(conv) == 3 * 8 * 3 * 3 + 8

m, h = 20, 32
lstm = nn.LSTM(m, h)
gru = nn.GRU(m, h)
lstm_formula = 4 * (m * h + h * h + 2 * h)
gru_formula = 3 * (m * h + h * h + 2 * h)
print(f"LSTM({m}, {h}): {n_params(lstm)} = 4*(m*h + h*h + 2*h) = {lstm_formula}")
print(f"GRU({m}, {h}):  {n_params(gru)} = 3*(m*h + h*h + 2*h) = {gru_formula}")
assert n_params(lstm) == lstm_formula
assert n_params(gru) == gru_formula

print("\n== 4. Valid vs same padding, filter larger than input ==")
x = torch.randn(1, 1, 5, 5)
valid = nn.Conv2d(1, 1, 3, padding=0)(x).shape[-1]
same = nn.Conv2d(1, 1, 3, padding=1)(x).shape[-1]
big_p1 = nn.Conv2d(1, 1, 7, padding=1)(x).shape[-1]
big_same = nn.Conv2d(1, 1, 7, padding=3)(x).shape[-1]
print(f"5x5 input: 3x3 valid -> {valid}, 3x3 same -> {same}; 7x7 pad 1 -> {big_p1}, 7x7 same (pad 3) -> {big_same}")
assert (valid, same, big_p1, big_same) == (3, 5, 1, 5)
try:
    nn.Conv2d(1, 1, 7, padding=0)(x)
    raise AssertionError("valid 7x7 on 5x5 should fail")
except RuntimeError:
    print("7x7 valid on 5x5 raises RuntimeError, as expected")

print("\n== 5. Inverted dropout scaling ==")
p = 0.2
drop = nn.Dropout(p)
ones = torch.ones(200_000)
drop.train()
out = drop(ones)
kept = out[out != 0]
scale = kept.mean().item()
print(f"p={p}: kept units scaled to {scale:.4f} (1/(1-p) = {1/(1-p):.4f}); mean of output {out.mean():.4f}")
assert abs(scale - 1 / (1 - p)) < 1e-5
assert abs(out.mean().item() - 1) < 0.01
drop.eval()
assert torch.equal(drop(ones), ones)

print("\n== 6. Softmax + cross-entropy gradient is p - y ==")
logits = torch.randn(5, requires_grad=True)
target = torch.tensor(2)
loss = F.cross_entropy(logits.unsqueeze(0), target.unsqueeze(0))
loss.backward()
probs = F.softmax(logits.detach(), dim=0)
expected = probs - F.one_hot(target, 5).float()
print("autograd:", [round(v, 4) for v in logits.grad.tolist()])
print("p - y:   ", [round(v, 4) for v in expected.tolist()])
assert torch.allclose(logits.grad, expected, atol=1e-6)

print("\n== 7. Dying ReLU vs Leaky ReLU ==")
z = torch.tensor([-2.0, -0.5, -1.0], requires_grad=True)
F.relu(z).sum().backward()
relu_grad = z.grad.clone()
z2 = torch.tensor([-2.0, -0.5, -1.0], requires_grad=True)
F.leaky_relu(z2, negative_slope=0.01).sum().backward()
print(f"gradient on negative inputs: ReLU {relu_grad.tolist()} | Leaky ReLU {z2.grad.tolist()}")
assert torch.all(relu_grad == 0) and torch.all(z2.grad > 0)

print("\n== 8. Convolution is translation-equivariant ==")
img = torch.zeros(1, 1, 9, 9)
img[0, 0, 3, 3] = 1.0
conv = nn.Conv2d(1, 1, 3, padding=1, bias=False)
with torch.no_grad():
    y0 = conv(img)
    y1 = conv(torch.roll(img, shifts=1, dims=-1))
print("output peak moves with the input:", torch.equal(y1, torch.roll(y0, shifts=1, dims=-1)))
assert torch.allclose(y1, torch.roll(y0, shifts=1, dims=-1))
assert not torch.allclose(y1, y0), "equivariant, not invariant: the output changes"

print("\n== 9. Perplexity of a uniform model ==")
V = 50
uniform_logits = torch.zeros(8, V)
targets = torch.randint(0, V, (8,))
ce = F.cross_entropy(uniform_logits, targets).item()
ppl = math.exp(ce)
print(f"uniform over V={V}: cross-entropy {ce:.4f}, perplexity {ppl:.4f}")
assert abs(ppl - V) < 1e-4

print("\n== 10. GAN generator gradients when the discriminator rejects fakes ==")
d_fake = torch.tensor(0.01)  # D(G(z)) close to 0
# minimax generator loss log(1 - D): d/dD = -1/(1-D)
g_minimax = abs(-1 / (1 - d_fake.item()))
# non-saturating loss -log D: d/dD = -1/D
g_nonsat = abs(-1 / d_fake.item())
print(f"D(fake)={d_fake.item()}: |dL/dD| minimax {g_minimax:.3f} vs non-saturating {g_nonsat:.3f}")
assert g_nonsat > 50 * g_minimax

print("\n== 11. LSTM hidden state is a gated view of the cell state ==")
cell = nn.LSTMCell(4, 6)
xt = torch.randn(3, 4)
h, c = cell(xt)
# reconstruct gates to check h = o * tanh(c)
with torch.no_grad():
    gates = xt @ cell.weight_ih.T + cell.bias_ih + h * 0 @ cell.weight_hh.T + cell.bias_hh
    o = torch.sigmoid(gates.chunk(4, dim=1)[3])  # gate order: input, forget, candidate, output
    h_re = o * torch.tanh(c)
print("h equals o * tanh(c):", torch.allclose(h, h_re, atol=1e-6))
assert torch.allclose(h, h_re, atol=1e-6)
assert torch.all(h.abs() <= torch.tanh(c).abs() + 1e-6)

print("\nall checks passed")
