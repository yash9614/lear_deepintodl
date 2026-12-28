# Demonstrates: BatchNorm vs LayerNorm (manual vs nn), running statistics, train/eval behaviour, and inverted dropout.
# Related note: docs/DL_CONCEPTS_CHEATSHEET.md sections 6 and 17 | docs/DL_MATH.md sections 8 and 13 | docs/DL_DIAGRAMS.md diagrams 22 and 26
# Related interview Qs: A3.1, A3.3, A3.7 (Dropout, BatchNorm, train vs eval), B4.18 (BatchNorm vs LayerNorm), B4.20 (pre-norm vs post-norm), D1.7 (inverted dropout) (docs/DL_INTERVIEW_QUESTIONS.md)
"""
04 - BatchNorm vs LayerNorm vs Dropout: what they compute and how train/eval mode changes them.

Concepts: manual BatchNorm and LayerNorm checked against nn modules, running
statistics, why model.eval() matters, inverted dropout scaling, and a quick
training comparison of a deep MLP with and without normalization.

Run:     python 04_batchnorm_layernorm_dropout.py   (~3 s on CPU)
Expect:  manual BatchNorm/LayerNorm match the nn modules; the 8-layer MLP trains far better with normalization.
Docs:    cheat sheet §6, §17 | DL_MATH §8, §13 | diagrams 22, 26 (see docs/README.md)
"""
import torch
import torch.nn as nn

torch.manual_seed(0)
x = torch.randn(8, 4) * 3 + 5          # batch of 8 samples, 4 features

# --- BatchNorm: normalize each FEATURE over the BATCH dimension -------------
bn = nn.BatchNorm1d(4)
bn.train()
manual_bn = (x - x.mean(0)) / torch.sqrt(x.var(0, unbiased=False) + bn.eps)
print("BatchNorm matches manual (train mode):", torch.allclose(bn(x), manual_bn, atol=1e-5))
print("running_mean after 1 batch (momentum 0.1):", bn.running_mean.numpy().round(3))
bn.eval()   # eval uses running stats, so output for one sample no longer depends on the batch
print("Eval-mode output uses running stats -> differs from train-mode output:",
      not torch.allclose(bn(x), manual_bn, atol=1e-3))

# --- LayerNorm: normalize each SAMPLE over its FEATURES ---------------------
ln = nn.LayerNorm(4)
manual_ln = (x - x.mean(1, keepdim=True)) / torch.sqrt(x.var(1, unbiased=False, keepdim=True) + ln.eps)
print("LayerNorm matches manual:", torch.allclose(ln(x), manual_ln, atol=1e-5))
print("LayerNorm is identical in train and eval (no running stats) -> used in Transformers/RNNs\n")

# --- Dropout: inverted dropout scales survivors by 1/(1-p) in training ------
drop = nn.Dropout(p=0.5)
ones = torch.ones(1, 10)
drop.train(); print("Dropout train:", drop(ones).numpy())
drop.eval();  print("Dropout eval: ", drop(ones).numpy(), "(identity)\n")


# --- Training comparison ----------------------------------------------------
def make(norm):
    layers, d = [], 20
    for _ in range(8):
        layers.append(nn.Linear(d, 64))
        if norm == "batchnorm":
            layers.append(nn.BatchNorm1d(64))
        elif norm == "layernorm":
            layers.append(nn.LayerNorm(64))
        layers.append(nn.ReLU()); d = 64
    layers.append(nn.Linear(64, 2))
    return nn.Sequential(*layers)


X = torch.randn(2000, 20)
y = ((X[:, :5].sum(1) * X[:, 5:10].sum(1)) > 0).long()
for norm in ["none", "batchnorm", "layernorm"]:
    torch.manual_seed(0)
    model = make(norm)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    for epoch in range(15):
        model.train()
        for i in range(0, 1600, 64):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(X[i:i + 64]), y[i:i + 64])
            loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        acc = (model(X[1600:]).argmax(1) == y[1600:]).float().mean().item()
    print(f"8-layer MLP, norm={norm:9s} -> val acc after 15 epochs: {acc:.3f}")
