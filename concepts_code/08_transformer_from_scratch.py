# Demonstrates: scaled dot-product attention, the causal mask, multi-head attention, sinusoidal positional encoding and a pre-norm encoder block.
# Related note: docs/DL_CONCEPTS_CHEATSHEET.md section 11 | docs/DL_MATH.md sections 11 and 12 | docs/DL_DIAGRAMS.md diagrams 13, 20, 27 and 28
# Related interview Qs: A7.1-A7.6 (attention, multi-head, masks, positional encodings), C1.5 (sqrt(d_k) scaling), C2.11 (implement attention), B7.34 (docs/DL_INTERVIEW_QUESTIONS.md)
"""
08 - Transformer building blocks from scratch.

Concepts: scaled dot-product attention, padding and causal masks, multi-head
attention (checked numerically against nn.MultiheadAttention), sinusoidal
positional encoding, pre-norm encoder block (LayerNorm, residuals, FFN), and a
tiny Transformer classifier trained on a task that needs token interactions.

Run:     python 08_transformer_from_scratch.py   (~6 s on CPU)
Expect:  our multi-head attention equals nn.MultiheadAttention; the tiny Transformer reaches ~100% test accuracy.
Docs:    cheat sheet §11 | DL_MATH §11, §12 | diagrams 13, 20, 27, 28 (see docs/README.md)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)


def scaled_dot_product_attention(q, k, v, mask=None):
    """q,k,v: (..., T, d). mask: True where attention is NOT allowed."""
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))     # (..., Tq, Tk)
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))
    weights = scores.softmax(dim=-1)
    return weights @ v, weights


# --- 1) Causal mask: token t may only look at tokens <= t ------------------
T = 5
causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
x = torch.randn(1, T, 8)
_, w = scaled_dot_product_attention(x, x, x, causal)
print("causal attention weights (upper triangle must be 0):")
print(w[0].numpy().round(2))


# --- 2) Multi-head attention -------------------------------------------------
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.dk = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)              # one matmul for Q, K, V
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        split = lambda t: t.view(B, T, self.h, self.dk).transpose(1, 2)   # (B, h, T, dk)
        y, w = scaled_dot_product_attention(split(q), split(k), split(v), mask)
        y = y.transpose(1, 2).reshape(B, T, D)                   # concat heads
        return self.out(y), w


mha = MultiHeadAttention(16, 4)
ref = nn.MultiheadAttention(16, 4, batch_first=True)
with torch.no_grad():                                           # copy weights so outputs must match
    ref.in_proj_weight.copy_(mha.qkv.weight); ref.in_proj_bias.copy_(mha.qkv.bias)
    ref.out_proj.weight.copy_(mha.out.weight); ref.out_proj.bias.copy_(mha.out.bias)
x = torch.randn(2, 7, 16)
ours, _ = mha(x)
theirs, _ = ref(x, x, x, need_weights=False)
print("\nour multi-head attention == nn.MultiheadAttention:", torch.allclose(ours, theirs, atol=1e-5))


# --- 3) Sinusoidal positional encoding --------------------------------------
def sinusoidal_pe(T, d):
    pos = torch.arange(T).unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
    pe = torch.zeros(T, d)
    pe[:, 0::2] = torch.sin(pos * div)                          # PE(pos, 2i)   = sin(pos / 10000^(2i/d))
    pe[:, 1::2] = torch.cos(pos * div)                          # PE(pos, 2i+1) = cos(pos / 10000^(2i/d))
    return pe


pe = sinusoidal_pe(50, 16)
print("positional encodings: shape", tuple(pe.shape), "| dot(pe[10], pe[11]) =",
      f"{(pe[10] @ pe[11]).item():.2f} > dot(pe[10], pe[40]) = {(pe[10] @ pe[40]).item():.2f} (nearby positions are similar)")


# --- 4) Encoder block + tiny classifier -------------------------------------
class EncoderBlock(nn.Module):
    """Pre-norm: x = x + MHA(LN(x)); x = x + FFN(LN(x))"""

    def __init__(self, d, heads, ff=64, p=0.1):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = MultiHeadAttention(d, heads)
        self.ffn = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.drop = nn.Dropout(p)

    def forward(self, x, mask=None):
        x = x + self.drop(self.attn(self.ln1(x), mask)[0])
        return x + self.drop(self.ffn(self.ln2(x)))


class TinyTransformer(nn.Module):
    def __init__(self, vocab, T, d=32, heads=4, layers=2, n_classes=2):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.register_buffer("pe", sinusoidal_pe(T, d))
        self.blocks = nn.ModuleList([EncoderBlock(d, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_classes)

    def forward(self, x):
        h = self.tok(x) + self.pe[: x.size(1)]
        for b in self.blocks:
            h = b(h)
        return self.head(self.ln(h)[:, -1])                      # read out the last token (it can attend to the first)


# Task: does the sequence contain the SAME token at the first and last position?
VOCAB, T = 8, 12


def make(n):
    x = torch.randint(0, VOCAB, (n, T))
    y = torch.randint(0, 2, (n,))
    x[y == 1, -1] = x[y == 1, 0]
    clash = (y == 0) & (x[:, -1] == x[:, 0])
    x[clash, -1] = (x[clash, 0] + 1) % VOCAB
    return x, y


Xtr, ytr = make(4000)
Xte, yte = make(1000)
model = TinyTransformer(VOCAB, T)
opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
for epoch in range(1, 13):
    model.train()
    for i in range(0, len(Xtr), 64):
        opt.zero_grad()
        loss = F.cross_entropy(model(Xtr[i:i + 64]), ytr[i:i + 64])
        loss.backward(); opt.step()
    if epoch % 3 == 0:
        model.eval()
        with torch.no_grad():
            acc = (model(Xte).argmax(1) == yte).float().mean().item()
        print(f"epoch {epoch}: loss {loss.item():.3f}  test acc {acc:.3f}")
