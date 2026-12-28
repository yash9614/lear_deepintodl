# Demonstrates: an encoder-decoder with additive (Bahdanau-style) attention, teacher forcing and greedy decoding.
# Related note: docs/DL_CONCEPTS_CHEATSHEET.md section 10 | docs/DL_MATH.md section 11 | docs/DL_DIAGRAMS.md diagram 12
# Related interview Qs: A7.10 (scaled dot-product vs Bahdanau), B6.29-B6.31 (teacher forcing, exposure bias, decoding) (docs/DL_INTERVIEW_QUESTIONS.md)
"""
07 - Encoder-decoder (seq2seq) with additive (Bahdanau-style) attention.

Task: reverse a sequence of digits, e.g. 3 1 4 1 5 -> 5 1 4 1 3.

Concepts: encoder GRU, decoder GRU, attention weights alpha = softmax(score),
context vector c = sum(alpha * h), teacher forcing, greedy decoding, and an
attention map you can read.

Run:     python 07_seq2seq_attention.py   (~10 s on CPU)
Expect:  ~98% exact-match on sequence reversal and a readable anti-diagonal attention map.
Docs:    cheat sheet §10 | DL_MATH §11 | diagram 12 (see docs/README.md)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
SOS, VOCAB, LEN, H = 10, 11, 6, 64                           # digits 0-9 plus a start token


def make_batch(n):
    src = torch.randint(0, 10, (n, LEN))
    return src, src.flip(1)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, 32)
        self.gru = nn.GRU(32, H, batch_first=True)

    def forward(self, src):
        out, h = self.gru(self.emb(src))                     # out: all states (B, T, H)
        return out, h


class AdditiveAttention(nn.Module):
    """score(s, h_i) = v^T tanh(W_s s + W_h h_i)"""

    def __init__(self):
        super().__init__()
        self.W_s, self.W_h, self.v = nn.Linear(H, H), nn.Linear(H, H), nn.Linear(H, 1)

    def forward(self, s, enc_out):
        scores = self.v(torch.tanh(self.W_s(s).unsqueeze(1) + self.W_h(enc_out))).squeeze(-1)  # (B, T)
        alpha = F.softmax(scores, dim=-1)
        context = torch.bmm(alpha.unsqueeze(1), enc_out).squeeze(1)                            # (B, H)
        return context, alpha


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, 32)
        self.attn = AdditiveAttention()
        self.gru = nn.GRUCell(32 + H, H)
        self.out = nn.Linear(2 * H, VOCAB)

    def step(self, tok, s, enc_out):
        context, alpha = self.attn(s, enc_out)
        s = self.gru(torch.cat([self.emb(tok), context], -1), s)
        return self.out(torch.cat([s, context], -1)), s, alpha


enc, dec = Encoder(), Decoder()
opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=3e-3)

for it in range(1, 801):
    src, tgt = make_batch(64)
    enc_out, h = enc(src)
    s, tok, loss = h.squeeze(0), torch.full((64,), SOS), 0.0
    for t in range(LEN):
        logits, s, _ = dec.step(tok, s, enc_out)
        loss = loss + F.cross_entropy(logits, tgt[:, t])
        tok = tgt[:, t]                                      # teacher forcing: feed the true token
    opt.zero_grad(); (loss / LEN).backward()
    nn.utils.clip_grad_norm_(list(enc.parameters()) + list(dec.parameters()), 1.0)
    opt.step()
    if it % 200 == 0:
        print(f"iter {it}: loss {loss.item() / LEN:.3f}")

# Greedy decoding (no teacher forcing) + attention map
with torch.no_grad():
    src, tgt = make_batch(500)
    enc_out, h = enc(src)
    s, tok, preds, alphas = h.squeeze(0), torch.full((500,), SOS), [], []
    for t in range(LEN):
        logits, s, a = dec.step(tok, s, enc_out)
        tok = logits.argmax(-1); preds.append(tok); alphas.append(a[0])
    preds = torch.stack(preds, 1)
    print(f"\nexact-match accuracy on 500 new sequences: {(preds == tgt).all(1).float().mean():.3f}")
    print("source :", src[0].tolist(), "\npredict:", preds[0].tolist())
    print("attention map (rows = output step, cols = input position); peaks should run along the anti-diagonal:")
    for row in torch.stack(alphas):
        print("  " + " ".join(f"{v:.2f}" for v in row.tolist()))
