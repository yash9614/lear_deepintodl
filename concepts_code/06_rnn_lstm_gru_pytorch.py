# Demonstrates: RNN vs LSTM vs GRU, the forget-gate bias, gradient flow through time, and packed sequences.
# Related note: docs/DL_CONCEPTS_CHEATSHEET.md section 9 | docs/DL_MATH.md section 10 | docs/DL_DIAGRAMS.md diagrams 10 and 11
# Related interview Qs: A6.2-A6.4 (vanishing gradients, LSTM gates, GRU vs LSTM), B2.11 (forget-gate bias), B6.33 (packing), D3.26 (docs/DL_INTERVIEW_QUESTIONS.md)
"""
06 - RNN vs LSTM vs GRU in PyTorch on a long-range memory task.

Task: a sequence of random tokens; the label is the FIRST token. The model must
carry that information across the whole sequence, which is exactly where a
plain RNN suffers from vanishing gradients.
Training accuracy per cell type can vary with the seed and sequence length on CPU-sized
runs; the gradient-flow table printed at the end is the reliable signal.

Concepts: nn.Embedding, nn.RNN / nn.LSTM / nn.GRU with batch_first=True,
using the last hidden state, gradient clipping, parameter counts
(LSTM has 4 gate matrices, GRU 3, RNN 1), forget-gate bias init,
gradient flow through time, packed sequences for variable length.

Run:     python 06_rnn_lstm_gru_pytorch.py   (~10 s on CPU)
Expect:  gradient reaching t=0 is ~0 for the plain RNN, ~1e-23 for the GRU, but ~1e-3 for the LSTM with forget-bias 1.
Docs:    cheat sheet §9 | DL_MATH §10 | diagrams 10, 11 (see docs/README.md)
"""
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

torch.manual_seed(0)
import sys
VOCAB, N_CLASSES = 20, 4
SEQ_LEN = int(sys.argv[1]) if len(sys.argv) > 1 else 40   # try 80+ to make it much harder


def make_data(n):
    X = torch.randint(N_CLASSES, VOCAB, (n, SEQ_LEN))       # filler tokens
    y = torch.randint(0, N_CLASSES, (n,))
    X[:, 0] = y                                               # the answer sits at t = 0
    return X, y


class SeqClassifier(nn.Module):
    def __init__(self, cell="lstm", emb=16, hidden=64):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, emb)
        rnn_cls = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = rnn_cls(emb, hidden, batch_first=True)    # input (batch, time, features)
        self.head = nn.Linear(hidden, N_CLASSES)
        if cell == "lstm":                                   # common trick: forget-gate bias = 1
            for name, p in self.rnn.named_parameters():      # so the cell remembers by default
                if "bias" in name:
                    p.data[hidden:2 * hidden].fill_(1.0)     # gate order: input, forget, cell, output

    def forward(self, x):
        out, h = self.rnn(self.embed(x))                     # out: (B, T, H)
        return self.head(out[:, -1])                         # many-to-one: last time step


Xtr, ytr = make_data(3000)
Xte, yte = make_data(500)
for cell in ["rnn", "gru", "lstm"]:
    torch.manual_seed(0)
    model = SeqClassifier(cell)
    n_rnn = sum(p.numel() for p in model.rnn.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for epoch in range(10):
        model.train()
        for i in range(0, len(Xtr), 64):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(Xtr[i:i + 64]), ytr[i:i + 64])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # standard for recurrent nets
            opt.step()
    model.eval()
    with torch.no_grad():
        acc = (model(Xte).argmax(1) == yte).float().mean().item()
    print(f"{cell.upper():4s} recurrent params {n_rnn:6d} | test acc remembering token t=0 over {SEQ_LEN} steps: {acc:.3f}"
          f"  (chance = {1 / N_CLASSES:.2f})")

# --- Gradient flow through time (at initialization) ------------------------
# How much does the loss at the LAST step depend on the input at step t?
# For a plain tanh RNN the gradient norm decays roughly geometrically with distance.
print("\nGradient norm of loss w.r.t. the input embedding at step t (fresh, untrained models, T=100):")
T = 100
for cell in ["rnn", "gru", "lstm"]:
    torch.manual_seed(0)
    m = SeqClassifier(cell)
    x = torch.randint(0, VOCAB, (32, T))
    e = m.embed(x).detach().requires_grad_(True)
    out, _ = m.rnn(e)
    nn.functional.cross_entropy(m.head(out[:, -1]), torch.zeros(32, dtype=torch.long)).backward()
    g = e.grad.norm(dim=(0, 2))
    picks = [0, 25, 50, 75, 99]
    print(f"  {cell.upper():4s} " + "  ".join(f"t={t}: {g[t].item():.1e}" for t in picks))
print("  -> the smaller the value at t=0, the harder it is to learn long-range dependencies.")

# --- Variable-length batches: pack so padding is skipped --------------------
lstm = nn.LSTM(8, 16, batch_first=True)
batch = torch.randn(3, 5, 8)
lengths = torch.tensor([5, 3, 2])                            # real lengths; the rest is padding
packed = pack_padded_sequence(batch, lengths, batch_first=True, enforce_sorted=False)
_, (h_n, c_n) = lstm(packed)
print("\nPacked LSTM: h_n shape", tuple(h_n.shape), "= (num_layers, batch, hidden); "
      "h_n holds each sequence's state at its real last step, not at the padding.")
