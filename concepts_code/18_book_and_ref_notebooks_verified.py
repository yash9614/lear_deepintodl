# Demonstrates: reference-notebook parameter counts, sparse cross-entropy memory, the IMDB encoding fix, temperature/top-k, GroupNorm, sparse KL, GAN and VAE math.
# Related note: docs/REFERENCE_NOTEBOOKS_DEEP_DIVE.md | docs/pdf_notes/fundamentals_of_dl/
# Related interview Qs: D5.31-D5.40 (reference notebooks and book depth) (docs/DL_INTERVIEW_QUESTIONS.md)
"""
18 - Verified math and architectures from Fundamentals of Deep Learning & DL/ reference notebooks.

Checks:
1. Reference-notebook parameter counts & forward shapes in PyTorch:
   - Tabular ANN (churn & salary): 2,945 params
   - IMDB SimpleRNN: 1,313,025 params (Keras) vs PyTorch two-bias convention (+128)
   - Hamlet stacked LSTM (1,219,418 Keras; +1,000 PyTorch biases) & GRU (1,157,418 exact match!)
2. Hamlet to_categorical (472.9 MB) vs int64 sparse CE (0.20 MB) memory & exact loss equivalence.
3. IMDB +3 offset & OOV / vocab-overflow bug vs fixed encoder.
4. Temperature scaling (T=0.5, 1.0, 2.0) and top-k sampling entropy/support checks.
5. Book Ch. 4: Fast-Food Problem linear neuron + Delta Rule converging to true prices [3, 2, 1].
6. Book Ch. 7: Manual GroupNorm matching nn.GroupNorm at batch size 1 (where BatchNorm fails).
7. Book Ch. 8: Sparse autoencoder Bernoulli KL penalty KL(rho || rho_hat).
8. Book Ch. 10: Optimal GAN discriminator D*(x) and VAE closed-form Gaussian KL vs Monte Carlo.

Run:     python 18_book_and_ref_notebooks_verified.py   (~1 s on CPU)
Expect:  every assertion passes and "all checks passed" is printed.
Docs:    docs/REFERENCE_NOTEBOOKS_DEEP_DIVE.md | docs/pdf_notes/fundamentals_of_dl/04,07,08,10
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
rng = np.random.default_rng(0)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


print("== 1. Reference-notebook architectures & parameter counts ==")
ann = nn.Sequential(nn.Linear(12, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
assert n_params(ann) == 2945, n_params(ann)
assert ann(torch.randn(4, 12)).shape == (4, 1)
print(f"Tabular ANN params: {n_params(ann):,} (matches Keras 2,945)")

imdb_emb = nn.Embedding(10000, 128)
imdb_rnn = nn.RNN(128, 128, batch_first=True)
imdb_fc = nn.Linear(128, 1)
imdb_torch = n_params(imdb_emb) + n_params(imdb_rnn) + n_params(imdb_fc)
imdb_keras = 10000 * 128 + 128 * (128 + 128 + 1) + (128 * 1 + 1)
assert imdb_keras == 1313025
assert imdb_torch == imdb_keras + 128  # PyTorch nn.RNN has bias_ih + bias_hh
print(f"IMDB SimpleRNN params: Keras={imdb_keras:,}, PyTorch={imdb_torch:,} (embedding share={1280000/imdb_keras:.1%})")

hamlet_emb = nn.Embedding(4818, 100)
hamlet_fc = nn.Linear(100, 4818)
lstm1, lstm2 = nn.LSTM(100, 150, batch_first=True), nn.LSTM(150, 100, batch_first=True)
gru1, gru2 = nn.GRU(100, 150, batch_first=True), nn.GRU(150, 100, batch_first=True)
keras_lstm = 4818 * 100 + 4 * 150 * (100 + 150 + 1) + 4 * 100 * (150 + 100 + 1) + (100 * 4818 + 4818)
torch_lstm = n_params(hamlet_emb) + n_params(lstm1) + n_params(lstm2) + n_params(hamlet_fc)
keras_gru = 4818 * 100 + 3 * 150 * (100 + 150 + 2) + 3 * 100 * (150 + 100 + 2) + (100 * 4818 + 4818)
torch_gru = n_params(hamlet_emb) + n_params(gru1) + n_params(gru2) + n_params(hamlet_fc)
assert keras_lstm == 1219418
assert torch_lstm == keras_lstm + 4 * (150 + 100)  # extra bias vector per LSTM gate in PyTorch
assert keras_gru == torch_gru == 1157418
print(f"Hamlet LSTM: Keras={keras_lstm:,}, PyTorch={torch_lstm:,} | Hamlet GRU: Keras=PyTorch={torch_gru:,}")

print("\n== 2. to_categorical memory vs sparse CrossEntropyLoss ==")
n_seq, vocab = 25732, 4818
onehot_mb = n_seq * vocab * 4 / (1024 ** 2)
int64_mb = n_seq * 8 / (1024 ** 2)
assert abs(onehot_mb - 472.9) < 0.2 and abs(int64_mb - 0.196) < 0.01
logits = torch.randn(16, vocab)
targets = torch.randint(0, vocab, (16,))
ce_sparse = F.cross_entropy(logits, targets)
ce_onehot = -(F.one_hot(targets, vocab).float() * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
assert torch.allclose(ce_sparse, ce_onehot, atol=1e-6)
print(f"One-hot float32={onehot_mb:.1f} MB vs int64={int64_mb:.3f} MB ({onehot_mb/int64_mb:.0f}x smaller); loss diff={abs(ce_sparse-ce_onehot):.2e}")

print("\n== 3. IMDB +3 offset & OOV / vocab-overflow bug ==")
word_index = {"great": 80, "movie": 14, "obscureword": 45000}
buggy = [word_index.get(w, 2) + 3 for w in ["great", "unknownword", "obscureword"]]
assert buggy == [83, 5, 45003]  # unknown -> 5 (wrong!), rare -> 45003 (out of bounds!)
fixed = [1] + [word_index[w] + 3 if (w in word_index and word_index[w] + 3 < 10000) else 2
               for w in ["great", "unknownword", "obscureword"]]
assert fixed == [1, 83, 2, 2]
print(f"Buggy IDs={buggy} -> Fixed IDs={fixed}")

print("\n== 4. Temperature scaling & top-k sampling ==")
z = np.array([3.0, 2.0, 1.0, 0.5, -1.0])
def softmax_t(x, T):
    s = x / T
    e = np.exp(s - s.max())
    return e / e.sum()
entropies = {}
for T in (0.5, 1.0, 2.0):
    p = softmax_t(z, T)
    entropies[T] = float(-(p * np.log(p + 1e-12)).sum())
assert entropies[0.5] < entropies[1.0] < entropies[2.0]
# top-k (k=2) keeps only top 2 logits
k = 2
top_idx = np.argsort(z)[-k:]
p_topk = np.zeros_like(z)
p_topk[top_idx] = softmax_t(z[top_idx], 1.0)
assert np.isclose(p_topk.sum(), 1.0) and (p_topk > 0).sum() == k
print(f"Entropies: T=0.5->{entropies[0.5]:.3f}, T=1.0->{entropies[1.0]:.3f}, T=2.0->{entropies[2.0]:.3f}; top-2 probs={np.round(p_topk, 3)}")

print("\n== 5. Book Ch. 4: Fast-Food Problem (Delta Rule) ==")
true_prices = np.array([3.0, 2.0, 1.0])  # burger, fries, soda
meals = np.array([[2, 1, 1], [1, 2, 1], [3, 0, 2], [0, 3, 2], [1, 1, 3]], dtype=float)
totals = meals @ true_prices
w = np.zeros(3)
lr = 0.05
for _ in range(400):
    err = totals - meals @ w
    w += lr * (meals.T @ err) / len(meals)
assert np.allclose(w, true_prices, atol=1e-3), w
print(f"Learned prices={np.round(w, 4)} (true={true_prices})")

print("\n== 6. Book Ch. 7: GroupNorm at batch size 1 ==")
x_img = torch.randn(1, 4, 3, 3)  # N=1, C=4, H=3, W=3
gn = nn.GroupNorm(num_groups=2, num_channels=4, eps=1e-5, affine=False)
out_gn = gn(x_img)
# Manual GroupNorm: reshape (N, G, C//G, H, W) and normalize over (C//G, H, W)
xg = x_img.view(1, 2, 2, 3, 3)
mu = xg.mean(dim=(2, 3, 4), keepdim=True)
var = xg.var(dim=(2, 3, 4), unbiased=False, keepdim=True)
out_manual = ((xg - mu) / torch.sqrt(var + 1e-5)).view_as(x_img)
assert torch.allclose(out_gn, out_manual, atol=1e-6)
print(f"GroupNorm(G=2, C=4) at N=1 matches manual within {float((out_gn - out_manual).abs().max()):.2e}")

print("\n== 7. Book Ch. 8: Sparse Autoencoder Bernoulli KL penalty ==")
rho = 0.05
def bernoulli_kl(r, r_hat):
    return r * np.log(r / r_hat) + (1 - r) * np.log((1 - r) / (1 - r_hat))
assert np.isclose(bernoulli_kl(rho, rho), 0.0)
assert bernoulli_kl(rho, 0.40) > bernoulli_kl(rho, 0.10) > 0.0
print(f"KL(0.05 || 0.05)={bernoulli_kl(0.05, 0.05):.4f}, KL(0.05 || 0.10)={bernoulli_kl(0.05, 0.10):.4f}, KL(0.05 || 0.40)={bernoulli_kl(0.05, 0.40):.4f}")

print("\n== 8. Book Ch. 10: Optimal GAN discriminator & VAE closed-form KL ==")
p_data, p_g = 0.75, 0.25
d_star = p_data / (p_data + p_g)
assert np.isclose(d_star, 0.75)
# VAE KL(N(mu, sigma^2) || N(0, 1)) closed-form vs Monte Carlo
mu_v = torch.tensor([1.2, -0.7, 0.4])
logvar_v = torch.tensor([0.3, -0.5, 0.0])
kl_closed = -0.5 * torch.sum(1 + logvar_v - mu_v.pow(2) - logvar_v.exp())
std_v = torch.exp(0.5 * logvar_v)
eps = torch.randn(200000, 3)
z_mc = mu_v + std_v * eps
log_q = -0.5 * (((z_mc - mu_v) / std_v).pow(2) + logvar_v + np.log(2 * np.pi)).sum(dim=-1)
log_p = -0.5 * (z_mc.pow(2) + np.log(2 * np.pi)).sum(dim=-1)
kl_mc = (log_q - log_p).mean()
assert abs(float(kl_closed - kl_mc)) < 0.02, (kl_closed, kl_mc)
print(f"D*(x)={d_star:.2f} | VAE KL closed={float(kl_closed):.4f}, MC={float(kl_mc):.4f}")

print("\nall checks passed")
