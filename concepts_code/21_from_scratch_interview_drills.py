# Demonstrates: ten from-scratch interview coding drills in NumPy (attention, multi-head attention, LayerNorm, training loop, LoRA, backprop, LR schedule, calibration, focal loss, stable softmax).
# Related note: docs/CODING_DRILLS_FROM_SCRATCH.md | docs/DL_MATH.md sections 5, 6, 8 and 11 | docs/EVALUATION_BEYOND_ACCURACY.md
# Related interview Qs: C2.11-C2.13, C2.15 (attention, training loop, stable softmax, LoRA), B4.18 (LayerNorm), B3.14 (warmup), B9.50 (calibration), B9.46 (imbalance) (docs/DL_INTERVIEW_QUESTIONS.md)
"""
21 - From-scratch interview coding drills (NumPy only, no downloads, nothing written to disk).

Ten small drills that interviewers ask you to write on a whiteboard or in a shared editor.
Each drill implements the idea from scratch, checks it against an independent reference
(a finite-difference gradient, a closed form, or a brute-force loop), and prints shapes,
parameter counts and the time/memory complexity to say out loud.

Drills
 1. Scaled dot-product attention with a causal mask
 2. Multi-head self-attention
 3. LayerNorm forward pass (and how it differs from BatchNorm)
 4. A clean training loop: forward, loss, zero_grad, backward, grad clipping, step, eval mode
 5. LoRA linear layer: forward, trainable-parameter count, weight merge
 6. Backprop through a 2-layer MLP with numerically stable softmax + cross-entropy
 7. Cosine annealing learning-rate schedule with linear warmup
 8. Temperature scaling and Expected Calibration Error (ECE)
 9. Focal loss and class-weighted binary cross-entropy for imbalanced data
10. Numerically stable softmax and log-softmax

The guide with prompts, hints and complexity notes is docs/CODING_DRILLS_FROM_SCRATCH.md.

Run:     python 21_from_scratch_interview_drills.py   (~2 s on CPU, NumPy only)
Expect:  every drill prints PASS and the script ends with "all 10 drills passed".
Docs:    docs/CODING_DRILLS_FROM_SCRATCH.md | DL_MATH §5, §6, §8, §11 | Interview Q&A C2
"""
import math

import numpy as np

RESULTS = []


def report(number, name, detail):
    RESULTS.append(name)
    print(f"PASS  Drill {number:>2}: {name:<52} {detail}")


# ---------------------------------------------------------------- helpers
def softmax(x, axis=-1):
    """Stable softmax: subtract the max before exponentiating."""
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def log_softmax(x, axis=-1):
    """Stable log-softmax: x - max - log(sum(exp(x - max)))."""
    z = x - np.max(x, axis=axis, keepdims=True)
    return z - np.log(np.sum(np.exp(z), axis=axis, keepdims=True))


def one_hot(y, k):
    out = np.zeros((y.shape[0], k))
    out[np.arange(y.shape[0]), y] = 1.0
    return out


def sigmoid(z):
    # stable: avoids overflow for large |z|
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


# ---------------------------------------------------------------- drill 1
def scaled_dot_product_attention(q, k, v, mask=None):
    """q: (..., n_q, d_k), k: (..., n_k, d_k), v: (..., n_k, d_v). mask True = blocked."""
    d_k = q.shape[-1]
    scores = q @ np.swapaxes(k, -1, -2) / math.sqrt(d_k)       # (..., n_q, n_k)
    if mask is not None:
        scores = np.where(mask, -1e9, scores)
    weights = softmax(scores, axis=-1)
    return weights @ v, weights


def causal_mask(n):
    """True above the diagonal: position i may not look at positions j > i."""
    return np.triu(np.ones((n, n), dtype=bool), k=1)


def drill_1(rng):
    b, n, d = 2, 6, 8
    q, k, v = (rng.normal(size=(b, n, d)) for _ in range(3))
    out, w = scaled_dot_product_attention(q, k, v)
    assert out.shape == (b, n, d) and w.shape == (b, n, n)
    assert np.allclose(w.sum(axis=-1), 1.0)
    # reference: explicit loops over queries and keys
    ref = np.zeros_like(out)
    for bi in range(b):
        for i in range(n):
            s = np.array([q[bi, i] @ k[bi, j] / math.sqrt(d) for j in range(n)])
            p = np.exp(s - s.max()); p /= p.sum()
            ref[bi, i] = sum(p[j] * v[bi, j] for j in range(n))
    assert np.allclose(out, ref)
    cout, cw = scaled_dot_product_attention(q, k, v, causal_mask(n))
    assert np.allclose(np.triu(cw, k=1), 0.0)                  # no attention to the future
    assert np.allclose(cout[:, 0], v[:, 0])                    # first token only sees itself
    # causality: changing a future token must not change earlier outputs
    v2 = v.copy(); v2[:, -1] += 5.0
    cout2, _ = scaled_dot_product_attention(q, k, v2, causal_mask(n))
    assert np.allclose(cout[:, :-1], cout2[:, :-1])
    report(1, "scaled dot-product attention + causal mask",
           f"out {out.shape}, weights {w.shape}; time O(n^2 d), memory O(n^2)")


# ---------------------------------------------------------------- drill 2
class MultiHeadSelfAttention:
    """X: (B, n, d_model). Heads split d_model into h parts of d_k = d_model / h."""

    def __init__(self, d_model, n_heads, rng):
        assert d_model % n_heads == 0
        self.h, self.d_model = n_heads, d_model
        self.d_k = d_model // n_heads
        scale = 1.0 / math.sqrt(d_model)
        self.Wq, self.Wk, self.Wv, self.Wo = (rng.normal(scale=scale, size=(d_model, d_model)) for _ in range(4))

    def split(self, x):
        b, n, _ = x.shape
        return x.reshape(b, n, self.h, self.d_k).transpose(0, 2, 1, 3)   # (B, h, n, d_k)

    def merge(self, x):
        b, h, n, dk = x.shape
        return x.transpose(0, 2, 1, 3).reshape(b, n, h * dk)

    def __call__(self, x, mask=None):
        q, k, v = self.split(x @ self.Wq), self.split(x @ self.Wk), self.split(x @ self.Wv)
        heads, w = scaled_dot_product_attention(q, k, v, mask)
        return self.merge(heads) @ self.Wo, w

    def n_params(self):
        return sum(p.size for p in (self.Wq, self.Wk, self.Wv, self.Wo))


def drill_2(rng):
    b, n, d, h = 3, 5, 16, 4
    mha = MultiHeadSelfAttention(d, h, rng)
    x = rng.normal(size=(b, n, d))
    out, w = mha(x, causal_mask(n))
    assert out.shape == (b, n, d) and w.shape == (b, h, n, n)
    assert np.allclose(np.triu(w, k=1), 0.0)
    # reference: run each head separately with its own slice of the projections
    dk = d // h
    heads = []
    for i in range(h):
        sl = slice(i * dk, (i + 1) * dk)
        o, _ = scaled_dot_product_attention(x @ mha.Wq[:, sl], x @ mha.Wk[:, sl], x @ mha.Wv[:, sl], causal_mask(n))
        heads.append(o)
    ref = np.concatenate(heads, axis=-1) @ mha.Wo
    assert np.allclose(out, ref)
    assert mha.n_params() == 4 * d * d
    report(2, "multi-head self-attention",
           f"out {out.shape}, per-head weights {w.shape}, params 4*d^2 = {mha.n_params()}; time O(n^2 d + n d^2)")


# ---------------------------------------------------------------- drill 3
def layer_norm(x, gamma, beta, eps=1e-5):
    """Normalize each sample over its feature axis (the last axis)."""
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)            # population variance, as in nn.LayerNorm
    return gamma * (x - mu) / np.sqrt(var + eps) + beta, mu, var


def batch_norm_train(x, gamma, beta, eps=1e-5):
    """Normalize each feature over the batch axis (axis 0) for comparison."""
    mu = x.mean(axis=0, keepdims=True)
    var = x.var(axis=0, keepdims=True)
    return gamma * (x - mu) / np.sqrt(var + eps) + beta


def drill_3(rng):
    b, d = 4, 6
    x = rng.normal(loc=3.0, scale=2.0, size=(b, d))
    gamma, beta = np.ones(d), np.zeros(d)
    y, _, _ = layer_norm(x, gamma, beta)
    assert y.shape == x.shape
    assert np.allclose(y.mean(axis=-1), 0.0, atol=1e-6) and np.allclose(y.var(axis=-1), 1.0, atol=1e-3)
    # LayerNorm is per sample: changing one row leaves the other rows untouched
    x2 = x.copy(); x2[0] += 10.0
    y2, _, _ = layer_norm(x2, gamma, beta)
    assert np.allclose(y[1:], y2[1:])
    # BatchNorm is per feature across the batch: changing one row changes the others
    bn, bn2 = batch_norm_train(x, gamma, beta), batch_norm_train(x2, gamma, beta)
    assert not np.allclose(bn[1:], bn2[1:])
    assert np.allclose(bn.mean(axis=0), 0.0, atol=1e-6)
    # affine parameters restore scale and shift
    g, t = rng.normal(size=d), rng.normal(size=d)
    ya, _, _ = layer_norm(x, g, t)
    assert np.allclose(ya, y * g + t)
    # LayerNorm works the same for batch size 1; BatchNorm over the batch does not
    y1, _, _ = layer_norm(x[:1], gamma, beta)
    assert np.allclose(y1, y[:1])
    report(3, "LayerNorm forward (vs BatchNorm)",
           f"in/out {x.shape}; per-sample mean 0, var 1; O(B n d) time, no batch dependence")


# ---------------------------------------------------------------- drill 4
class NumpyMLP:
    """2-layer MLP: Linear -> ReLU -> Linear, with manual gradients and inverted dropout."""

    def __init__(self, d_in, d_hidden, d_out, rng, p_drop=0.2):
        self.W1 = rng.normal(scale=math.sqrt(2 / d_in), size=(d_in, d_hidden)); self.b1 = np.zeros(d_hidden)
        self.W2 = rng.normal(scale=math.sqrt(1 / d_hidden), size=(d_hidden, d_out)); self.b2 = np.zeros(d_out)
        self.p = p_drop
        self.training = True

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2]

    def forward(self, x, rng=None):
        self.x = x
        self.z1 = x @ self.W1 + self.b1
        self.h = np.maximum(self.z1, 0.0)
        if self.training and self.p > 0:
            self.mask = (rng.random(self.h.shape) >= self.p) / (1.0 - self.p)
            self.hd = self.h * self.mask
        else:
            self.hd = self.h                                   # eval: dropout is the identity
        return self.hd @ self.W2 + self.b2                     # logits

    def backward(self, logits, y):
        n = y.shape[0]
        dlogits = (softmax(logits) - one_hot(y, logits.shape[1])) / n
        gW2 = self.hd.T @ dlogits; gb2 = dlogits.sum(0)
        dh = dlogits @ self.W2.T
        if self.training and self.p > 0:
            dh = dh * self.mask
        dz1 = dh * (self.z1 > 0)
        gW1 = self.x.T @ dz1; gb1 = dz1.sum(0)
        return [gW1, gb1, gW2, gb2]

    def train(self):
        self.training = True

    def eval(self):
        self.training = False


def clip_grad_norm(grads, max_norm):
    total = math.sqrt(sum(float((g ** 2).sum()) for g in grads))
    if total > max_norm:
        grads = [g * (max_norm / (total + 1e-12)) for g in grads]
    return grads, total


def drill_4(rng):
    # synthetic 3-class problem: three Gaussian blobs
    centers = np.array([[0, 0], [3, 3], [0, 3]], dtype=float)
    y = rng.integers(0, 3, size=600)
    X = centers[y] + rng.normal(scale=0.8, size=(600, 2))
    Xtr, ytr, Xva, yva = X[:450], y[:450], X[450:], y[450:]
    model = NumpyMLP(2, 32, 3, rng, p_drop=0.2)
    lr, batch, max_norm, epochs = 0.1, 64, 1.0, 30
    history, clipped_steps = [], 0
    for epoch in range(epochs):
        model.train()                                          # dropout ON
        order = rng.permutation(len(Xtr))
        for start in range(0, len(Xtr), batch):
            idx = order[start:start + batch]
            logits = model.forward(Xtr[idx], rng)              # 1. forward
            # 2. loss (for logging): stable cross-entropy
            loss = -log_softmax(logits)[np.arange(len(idx)), ytr[idx]].mean()
            grads = model.backward(logits, ytr[idx])           # 3. backward (zero_grad is implicit:
            grads, gnorm = clip_grad_norm(grads, max_norm)     #    gradients are recomputed, not accumulated)
            clipped_steps += gnorm > max_norm
            for p, g in zip(model.params(), grads):            # 4. optimizer step (SGD)
                p -= lr * g
        model.eval()                                           # dropout OFF for validation
        val_logits = model.forward(Xva)
        val_acc = (val_logits.argmax(1) == yva).mean()
        history.append((loss, val_acc))
    # eval mode is deterministic; train mode with dropout is not
    model.eval()
    a, b_ = model.forward(Xva), model.forward(Xva)
    assert np.array_equal(a, b_)
    model.train()
    t1, t2 = model.forward(Xva, rng), model.forward(Xva, rng)
    assert not np.array_equal(t1, t2)
    model.eval()
    assert history[-1][0] < history[0][0]
    assert history[-1][1] > 0.9
    # clipping really caps the norm and keeps the direction
    big = [np.array([3.0, 4.0])]
    c, n0 = clip_grad_norm(big, 1.0)
    assert np.isclose(n0, 5.0) and np.isclose(np.linalg.norm(c[0]), 1.0)
    report(4, "clean training loop with clipping and eval mode",
           f"train loss {history[0][0]:.3f} -> {history[-1][0]:.3f}, val acc {history[-1][1]:.3f}, clipped steps {clipped_steps}")


# ---------------------------------------------------------------- drill 5
class LoRALinear:
    """y = x W^T + b + (alpha / r) * x A^T B^T, with W frozen. W: (d_out, d_in)."""

    def __init__(self, d_in, d_out, r, alpha, rng):
        self.W = rng.normal(scale=1 / math.sqrt(d_in), size=(d_out, d_in))
        self.b = np.zeros(d_out)
        self.A = rng.normal(scale=1 / math.sqrt(d_in), size=(r, d_in))   # A: (r, d_in), random init
        self.B = np.zeros((d_out, r))                                     # B: (d_out, r), zero init
        self.r, self.scaling = r, alpha / r

    def __call__(self, x):
        return x @ self.W.T + self.b + self.scaling * ((x @ self.A.T) @ self.B.T)

    def merged_weight(self):
        return self.W + self.scaling * (self.B @ self.A)

    def trainable_params(self):
        return self.A.size + self.B.size


def drill_5(rng):
    d_in, d_out, r, alpha = 64, 48, 4, 8
    layer = LoRALinear(d_in, d_out, r, alpha, rng)
    x = rng.normal(size=(5, d_in))
    base = x @ layer.W.T + layer.b
    assert np.allclose(layer(x), base)                        # B = 0 at init: LoRA starts as the base layer
    layer.B = rng.normal(scale=0.1, size=layer.B.shape)        # pretend we trained it
    y = layer(x)
    assert not np.allclose(y, base)
    merged = x @ layer.merged_weight().T + layer.b            # merged: one matmul, no extra latency
    assert np.allclose(y, merged)
    full = d_in * d_out
    lora = layer.trainable_params()
    assert lora == r * (d_in + d_out)
    report(5, "LoRA linear forward, param count, merge",
           f"full {full} vs LoRA {lora} trainable ({full / lora:.1f}x fewer); merged output matches")


# ---------------------------------------------------------------- drill 6
def mlp_loss_and_grads(params, X, y):
    W1, b1, W2, b2 = params
    z1 = X @ W1 + b1
    h = np.maximum(z1, 0.0)
    logits = h @ W2 + b2
    n = len(y)
    loss = -log_softmax(logits)[np.arange(n), y].mean()
    dlogits = (softmax(logits) - one_hot(y, logits.shape[1])) / n     # dL/dz = p - y
    gW2, gb2 = h.T @ dlogits, dlogits.sum(0)
    dz1 = (dlogits @ W2.T) * (z1 > 0)
    gW1, gb1 = X.T @ dz1, dz1.sum(0)
    return loss, [gW1, gb1, gW2, gb2]


def drill_6(rng):
    n, d_in, d_h, k = 20, 5, 7, 3
    X = rng.normal(size=(n, d_in)); y = rng.integers(0, k, size=n)
    params = [rng.normal(size=(d_in, d_h)), rng.normal(size=d_h), rng.normal(size=(d_h, k)), rng.normal(size=k)]
    loss, grads = mlp_loss_and_grads(params, X, y)
    # finite-difference gradient check on every parameter
    eps, worst = 1e-6, 0.0
    for p, g in zip(params, grads):
        num = np.zeros_like(p)
        it = np.nditer(p, flags=["multi_index"])
        while not it.finished:
            i = it.multi_index
            old = p[i]
            p[i] = old + eps; lp, _ = mlp_loss_and_grads(params, X, y)
            p[i] = old - eps; lm, _ = mlp_loss_and_grads(params, X, y)
            p[i] = old
            num[i] = (lp - lm) / (2 * eps)
            it.iternext()
        worst = max(worst, float(np.abs(num - g).max()))
    assert worst < 1e-6
    # stability: huge logits must not overflow
    big = np.array([[1000.0, 1001.0, 999.0]])
    assert np.all(np.isfinite(softmax(big))) and np.allclose(softmax(big).sum(), 1.0)
    with np.errstate(over="ignore", invalid="ignore"):
        naive = np.exp(big) / np.exp(big).sum()               # the naive version overflows
    assert not np.all(np.isfinite(naive))
    report(6, "backprop through 2-layer MLP, stable softmax + CE",
           f"loss {loss:.4f}; max |analytic - numeric| grad = {worst:.1e}")


# ---------------------------------------------------------------- drill 7
def cosine_with_warmup(step, total_steps, warmup_steps, base_lr, min_lr=0.0):
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps             # linear warmup
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(progress, 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * progress))


def drill_7(rng):
    total, warm, base, mn = 100, 10, 1e-3, 1e-5
    lrs = np.array([cosine_with_warmup(s, total, warm, base, mn) for s in range(total + 1)])
    assert np.all(np.diff(lrs[:warm]) > 0)                     # warmup rises
    assert np.isclose(lrs[warm - 1], base)                     # reaches base_lr at the end of warmup
    assert np.all(np.diff(lrs[warm - 1:]) <= 1e-15)            # then decays monotonically
    assert np.isclose(lrs[total], mn)                          # ends at min_lr
    # halfway through the decay the cosine is at its midpoint: lr = min_lr + (base_lr - min_lr) / 2
    half = warm + (total - warm) / 2
    assert np.isclose(cosine_with_warmup(half, total, warm, base, mn), mn + 0.5 * (base - mn))
    trace = ", ".join(f"{lrs[s]:.1e}" for s in (0, 4, 9, 30, 55, 80, 100))
    report(7, "cosine annealing LR with linear warmup", f"lr at steps 0,4,9,30,55,80,100: {trace}")


# ---------------------------------------------------------------- drill 8
def nll(logits, y):
    return -log_softmax(logits)[np.arange(len(y)), y].mean()


def ece(probs, y, n_bins=10):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total, rows = 0.0, []
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        in_bin = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        if in_bin.any():
            acc, c = correct[in_bin].mean(), conf[in_bin].mean()
            total += in_bin.mean() * abs(acc - c)
            rows.append((lo, hi, int(in_bin.sum()), acc, c))
    return total, rows


def fit_temperature(logits, y):
    """Grid + golden-free coarse/fine search over T > 0 minimizing validation NLL."""
    best_T, best = 1.0, nll(logits, y)
    grid = np.exp(np.linspace(math.log(0.05), math.log(10.0), 400))
    for T in grid:
        v = nll(logits / T, y)
        if v < best:
            best, best_T = v, T
    return best_T


def drill_8(rng):
    n, k = 4000, 4
    y = rng.integers(0, k, size=n)
    true_logits = np.eye(k)[y] * 2.0 + rng.normal(size=(n, k))
    # make the model over-confident by sharpening its logits (a common deep-net behaviour)
    over = true_logits * 3.0
    half = n // 2
    val_logits, val_y, test_logits, test_y = over[:half], y[:half], over[half:], y[half:]
    ece_before, _ = ece(softmax(test_logits), test_y)
    T = fit_temperature(val_logits, val_y)
    ece_after, bins = ece(softmax(test_logits / T), test_y)
    assert T > 1.0                                             # over-confident -> T > 1 softens
    assert ece_after < ece_before
    assert (softmax(test_logits / T).argmax(1) == test_logits.argmax(1)).all()   # accuracy unchanged
    # Brier score (multi-class) should also not get worse
    def brier(p):
        return ((p - one_hot(test_y, k)) ** 2).sum(1).mean()
    b0, b1 = brier(softmax(test_logits)), brier(softmax(test_logits / T))
    assert b1 <= b0 + 1e-9
    report(8, "temperature scaling and ECE",
           f"T = {T:.2f}; ECE {ece_before:.3f} -> {ece_after:.3f}; Brier {b0:.3f} -> {b1:.3f} (synthetic demo)")


# ---------------------------------------------------------------- drill 9
def weighted_bce_with_logits(z, y, pos_weight=1.0):
    # stable BCE: max(z, 0) - z*y + log(1 + exp(-|z|)), positives weighted by pos_weight
    bce = np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))
    w = np.where(y == 1, pos_weight, 1.0)
    return (w * bce).mean()


def focal_loss_with_logits(z, y, gamma=2.0, alpha=0.25):
    p = sigmoid(z)
    p_t = np.where(y == 1, p, 1 - p)
    alpha_t = np.where(y == 1, alpha, 1 - alpha)
    bce = np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))
    return (alpha_t * (1 - p_t) ** gamma * bce).mean()


def drill_9(rng):
    n = 5000
    y = (rng.random(n) < 0.02).astype(float)                   # 2% positives
    # a weak model: positives get slightly higher logits, lots of overlap
    z = rng.normal(size=n) + 1.5 * y
    plain = weighted_bce_with_logits(z, y)
    pos_weight = (y == 0).sum() / (y == 1).sum()
    weighted = weighted_bce_with_logits(z, y, pos_weight)
    # per-example contributions: weighting raises the share of the loss coming from positives
    bce_each = np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))
    share_plain = bce_each[y == 1].sum() / bce_each.sum()
    share_weighted = pos_weight * bce_each[y == 1].sum() / (pos_weight * bce_each[y == 1].sum() + bce_each[y == 0].sum())
    assert share_weighted > share_plain
    # focal loss down-weights easy examples: compare an easy and a hard negative
    easy = focal_loss_with_logits(np.array([-4.0]), np.array([0.0]), alpha=0.5)
    hard = focal_loss_with_logits(np.array([1.0]), np.array([0.0]), alpha=0.5)
    easy_bce = weighted_bce_with_logits(np.array([-4.0]), np.array([0.0]))
    hard_bce = weighted_bce_with_logits(np.array([1.0]), np.array([0.0]))
    assert easy / easy_bce < hard / hard_bce                   # easy example is suppressed more
    g0 = focal_loss_with_logits(z, y, gamma=0.0, alpha=0.5)
    assert np.isclose(g0, 0.5 * plain)                         # gamma = 0, alpha = 0.5 -> half of BCE
    # stability with extreme logits
    assert np.isfinite(weighted_bce_with_logits(np.array([800.0, -800.0]), np.array([0.0, 1.0])))
    report(9, "focal loss and class-weighted BCE",
           f"positive share of loss {share_plain:.3f} -> {share_weighted:.3f} with pos_weight {pos_weight:.1f}; "
           f"focal/BCE ratio easy {easy / easy_bce:.4f} vs hard {hard / hard_bce:.3f}")


# ---------------------------------------------------------------- drill 10
def drill_10(rng):
    x = rng.normal(size=(4, 7)) * 3
    shifted = x + 1000.0                                       # softmax is shift-invariant
    assert np.allclose(softmax(x), softmax(shifted))
    assert np.allclose(np.log(softmax(x)), log_softmax(x))
    assert np.allclose(np.exp(log_softmax(x)).sum(axis=1), 1.0)
    big = np.array([[1e4, 1e4 + 1, -1e4]])
    assert np.all(np.isfinite(log_softmax(big)))
    report(10, "numerically stable softmax and log-softmax",
           "shift-invariant, log(softmax) == log_softmax, finite at |x| = 1e4")


def main():
    rng = np.random.default_rng(0)
    print("From-scratch interview drills (NumPy)")
    for fn in (drill_1, drill_2, drill_3, drill_4, drill_5, drill_6, drill_7, drill_8, drill_9, drill_10):
        fn(rng)
    print(f"\nall {len(RESULTS)} drills passed")


if __name__ == "__main__":
    main()
