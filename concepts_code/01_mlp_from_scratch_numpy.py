# Demonstrates: a linear model vs a 2-layer MLP on XOR, hand-written backpropagation, and a finite-difference gradient check (NumPy).
# Related note: docs/DL_CONCEPTS_CHEATSHEET.md sections 1 and 4 | docs/DL_MATH.md sections 2 and 6 | docs/DL_DIAGRAMS.md diagram 23
# Related interview Qs: B1.1 (perceptron and XOR), C1.4 (backprop for a 2-layer network), C2.14 (checking a hand-written gradient), B2.7 (zero initialization) (docs/DL_INTERVIEW_QUESTIONS.md)
"""
01 - A 2-layer MLP trained with hand-written backpropagation (NumPy only).

Concepts: perceptron -> MLP, forward pass, chain rule, gradient descent,
numerical gradient checking, why non-linearity matters (XOR).

Run:     python 01_mlp_from_scratch_numpy.py   (~1 s on CPU)
Expect:  a linear model stays near 50% on XOR; analytic and numeric gradients agree to ~1e-9; the MLP reaches ~99%.
Docs:    cheat sheet §1, §4 | DL_MATH §2, §6 | diagram 23 (see docs/README.md)
"""
import numpy as np

rng = np.random.default_rng(0)

# ---------------------------------------------------------------------------
# Data: a noisy XOR. A single perceptron (linear boundary) cannot solve it.
# ---------------------------------------------------------------------------
N = 400
X = rng.uniform(-1, 1, size=(N, 2))
y = ((X[:, 0] * X[:, 1]) > 0).astype(np.float64).reshape(-1, 1)   # 1 if same sign


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def bce(y_hat, y, eps=1e-9):
    return -np.mean(y * np.log(y_hat + eps) + (1 - y) * np.log(1 - y_hat + eps))


# ---------------------------------------------------------------------------
# 1) Perceptron baseline (no hidden layer) -> stuck near 50% on XOR
# ---------------------------------------------------------------------------
w = np.zeros((2, 1)); b = 0.0
for _ in range(500):
    p = sigmoid(X @ w + b)
    grad_z = (p - y) / N             # dL/dz for sigmoid + BCE
    w -= 1.0 * X.T @ grad_z
    b -= 1.0 * grad_z.sum()
acc_lin = ((sigmoid(X @ w + b) > 0.5) == y).mean()
print(f"Logistic regression / perceptron accuracy on XOR: {acc_lin:.2f}  (linear model can't do XOR)")


# ---------------------------------------------------------------------------
# 2) MLP: 2 -> H (tanh) -> 1 (sigmoid)
# ---------------------------------------------------------------------------
H = 8
params = {
    "W1": rng.normal(0, np.sqrt(1 / 2), size=(2, H)),   # Xavier-style scale
    "b1": np.zeros((1, H)),
    "W2": rng.normal(0, np.sqrt(1 / H), size=(H, 1)),
    "b2": np.zeros((1, 1)),
}


def forward(p, X):
    z1 = X @ p["W1"] + p["b1"]
    a1 = np.tanh(z1)
    z2 = a1 @ p["W2"] + p["b2"]
    a2 = sigmoid(z2)
    return a2, (X, z1, a1, z2, a2)


def backward(p, cache, y):
    X, z1, a1, z2, a2 = cache
    n = X.shape[0]
    dz2 = (a2 - y) / n                    # sigmoid + BCE simplifies to (y_hat - y)
    dW2 = a1.T @ dz2
    db2 = dz2.sum(axis=0, keepdims=True)
    da1 = dz2 @ p["W2"].T                 # push the error back through W2
    dz1 = da1 * (1 - a1 ** 2)             # tanh'(z) = 1 - tanh(z)^2
    dW1 = X.T @ dz1
    db1 = dz1.sum(axis=0, keepdims=True)
    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


# ---------------------------------------------------------------------------
# 3) Gradient check: compare analytic grads with finite differences
# ---------------------------------------------------------------------------
def numerical_grad(p, X, y, key, h=1e-5):
    g = np.zeros_like(p[key])
    it = np.nditer(p[key], flags=["multi_index"])
    for _ in it:
        idx = it.multi_index
        old = p[key][idx]
        p[key][idx] = old + h; lp = bce(forward(p, X)[0], y)
        p[key][idx] = old - h; lm = bce(forward(p, X)[0], y)
        p[key][idx] = old
        g[idx] = (lp - lm) / (2 * h)
    return g


_, cache = forward(params, X[:20])
analytic = backward(params, cache, y[:20])
for k in params:
    num = numerical_grad(params, X[:20], y[:20], k)
    rel = np.linalg.norm(num - analytic[k]) / (np.linalg.norm(num) + np.linalg.norm(analytic[k]) + 1e-12)
    print(f"grad check {k}: relative error = {rel:.2e}  (should be < 1e-6)")

# ---------------------------------------------------------------------------
# 4) Train with full-batch gradient descent
# ---------------------------------------------------------------------------
lr = 0.5
for epoch in range(1, 2001):
    y_hat, cache = forward(params, X)
    grads = backward(params, cache, y)
    for k in params:
        params[k] -= lr * grads[k]           # theta <- theta - lr * dL/dtheta
    if epoch % 500 == 0:
        acc = ((y_hat > 0.5) == y).mean()
        print(f"epoch {epoch:4d}  loss {bce(y_hat, y):.4f}  acc {acc:.2f}")

final_acc = ((forward(params, X)[0] > 0.5) == y).mean()
print(f"MLP accuracy on XOR: {final_acc:.2f}  (hidden layer + non-linearity solves it)")
