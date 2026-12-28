# Demonstrates: the reference course's hand calculations: forward pass, vanishing products, LSTM gate, self-attention, positional encoding, LayerNorm, masks.
# Related note: docs/REFERENCE_COURSE_WORKED_EXAMPLES.md
# Related interview Qs: A7.1 (Q, K, V), A7.6 (positional encodings), B4.18 (LayerNorm), C1.5 (sqrt(d_k)) (docs/DL_INTERVIEW_QUESTIONS.md)
"""
17 - Worked numerical examples from the reference course slides (Nrish_Karik_SataDience).

Recomputes, with NumPy only:
1. Forward pass of the 3 -> 1 -> 1 sigmoid network (IQ / study hours / play hours example).
2. Vanishing-gradient products of sigmoid derivatives (max 0.25) and the RNN BPTT product.
3. LSTM forget gate applied to c_{t-1} = [6, 8, 9].
4. Self-attention on "The cat sat": scores, scaling by sqrt(d_k)=2, softmax, weighted sum of values.
5. Scaling demo: softmax([6, 4]) vs softmax([3, 2]).
6. Sinusoidal positional encodings for d_model = 4, positions 0..2.
7. LayerNorm of [2, 4, 6, 8].
8. Look-ahead + padding mask on a 4x4 score matrix.
It also prints the slide values next to the corrected ones (see docs section 16).

Run:     python 17_reference_course_worked_examples.py   (<1 s, CPU, no torch needed)
Expect:  every assertion passes and "all checks passed" is printed.
Docs:    docs/REFERENCE_COURSE_WORKED_EXAMPLES.md
"""
import numpy as np

np.set_printoptions(precision=4, suppress=True)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def softmax(x):
    x = np.asarray(x, dtype=float)
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def close(a, b, tol=5e-4):
    assert np.allclose(a, b, atol=tol), f"{np.asarray(a)} != {np.asarray(b)}"


print("== 1. Forward pass ==")
x = np.array([95.0, 4.0, 4.0])
z1 = x @ np.array([0.01, 0.02, 0.03]) + 0.01
o1 = sigmoid(z1)
z2 = o1 * 0.02 + 0.03
o2 = sigmoid(z2)
print(f"z1 = {z1:.4f} (slide: 1.151)  o1 = {o1:.4f}  z2 = {z2:.4f}  o2 = {o2:.4f}")
close(z1, 1.16)
close(o1, 0.7613)
close(z2, 0.0452)
close(o2, 0.5113)

print("\n== 2. Vanishing gradients ==")
zs = np.linspace(-10, 10, 20001)
d = sigmoid(zs) * (1 - sigmoid(zs))
print(f"max sigmoid derivative = {d.max():.4f}")
close(d.max(), 0.25)
print(f"0.25^3 = {0.25**3:.6f}, 0.25^10 = {0.25**10:.3e}")
bptt = 0.25 * 0.02 * 0.01 * 0.015
print(f"BPTT product 0.25*0.02*0.01*0.015 = {bptt:.3e}")
close(bptt, 7.5e-7, 1e-12)

print("\n== 3. LSTM forget gate ==")
c_prev = np.array([6.0, 8.0, 9.0])
for f, expected in [([0, 0, 0], [0, 0, 0]), ([1, 1, 1], [6, 8, 9]), ([0.5, 1, 0.5], [3, 8, 4.5])]:
    out = np.array(f) * c_prev
    print(f"f = {f} -> f * c_(t-1) = {out}")
    close(out, expected)

print("\n== 4. Self-attention: The cat sat ==")
E = np.array([[1, 0, 1, 0],
              [0, 1, 0, 1],
              [1, 1, 1, 1]], dtype=float)  # W_Q = W_K = W_V = I
d_k = E.shape[1]
scores = E @ E.T
scaled = scores / np.sqrt(d_k)
weights = softmax(scaled)
context = weights @ E
print("scores:\n", scores)
print("scaled:\n", scaled)
print("attention weights:\n", weights)
print("contextual vectors:\n", context)
close(scores, [[2, 0, 2], [0, 2, 2], [2, 2, 4]])
close(scaled, [[1, 0, 1], [0, 1, 1], [1, 1, 2]])
close(weights[0], [0.4223, 0.1554, 0.4223])
close(weights[1], [0.1554, 0.4223, 0.4223])
close(weights[2], [0.2119, 0.2119, 0.5761])
close(context[0], [0.8446, 0.5777, 0.8446, 0.5777])
close(context[1], [0.5777, 0.8446, 0.5777, 0.8446])
close(context[2], [0.7881, 0.7881, 0.7881, 0.7881])
print("slide 'cat' weights: [0.1544, 0.4223, 0.4223]; exact:", softmax([0, 1, 1]))
print("softmax of unscaled 'sat' scores [2, 2, 4]:", softmax([2, 2, 4]))
slide_out = 0.4223 * E[0] + 0.1554 * E[1] + 2 * 0.4223 * E[2]
print("slide output for 'The' (sat term counted twice):", slide_out)

print("\n== 5. Why scale by sqrt(d_k) ==")
raw = np.array([6.0, 4.0])
print("unscaled", raw, "->", softmax(raw))
print("scaled  ", raw / 2, "->", softmax(raw / 2))
close(softmax(raw), [0.8808, 0.1192])
close(softmax(raw / 2), [0.7311, 0.2689])

print("\n== 6. Sinusoidal positional encoding (d_model = 4) ==")
dm = 4
pe = np.zeros((3, dm))
for pos in range(3):
    for j in range(dm):
        angle = pos / 10000 ** (2 * (j // 2) / dm)
        pe[pos, j] = np.sin(angle) if j % 2 == 0 else np.cos(angle)
print(pe)
close(pe[0], [0, 1, 0, 1])
close(pe[1], [0.8415, 0.5403, 0.01, 0.99995], 1e-4)
close(pe[2], [0.9093, -0.4161, 0.02, 0.9998], 1e-4)

print("\n== 7. LayerNorm of [2, 4, 6, 8] ==")
v = np.array([2.0, 4.0, 6.0, 8.0])
mu, var = v.mean(), v.var()
norm = (v - mu) / np.sqrt(var + 1e-12)
print(f"mean = {mu}, variance = {var}, std = {np.sqrt(var):.4f}, normalized = {norm}")
close([mu, var], [5.0, 5.0])
close(norm, [-1.3416, -0.4472, 0.4472, 1.3416])

print("\n== 8. Look-ahead + padding mask ==")
S = np.array([[0.3, 1.1, 2.1, 0.0],
              [0.4, 1.9, 3.1, 0.0],
              [1.1, 3.1, 5.0, 0.0],
              [0.0, 0.0, 0.0, 0.0]])
n = S.shape[0]
lookahead = np.tril(np.ones((n, n), dtype=bool))
padding_ok = np.array([True, True, True, False])  # last position is padding
allowed = lookahead & padding_ok[None, :]
masked = np.where(allowed, S, -np.inf)
att = softmax(masked)
att = np.where(allowed, att, 0.0)
print("masked scores:\n", masked)
print("attention:\n", att)
close(att[0], [1, 0, 0, 0])
close(att[1], [0.1824, 0.8176, 0, 0])
assert np.all(att[:, 3] == 0) and np.all(np.triu(att, 1) == 0)

print("\nall checks passed")
