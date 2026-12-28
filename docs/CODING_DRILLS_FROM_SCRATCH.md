# Coding Drills from Scratch

<!-- nav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · [Interview Q&A C2: Coding](./DL_INTERVIEW_QUESTIONS.md#c2-coding) · [Mock interviews](./MOCK_INTERVIEWS_30MIN.md)
<!-- /nav -->

Ten interview coding drills to write yourself, from a blank file. Each drill gives the prompt an interviewer might use, what to get right, the complexity to state, and where the reference implementation and full answer live.

The reference implementations are in [concepts_code/21_from_scratch_interview_drills.py](../concepts_code/21_from_scratch_interview_drills.py). They use **NumPy only**, so they run without PyTorch, and each drill checks itself against an independent reference (a loop, a finite-difference gradient, or a closed form).

```bash
python concepts_code/21_from_scratch_interview_drills.py
```

**How to practise:** set a timer (10–15 minutes per drill), write the code without looking, then run your version against the checks in script 21. Say the shapes and complexity out loud as you write.

## Contents

- [Drill overview](#drill-overview)
- [Drill 1: Scaled dot-product attention with a causal mask](#drill-1-scaled-dot-product-attention-with-a-causal-mask)
- [Drill 2: Multi-head self-attention](#drill-2-multi-head-self-attention)
- [Drill 3: LayerNorm forward pass](#drill-3-layernorm-forward-pass)
- [Drill 4: A clean training loop](#drill-4-a-clean-training-loop)
- [Drill 5: LoRA linear layer: forward, parameter count and merge](#drill-5-lora-linear-layer-forward-parameter-count-and-merge)
- [Drill 6: Backprop through a 2-layer MLP with stable softmax + cross-entropy](#drill-6-backprop-through-a-2-layer-mlp-with-stable-softmax--cross-entropy)
- [Drill 7: Cosine annealing with warmup](#drill-7-cosine-annealing-with-warmup)
- [Drill 8: Temperature scaling and Expected Calibration Error](#drill-8-temperature-scaling-and-expected-calibration-error)
- [Drill 9: Focal loss and class-weighted BCE](#drill-9-focal-loss-and-class-weighted-bce)
- [Drill 10: Numerically stable softmax and log-softmax](#drill-10-numerically-stable-softmax-and-log-softmax)
- [Expected output of script 21](#expected-output-of-script-21)

## Drill overview

| # | Drill | Main skill | Time / memory complexity | Related Q&A |
|---|---|---|---|---|
| 1 | Scaled dot-product attention + causal mask | Matrix shapes, masking, stable softmax | $O(n^2 d)$ time, $O(n^2)$ memory | [C2.11](./DL_INTERVIEW_QUESTIONS.md#c2-coding), [A7.4](./DL_INTERVIEW_QUESTIONS.md#a7-transformers-and-attention-ch13) |
| 2 | Multi-head self-attention | Reshape/transpose into heads | $O(n^2 d + n d^2)$ | [A7.2](./DL_INTERVIEW_QUESTIONS.md#a7-transformers-and-attention-ch13) |
| 3 | LayerNorm forward | Reduction axes | $O(B\,n\,d)$ | [B4.18](./DL_INTERVIEW_QUESTIONS.md#b4-normalization-and-regularization) |
| 4 | Clean training loop | Training hygiene, clipping, eval mode | $O(\text{steps} \times \text{batch} \times \text{params})$ | [C2.12](./DL_INTERVIEW_QUESTIONS.md#c2-coding) |
| 5 | LoRA linear layer | Low-rank updates, merging | Forward adds $O(r(d_{in}+d_{out}))$ work | [C2.15](./DL_INTERVIEW_QUESTIONS.md#c2-coding), [D7.240](./DL_INTERVIEW_QUESTIONS.md#d7-diffusion-training-lorapeft-and-experiment-tracking) |
| 6 | Backprop through a 2-layer MLP | Chain rule, gradient check | Same order as the forward pass | [C1.4](./DL_INTERVIEW_QUESTIONS.md#c1-math-and-derivations), [C1.2](./DL_INTERVIEW_QUESTIONS.md#c1-math-and-derivations) |
| 7 | Cosine LR with warmup | Schedules | $O(1)$ per step | [B3.13](./DL_INTERVIEW_QUESTIONS.md#b3-optimization-and-learning-rate-schedules), [B3.14](./DL_INTERVIEW_QUESTIONS.md#b3-optimization-and-learning-rate-schedules) |
| 8 | Temperature scaling and ECE | Calibration | $O(NK)$ for $N$ examples, $K$ classes | [B9.50](./DL_INTERVIEW_QUESTIONS.md#b9-evaluation-and-imbalanced-data) |
| 9 | Focal loss and weighted BCE | Imbalanced data, stability | $O(N)$ | [B9.46](./DL_INTERVIEW_QUESTIONS.md#b9-evaluation-and-imbalanced-data) |
| 10 | Stable softmax / log-softmax | Numerical stability | $O(K)$ | [C2.13](./DL_INTERVIEW_QUESTIONS.md#c2-coding) |

---

## Drill 1: Scaled dot-product attention with a causal mask

**Prompt:** implement $\mathrm{softmax}(QK^\top / \sqrt{d_k})V$ for batched inputs, with an optional causal mask.

**Get right**
- Shapes: $Q$ is `(..., n_q, d_k)`, $K$ is `(..., n_k, d_k)`, scores are `(..., n_q, n_k)`.
- Scale by $\sqrt{d_k}$ ([why](./DL_INTERVIEW_QUESTIONS.md#c1-math-and-derivations), C1.5).
- Causal mask: `True` above the diagonal; put a large negative number there **before** the softmax.
- Softmax over the key axis, and use the stable version (Drill 10).

**Check yourself:** rows of the weights sum to 1; the first position only attends to itself; changing a future value does not change earlier outputs.

**Complexity:** $O(n^2 d)$ time and $O(n^2)$ memory for the score matrix.

## Drill 2: Multi-head self-attention

**Prompt:** extend Drill 1 to $h$ heads, with learned projections $W_Q, W_K, W_V, W_O$.

**Get right**
- Project, then reshape `(B, n, d)` → `(B, h, n, d/h)`.
- Apply attention per head (the mask broadcasts over heads), merge back, apply $W_O$.
- Parameter count: $4d^2$ for the four square projections (ignoring biases).

**Check yourself:** output shape equals input shape; per-head result matches running each head separately.

## Drill 3: LayerNorm forward pass

**Prompt:** implement LayerNorm over the last axis, with learned $\gamma$ and $\beta$.

$$
\mathrm{LN}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta,
\qquad \mu, \sigma^2 \text{ computed over the feature axis of each sample.}
$$

**LayerNorm vs BatchNorm**

| | LayerNorm | BatchNorm |
|---|---|---|
| Normalizes over | Features of one sample | Batch (and spatial positions) for one feature |
| Depends on other samples in the batch? | No | Yes |
| Train vs eval | Same computation | Batch stats in training, running stats at inference |
| Batch size 1 | Works | Batch statistics are degenerate |
| Typical use | Transformers, RNNs | CNNs |

**Check yourself:** each sample has mean ≈ 0 and variance ≈ 1 before the affine transform; changing one row does not change the other rows (it does for BatchNorm).

## Drill 4: A clean training loop

**Prompt:** write a training loop with minibatches, validation, gradient clipping and correct train/eval modes.

**Order that interviewers look for**

1. `model.train()`
2. For each batch: `optimizer.zero_grad()` → forward → loss → `loss.backward()` → clip gradients → `optimizer.step()` → scheduler step if it is per-batch.
3. `model.eval()` and `torch.no_grad()` for validation.
4. Save the best checkpoint; step an epoch-based scheduler.

**Get right:** zero gradients every step (they accumulate otherwise); clip **after** `backward()` and **before** `step()`; never compute validation with dropout active.

Script 21 implements this loop in NumPy with manual gradients, inverted dropout and clip-by-global-norm, and checks that eval mode is deterministic while train mode is not.

## Drill 5: LoRA linear layer: forward, parameter count and merge

**Prompt:** implement a LoRA-wrapped linear layer $y = xW^\top + b + \frac{\alpha}{r} x A^\top B^\top$, count trainable parameters, and merge the adapter into $W$.

**Get right**
- $W$ is frozen; $A \in \mathbb R^{r \times d_{in}}$ is random, $B \in \mathbb R^{d_{out} \times r}$ is **zero**, so the layer starts equal to the base layer.
- Trainable parameters per layer: $r(d_{in} + d_{out})$ instead of $d_{in} d_{out}$.
- Merge: $W' = W + \frac{\alpha}{r} BA$; the merged layer is a single matmul, so inference has no extra latency.

**Check yourself:** at initialization the output equals the base layer; after changing $B$, the merged weight reproduces the LoRA output.

## Drill 6: Backprop through a 2-layer MLP with stable softmax + cross-entropy

**Prompt:** implement forward and backward for `Linear → ReLU → Linear → softmax cross-entropy`, and verify with finite differences.

$$
\delta_2 = \frac{1}{N}(\hat P - Y), \quad dW_2 = H^\top \delta_2, \quad \delta_1 = (\delta_2 W_2^\top) \odot \mathbf 1[Z_1 > 0], \quad dW_1 = X^\top \delta_1
$$

**Get right:** the $\hat p - y$ gradient at the logits; divide by batch size consistently; ReLU mask from the pre-activation; stable softmax for large logits.

**Check yourself:** relative or absolute difference between analytic and numeric gradients below about $10^{-6}$ in float64. Script 21 reports about $10^{-10}$.

## Drill 7: Cosine annealing with warmup

**Prompt:** implement a learning-rate schedule that rises linearly for the first $w$ steps, then follows a cosine decay to a minimum.

$$
\eta_t =
\begin{cases}
\eta_{\max} \cdot t / w & t < w \\
\eta_{\min} + \tfrac12 (\eta_{\max} - \eta_{\min})\left(1 + \cos\left(\pi \cdot \tfrac{t - w}{T - w}\right)\right) & t \ge w
\end{cases}
$$

**Check yourself:** the LR reaches $\eta_{\max}$ at the end of warmup, decreases monotonically afterwards, and ends at $\eta_{\min}$. See [script 03](../concepts_code/03_optimizers_and_lr_schedules.py) for PyTorch schedules.

## Drill 8: Temperature scaling and Expected Calibration Error

**Prompt:** compute ECE with equal-width confidence bins, then fit a temperature $T$ on validation logits.

$$
\mathrm{ECE} = \sum_{b=1}^{B} \frac{|S_b|}{N} \left| \mathrm{acc}(S_b) - \mathrm{conf}(S_b) \right|
$$

**Get right**
- Confidence is the maximum softmax probability; accuracy is whether the argmax is correct.
- Temperature scaling divides logits by one scalar $T$, chosen to minimize validation NLL. $T > 1$ softens over-confident predictions.
- It does not change the argmax, so accuracy stays the same.

See [Evaluation beyond accuracy](./EVALUATION_BEYOND_ACCURACY.md#1-calibration).

## Drill 9: Focal loss and class-weighted BCE

**Prompt:** implement binary cross-entropy with logits, a positive-class weight, and focal loss.

$$\mathrm{FL}(p_t) = -\alpha_t (1 - p_t)^{\gamma} \log p_t$$

**Get right**
- Stable BCE with logits: $\max(z, 0) - zy + \log(1 + e^{-|z|})$.
- `pos_weight` ≈ negatives / positives raises the loss contribution of rare positives.
- Focal loss with $\gamma > 0$ down-weights easy examples; with $\gamma = 0$ it reduces to (weighted) BCE.
- Retune the decision threshold after changing the loss ([B9.49](./DL_INTERVIEW_QUESTIONS.md#b9-evaluation-and-imbalanced-data)).

## Drill 10: Numerically stable softmax and log-softmax

**Prompt:** implement softmax and log-softmax so they stay finite for logits around $10^4$.

$$
\mathrm{softmax}(z)_i = \frac{e^{z_i - m}}{\sum_j e^{z_j - m}}, \qquad \mathrm{log\_softmax}(z)_i = z_i - m - \log \sum_j e^{z_j - m}, \qquad m = \max_j z_j
$$

**Check yourself:** adding a constant to all logits does not change the result; `log(softmax(z))` equals `log_softmax(z)`; the naive `exp(z)` overflows on large logits.

---

## Expected output of script 21

Output from a run on CPU with NumPy 2.5 (values can vary slightly by NumPy version; the PASS lines and assertions do not):

```text
From-scratch interview drills (NumPy)
PASS  Drill  1: scaled dot-product attention + causal mask           out (2, 6, 8), weights (2, 6, 6); time O(n^2 d), memory O(n^2)
PASS  Drill  2: multi-head self-attention                            out (3, 5, 16), per-head weights (3, 4, 5, 5), params 4*d^2 = 1024; time O(n^2 d + n d^2)
PASS  Drill  3: LayerNorm forward (vs BatchNorm)                     in/out (4, 6); per-sample mean 0, var 1; O(B n d) time, no batch dependence
PASS  Drill  4: clean training loop with clipping and eval mode      train loss 0.918 -> 0.026, val acc 0.947, clipped steps 52
PASS  Drill  5: LoRA linear forward, param count, merge              full 3072 vs LoRA 448 trainable (6.9x fewer); merged output matches
PASS  Drill  6: backprop through 2-layer MLP, stable softmax + CE    loss 2.2807; max |analytic - numeric| grad = 4.1e-10
PASS  Drill  7: cosine annealing LR with linear warmup               lr at steps 0,4,9,30,55,80,100: 1.0e-04, 5.0e-04, 1.0e-03, 8.8e-04, 5.1e-04, 1.3e-04, 1.0e-05
PASS  Drill  8: temperature scaling and ECE                          T = 1.50; ECE 0.070 -> 0.021; Brier 0.267 -> 0.257 (synthetic demo)
PASS  Drill  9: focal loss and class-weighted BCE                    positive share of loss 0.006 -> 0.253 with pos_weight 52.2; focal/BCE ratio easy 0.0002 vs hard 0.267
PASS  Drill 10: numerically stable softmax and log-softmax           shift-invariant, log(softmax) == log_softmax, finite at |x| = 1e4

all 10 drills passed
```

The numbers above come from synthetic data generated inside the script; they show that each drill behaves as expected, not benchmark results.

## Related material

- [Interview Q&A C2: Coding](./DL_INTERVIEW_QUESTIONS.md#c2-coding) · [2-week shortlist, Day 11](./INTERVIEW_2WEEK_SHORTLIST.md#day-11-coding-from-scratch)
- [08_transformer_from_scratch.py](../concepts_code/08_transformer_from_scratch.py) · [04_batchnorm_layernorm_dropout.py](../concepts_code/04_batchnorm_layernorm_dropout.py) · [01_mlp_from_scratch_numpy.py](../concepts_code/01_mlp_from_scratch_numpy.py) · [LoRA lab](../LLM_PEFT_Exercise/README.md)

---

<!-- footnav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · [Mock interviews](./MOCK_INTERVIEWS_30MIN.md) →
<!-- /footnav -->
