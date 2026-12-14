# 02. Probability, entropy and KL divergence

<!-- nav -->
**[← Back to README](../../../README.md)** · [Book notes index](./README.md) · [Docs map](../../README.md) · ← Prev: [Ch. 01](./01_linear_algebra.md) · Next: [Ch. 03](./03_neural_network.md) →
<!-- /nav -->

> **Source:** *Fundamentals of Deep Learning*, 2nd ed. (Nithin Buduma, Nikhil Buduma, Joe Papa; O'Reilly, 2022), chapter 2. These are paraphrased study notes with added formulas, code pointers and exam angles, not a reproduction of the book. Index: [README](./README.md).

**Repo sections:** [DL_MATH §4, §14, §17](../../DL_MATH.md#17-information-theory-and-bayes-in-one-page) · [Cheat sheet §28](../../DL_CONCEPTS_CHEATSHEET.md#28-linear-algebra-probability-and-information-refresher) · [Must-know #42](../../MUST_KNOW_CONCEPTS.md#book-derived-extras-4150)

## What to take away

- **Events and probability:** probabilities lie in $[0,1]$; for disjoint events they add; the probabilities of all outcomes sum to 1.
- **Conditional probability** $P(A\mid B)=P(A,B)/P(B)$ and **independence** ($P(A,B)=P(A)P(B)$). Independence is the assumption behind "naive" models, pixel-wise likelihoods, and the $\sqrt{d_k}$ variance argument in attention.
- **Random variables, expectation, variance:** $\mathbb E[X]=\sum x\,p(x)$, $\mathrm{Var}(X)=\mathbb E[X^2]-\mathbb E[X]^2$. Expectation is linear; variance of a sum of **independent** variables is the sum of variances. This is how Xavier/Kaiming initialization and attention scaling are derived ([DL_MATH §11, §13](../../DL_MATH.md#11-scaled-dot-product-attention)).
- **Bayes' theorem:** $P(A\mid B)=\dfrac{P(B\mid A)P(A)}{P(B)}$. Prior × likelihood ∝ posterior. The book uses a coin-flip example (a prior over the bias that shifts as flips arrive); the same picture reappears for the VAE's prior $p(z)$ and posterior $p(z\mid x)$ ([chapter 10](./10_generative_models.md)).
- **Entropy** measures the uncertainty in a distribution as the optimal average code length: $H(p)=-\sum_x p(x)\log_2 p(x)$ bits. The book motivates it with a "scribe" story: give likely outcomes short binary strings (a prefix code), and the best achievable expected length per outcome is $-\log_2 p(x)$.
- **Cross-entropy** $H(p,q)=-\sum p\log q$ = the expected code length if you design the code for $q$ but the data follow $p$. It is never smaller than $H(p)$.
- **KL divergence** $\mathrm{KL}(p\Vert q)=H(p,q)-H(p)\ge0$: the *extra* bits paid for using the wrong code. Not symmetric. Since $H(p)$ is fixed by the data, **minimizing cross-entropy loss = minimizing KL** to the data distribution, which is why cross-entropy is the classification loss.
- **Continuous distributions:** densities integrate to 1, a Gaussian is described by $(\mu,\sigma^2)$, and the closed-form KL between Gaussians is what makes the VAE loss tractable.

## Worked example

A fair die has $H=\log_2 6\approx2.585$ bits. A die that shows six 90% of the time and each other face 2% has $H=-0.9\log_2 0.9-5\cdot0.02\log_2 0.02\approx0.136+0.564=0.70$ bits: the more predictable the outcome, the shorter the average message.

## Gotchas and interview angles

- `log` base only changes units (bits vs nats). PyTorch losses use natural logs.
- KL is infinite if $q(x)=0$ where $p(x)>0$: why a classifier must never output exact 0 probabilities (clip, or use logits-based losses).
- *"Why cross-entropy and not MSE for classification?"* Likelihood argument (Bernoulli/categorical) plus the non-vanishing gradient $\hat y-y$ ([DL_MATH §4](../../DL_MATH.md#4-loss-functions-mse-bce-cross-entropy)).
- *"Is KL a distance?"* No: asymmetric and no triangle inequality. Forward vs reverse KL behave differently (mean-seeking vs mode-seeking).

**Practice:** [11_metrics_and_overfitting.py](../../../concepts_code/11_metrics_and_overfitting.py), [09_autoencoder_and_vae.py](../../../concepts_code/09_autoencoder_and_vae.py) (KL term).

---

<!-- footnav -->
**[← Back to README](../../../README.md)** · [Book notes index](./README.md) · [Docs map](../../README.md) · ← Prev: [Ch. 01](./01_linear_algebra.md) · Next: [Ch. 03](./03_neural_network.md) →
<!-- /footnav -->
