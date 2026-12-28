# 04. Training feed-forward networks

<!-- nav -->
**[← Back to README](../../../README.md)** · [Book notes index](./README.md) · [Docs map](../../README.md) · ← Prev: [Ch. 03](./03_neural_network.md) · Next: [Ch. 05](./05_pytorch.md) →
<!-- /nav -->

> **Source:** *Fundamentals of Deep Learning*, 2nd ed. (Nithin Buduma, Nikhil Buduma, Joe Papa; O'Reilly, 2022), chapter 4. These are paraphrased study notes with added formulas, code pointers and exam angles, not a reproduction of the book. Index: [README](./README.md).

**Repo sections:** [Cheat sheet §3–6](../../DL_CONCEPTS_CHEATSHEET.md#3-loss-functions) · [DL_MATH §4–7](../../DL_MATH.md#4-loss-functions-mse-bce-cross-entropy) · [Diagrams 2, 3, 23](../../DL_DIAGRAMS.md#2-the-training-loop) · [Must-know #4–11, #17–21](../../MUST_KNOW_CONCEPTS.md#training-and-optimization-916)

## The story in the order the book tells it

1. **Start with the "fast-food" toy problem:** predict a meal price from item counts with one linear neuron. It makes the whole recipe concrete: error function, parameters, update rule.
2. **Gradient descent.** Picture the error as a surface over weight space; the gradient is perpendicular to the contours and points uphill, so we step the other way. The **learning rate** $\epsilon$ scales the step: too small is slow; too large overshoots and diverges.
3. **Delta rule** for a linear neuron with error $E=\tfrac12\sum_i(t^i-y^i)^2$:
$$\Delta w_k=\epsilon\sum_i x_k^i\,(t^i-y^i).$$
4. **Sigmoid neuron.** Because $dy/dz=y(1-y)$, the same derivation gives
$$\Delta w_k=\epsilon\sum_i x_k^i\,y^i(1-y^i)\,(t^i-y^i),$$
the delta rule with an extra factor that shrinks the update when the neuron saturates (the first appearance of the vanishing-gradient problem).
5. **Backpropagation** (Rumelhart, Hinton, Williams) is **dynamic programming over layers**: compute $\partial E/\partial y$ at the output, then for each layer below accumulate
$$\frac{\partial E}{\partial y_i}=\sum_j w_{ij}\,y_j(1-y_j)\frac{\partial E}{\partial y_j},\qquad\frac{\partial E}{\partial w_{ij}}=y_i\,y_j(1-y_j)\frac{\partial E}{\partial y_j}.$$
 Each layer's derivatives are reused by the layer below, so the cost of the whole backward pass is about the same as the forward pass. (Matrix form with ReLU: [DL_MATH §6](../../DL_MATH.md#6-backpropagation-for-a-2-layer-network).)
6. **Batch vs stochastic vs minibatch GD.** Batch GD follows the exact gradient but can stall on flat regions and is expensive. SGD uses one example, so the surface changes every step, which helps escape flat regions and saddle points but is noisy. **Minibatch** is the compromise: smoother gradient estimates, GPU-friendly, still some helpful noise. Theory: the minibatch gradient is an unbiased estimate of the full gradient whose variance falls with batch size.
7. **Test sets, validation sets, overfitting.** The book's polynomial example: a degree-12 polynomial hits every training point but fails on new data, while a line generalizes. Deep nets with millions of parameters overfit "commonly". Three observations: (i) there is always a trade-off between model complexity and overfitting; (ii) a model's training error is a poor guide to its real quality; (iii) you need separate **train / validation / test** sets, with the test set used once at the end. Hyperparameters are tuned on validation, never on test.
8. **Preventing overfitting:**
 - **L2 regularization** adds $\tfrac\lambda2w^2$ per weight. It penalizes peaky weight vectors and prefers diffuse ones; in the update, every weight decays linearly toward zero, hence **weight decay**.
 - **L1** adds $\lambda\lvert w\rvert$, producing sparse weights; use it when you want to know which inputs matter, else prefer L2.
 - **Max-norm constraints** cap $\lVert\mathbf w\rVert_2\le c$ (typically 3–4) via projected gradient descent, so weights cannot blow up even with a large learning rate.
 - **Dropout** keeps each neuron with probability $p$ during training: an implicit ensemble of exponentially many thinned networks. Use **inverted dropout** (divide by $p$ at training time) so inference needs no rescaling.
 - **Early stopping** and more data/augmentation round out the toolbox ([Diagram 6](../../DL_DIAGRAMS.md#6-regularization-toolbox)).

## Diagram: forward and backward pass

```mermaid
flowchart LR
    X["Input x"] --> L1["Layer 1<br/>z1 = W1x + b1<br/>h = ReLU(z1)"]
    L1 --> L2["Layer 2<br/>logits = W2h + b2"]
    L2 --> LOSS["Loss<br/>cross-entropy"]
    LOSS -. "dL/dlogits = p - y" .-> G2["Gradients<br/>dW2, db2"]
    G2 -. "propagate through W2<br/>and ReLU mask" .-> G1["Gradients<br/>dW1, db1"]
    G1 --> UPD["Optimizer update<br/>W = W - lr·dW"]
    G2 --> UPD
```

Solid arrows are the forward pass; dotted arrows are backpropagation, which reuses each layer's derivatives for the layer below.

## Worked example: the Fast-Food Problem & Delta Rule

The chapter opens with a single linear neuron estimating unknown prices $w = (w_{\text{burger}}, w_{\text{fries}}, w_{\text{soda}})$ from meal receipts $(x_i, y_i)$, where $y_i = w^\top x_i$ is the total bill.

With squared error $E = \frac{1}{2}\sum_i (y_i - \hat y_i)^2$, the **Delta Rule** updates the weights by

$$\Delta w = \eta\,\frac{1}{N}\sum_{i=1}^{N} (y_i - \hat y_i)\,x_i$$

For example, if the true prices are $(3, 2, 1)$ and we start at $w=(0,0,0)$ with $\eta=0.05$ on five meals, each batch step moves $w$ directly down the quadratic bowl until it recovers $[3.0, 2.0, 1.0]$. Verified in [18_book_and_ref_notebooks_verified.py](../../../concepts_code/18_book_and_ref_notebooks_verified.py).

## Gotchas and interview angles

- Note the book's convention: dropout's $p$ is the **keep** probability; PyTorch's `nn.Dropout(p)` uses the **drop** probability.
- *"Why is it OK to use minibatch gradients?"* Unbiased estimate, controllable variance, and the noise helps.
- *"L1 vs L2?"* Sparse vs diffuse; Laplace vs Gaussian prior ([DL_MATH §13](../../DL_MATH.md#13-initialization-and-regularization-math)).
- *"You tuned on the test set. What is wrong?"* The test score is now optimistic; the test set stopped being unseen.

**Practice:** [Notebooks in NeuralNetworks_Training_Exercise/](../../../NeuralNetworks_Training_Exercise/) (note the fixed scaler bug), [01_mlp_from_scratch_numpy.py](../../../concepts_code/01_mlp_from_scratch_numpy.py), [04_batchnorm_layernorm_dropout.py](../../../concepts_code/04_batchnorm_layernorm_dropout.py).

---

<!-- footnav -->
**[← Back to README](../../../README.md)** · [Book notes index](./README.md) · [Docs map](../../README.md) · ← Prev: [Ch. 03](./03_neural_network.md) · Next: [Ch. 05](./05_pytorch.md) →
<!-- /footnav -->
