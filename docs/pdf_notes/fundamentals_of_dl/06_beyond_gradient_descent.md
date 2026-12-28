# 06. Beyond gradient descent

<!-- nav -->
**[← Back to README](../../../README.md)** · [Book notes index](./README.md) · [Docs map](../../README.md) · ← Prev: [Ch. 05](./05_pytorch.md) · Next: [Ch. 07](./07_convolutional_neural_networks.md) →
<!-- /nav -->

> **Source:** *Fundamentals of Deep Learning*, 2nd ed. (Nithin Buduma, Nikhil Buduma, Joe Papa; O'Reilly, 2022), chapter 6. These are paraphrased study notes with added formulas, code pointers and exam angles, not a reproduction of the book. Index: [README](./README.md).

**Repo sections:** [Cheat sheet §5, §25](../../DL_CONCEPTS_CHEATSHEET.md#25-the-optimization-landscape-saddles-conditioning-and-optimizers) · [DL_MATH §7, §16](../../DL_MATH.md#16-curvature-the-hessian-and-why-plain-gradient-descent-struggles) · [Diagrams 24, 35](../../DL_DIAGRAMS.md#35-why-training-is-hard-and-what-fixes-it) · [Must-know #12, #43–45](../../MUST_KNOW_CONCEPTS.md#book-derived-extras-4150) · code: [03](../../../concepts_code/03_optimizers_and_lr_schedules.py), [14](../../../concepts_code/14_loss_landscape_and_momentum.py)

## The core message

> The hard part of training deep nets is **not** getting stuck in bad local minima. It is finding a good *direction* on a badly conditioned, saddle-filled surface.

## 1. Local minima are mostly a red herring

- **Nonconvex surface:** with only local information (the insect-on-a-map analogy) you cannot know whether a valley is the lowest one.
- **Model identifiability:** permuting the $n$ neurons of a layer gives the same function, so a layer has $n!$ equivalent parameter settings and an $l$-layer net has $(n!)^l$. For a ReLU neuron you can scale incoming weights by $k>0$ and outgoing weights by $1/k$ without changing the function. These copies behave identically on train, validation and test data, so they are **harmless**. Only **spurious** minima (higher error than the global minimum) matter.
- **Empirical evidence** (Goodfellow, Vinyals, Saxe 2014): evaluate the loss along the straight line $\theta_\alpha=\alpha\,\theta_f+(1-\alpha)\,\theta_i$ between a random initialization $\theta_i$ and the trained solution $\theta_f$. For many nets the loss decreases roughly monotonically; there is no troublesome valley in between. The book reproduces this on its MNIST network; [14_loss_landscape_and_momentum.py](../../../concepts_code/14_loss_landscape_and_momentum.py) does it in this repo.

## 2. Flat regions and saddle points

- A **critical point** has $\nabla E=0$: minimum, maximum, or **saddle**.
- Heuristic: if each of the $d$ axis-aligned 1D slices of a random critical point were independently equally likely to look like a min, max or inflection, the chance that all $d$ look like a minimum is about $3^{-d}$. In high dimensions, **saddles vastly outnumber local minima** (Dauphin et al. 2014). Saddles slow SGD but rarely trap it; they are a real problem for methods that solve "$\nabla E=0$" directly (Newton-type second-order methods).

## 3. When the gradient points the wrong way: curvature

The gradient is the steepest direction *locally*, but on elongated elliptical contours it can be nearly 90° off the direction to the minimum, and it changes as you move. Second derivatives capture this in the **Hessian** $H$. A second-order Taylor expansion after a step $-\epsilon\mathbf g$ gives

$$E(\theta-\epsilon\mathbf g)\approx E(\theta)-\epsilon\,\mathbf g^\top\mathbf g+\tfrac12\epsilon^2\,\mathbf g^\top H\mathbf g.$$

The third term is the curvature correction: if $\mathbf g^\top H\mathbf g$ is large relative to $\mathbf g^\top\mathbf g$ the step overshoots. An **ill-conditioned** Hessian (huge ratio between largest and smallest eigenvalue) makes gradients zig-zag. Computing $H$ exactly is too expensive ($d^2$ entries), so practical methods avoid it.

## 4. Momentum

Keep a **velocity**, an exponentially weighted average of past gradients, so oscillating components cancel while consistent components accumulate:

$$\mathbf v_i=m\,\mathbf v_{i-1}-\epsilon\,\mathbf g_i,\qquad\theta_i=\theta_{i-1}+\mathbf v_i.$$

Typical $m=0.9$. Because the effective step grows, momentum often wants a somewhat smaller learning rate. The book illustrates with a random walk smoothed by an EWMA: a larger $m$ gives a smoother path but reacts more slowly to new information.

## 5. A brief view of second-order methods

- **Conjugate gradient:** instead of steepest descent (which keeps undoing progress in other directions and zig-zags), move along *conjugate* directions built from the previous direction.
- **BFGS / L-BFGS:** iteratively approximate the inverse Hessian; L-BFGS reduces the memory cost. Available as `torch.optim.LBFGS`. Still unpopular for large deep nets because of cost and the saddle-point problem.

## 6. Learning-rate adaptation

| Optimizer | Idea | Weakness |
|---|---|---|
| **AdaGrad** | $r\mathrel{+}=g\odot g$, step $\propto g/(\sqrt r+\delta)$: big past gradients shrink that parameter's LR; helps on gently sloped directions | LR can collapse too early on nonconvex problems |
| **RMSProp** | replace the running sum by an EWMA, $r=\rho r+(1-\rho)g\odot g$, so old history is forgotten | no bias correction (zero init bias) |
| **Adam** | momentum (first moment $m$) + RMSProp (second moment $v$) + bias correction $\hat m=m/(1-\beta_1^t)$, $\hat v=v/(1-\beta_2^t)$ | LR may still need tuning (default $10^{-3}$) |

The book derives Adam's correction by expanding $v_i=(1-\beta_2)\sum_k\beta_2^{\,i-k}g_k\odot g_k$, so $\mathbb E[v_i]\approx\mathbb E[g\odot g]\,(1-\beta_2^{\,i})$; divide by $(1-\beta_2^{\,i})$ to remove the bias ([DL_MATH §7](../../DL_MATH.md#7-gradient-descent-momentum-and-adam)).

## Diagram: choosing how to update the weights

```mermaid
flowchart TD
    G["Gradient g"] --> M{"Oscillating or<br/>ill-conditioned?"}
    M -- yes --> MOM["Momentum:<br/>average past gradients"]
    M -- no --> SGD["Plain SGD"]
    MOM --> AD{"Different scales<br/>per parameter?"}
    SGD --> AD
    AD -- yes --> ADAM["RMSProp / Adam:<br/>per-parameter step size"]
    AD -- no --> KEEP["Keep SGD<br/>with momentum"]
    ADAM --> ARCH["Also fix the architecture:<br/>normalization, residuals"]
```

## 7. Philosophy of optimizer choice

There is **no consensus** on which optimizer is best; popular choices are minibatch SGD (± momentum), RMSProp (± momentum), Adam, AdaDelta. The authors stress that most progress came from **architectures that are easier to optimize** (convolutions, residual connections, normalization, attention), not from cleverer optimizers. That is the bridge to the next chapters.

## Gotchas and interview angles

- *"Are local minima the main obstacle?"* No: saddles, flat regions and ill-conditioning are.
- *"Why do saddle points dominate in high dimensions?"* A minimum requires positive curvature in all $d$ directions.
- *"Why can't we just use Newton's method?"* Hessian cost $O(d^2)$ memory, inversion $O(d^3)$, and it is attracted to saddle points.
- *"Why does Adam need bias correction?"* Zero-initialized moment estimates are biased toward 0 early on.

See the generated [Interview Part D questions](../../DL_INTERVIEW_QUESTIONS.md#d2-optimization-landscape).

---

<!-- footnav -->
**[← Back to README](../../../README.md)** · [Book notes index](./README.md) · [Docs map](../../README.md) · ← Prev: [Ch. 05](./05_pytorch.md) · Next: [Ch. 07](./07_convolutional_neural_networks.md) →
<!-- /footnav -->
