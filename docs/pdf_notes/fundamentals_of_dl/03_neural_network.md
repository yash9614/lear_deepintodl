# 03. The neural network: neurons, layers, activations

<!-- nav -->
**[← Back to README](../../../README.md)** · [Book notes index](./README.md) · [Docs map](../../README.md) · ← Prev: [Ch. 02](./02_probability.md) · Next: [Ch. 04](./04_training_feedforward_networks.md) →
<!-- /nav -->

> **Source:** *Fundamentals of Deep Learning*, 2nd ed. (Nithin Buduma, Nikhil Buduma, Joe Papa; O'Reilly, 2022), chapter 3. These are paraphrased study notes with added formulas, code pointers and exam angles, not a reproduction of the book. Index: [README](./README.md).

**Repo sections:** [Cheat sheet §1–2](../../DL_CONCEPTS_CHEATSHEET.md#1-neuron-layer-network) · [DL_MATH §1–2](../../DL_MATH.md#1-vectors-matrices-and-shapes) · [Must-know #1–3](../../MUST_KNOW_CONCEPTS.md#foundations-18) · notebooks: `NeuralNetworks_PyTorch_Exercise/`

## What to take away

- **Machine learning in one sentence:** instead of hand-writing rules, define a parametrized model, a loss that measures how wrong it is, and an optimizer that adjusts the parameters. Traditional programs fail on tasks like recognizing images because no one can write the rules by hand.
- **The neuron:** $y=f\big(\sum_i w_ix_i+b\big)$. A linear perceptron is a neuron with the identity activation. Stack neurons in layers, layers in a **feed-forward network**: information flows one way, with no cycles.
- **Linear neurons are not enough.** Any stack of linear layers is still one linear layer, so the network can only draw a single hyperplane. Non-linear activations are what make depth useful.
- **Activations (the book's trio):** sigmoid $\sigma(z)=1/(1+e^{-z})$ squashes to (0,1); tanh to (−1,1) and is zero-centered; ReLU $\max(0,z)$ is cheap, does not saturate for $z>0$, and is the default hidden activation. Gotchas: sigmoid/tanh saturate (tiny gradients), ReLU can "die" (always 0).
- **Softmax output layer** turns logits into a probability distribution over mutually exclusive classes: $y_i=e^{z_i}/\sum_j e^{z_j}$. Unlike other layers, each softmax output depends on **all** logits in the layer. A confident prediction has one entry near 1; a weak one spreads probability across classes.

## Diagram: from inputs to a prediction

```mermaid
flowchart LR
    X["Inputs<br/>x1 ... xn"] --> Z["Weighted sum<br/>z = w·x + b"]
    Z --> A{"Activation<br/>non-linear?"}
    A -- "no: linear" --> LIN["Stack of layers<br/>= one linear map"]
    A -- "yes: ReLU, sigmoid, tanh" --> H["Hidden layers learn<br/>non-linear features"]
    H --> OUT["Output layer:<br/>linear, sigmoid<br/>or softmax"]
    OUT --> L["Loss vs target"]
```

## Quick reference

| Output layer | Use | Pair with loss |
|---|---|---|
| Linear | regression | MSE |
| Sigmoid | binary / multi-label | BCE (`BCEWithLogitsLoss` on logits) |
| Softmax | one label out of $K$ | cross-entropy (`CrossEntropyLoss` on logits) |

## Gotchas and interview angles

- Feeding softmax probabilities into `CrossEntropyLoss` is the double-softmax bug fixed in this repo ([GAP_ANALYSIS #1](../../GAP_ANALYSIS.md#1-softmax-inside-the-model--crossentropyloss-real-bug-slows-learning)).
- *"Why can't a perceptron learn XOR, and what fixes it?"* One hyperplane; add a hidden non-linear layer ([Interview B1.1](../../DL_INTERVIEW_QUESTIONS.md#b1-foundations)).
- *"What is the universal approximation idea?"* One hidden layer with enough units can approximate any continuous function on a compact set, but says nothing about how hard it is to *train* or how many units are needed.

**Practice:** [01_mlp_from_scratch_numpy.py](../../../concepts_code/01_mlp_from_scratch_numpy.py).

---

<!-- footnav -->
**[← Back to README](../../../README.md)** · [Book notes index](./README.md) · [Docs map](../../README.md) · ← Prev: [Ch. 02](./02_probability.md) · Next: [Ch. 04](./04_training_feedforward_networks.md) →
<!-- /footnav -->
