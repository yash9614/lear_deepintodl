# Foundations Supplement — Additional Book Insights

Short supplement of foundational ideas from *Fundamentals of Deep Learning* that complement the existing notes.

---

## 1. Information Theory Basics

- **Entropy**: Measures uncertainty in a probability distribution. Higher entropy = more unpredictable.
- **Cross-entropy**: Measures how well one distribution approximates another. This is the basis of classification losses.
- **KL Divergence**: Measures how one distribution differs from another. Appears in VAEs (as a regularizer) and in some generative models.

These concepts explain *why* CrossEntropyLoss works well for classification.

---

## 2. Backpropagation Intuition

- We cannot directly know what hidden units should do.
- Instead, we compute how the error changes when we change a hidden activation, then trace that back to the weights.
- This is done efficiently via the chain rule, working backward from the output.
- Classic reference: Rumelhart, Hinton & Williams (1986).

**Practical takeaway**: You rarely implement backprop by hand today, but understanding the chain-rule flow helps debug vanishing/exploding gradients.

---

## 3. Why Mini-batch Works (Learning Theory Note)

- Full-batch gradient descent is often intractable for large datasets.
- Stochastic and mini-batch updates are theoretically justified as noisy but unbiased estimates of the true gradient.
- The noise can even help escape poor local minima.
- Mini-batch size trades off gradient accuracy vs. computational efficiency and generalization.

---

## 4. Linear Algebra Reminders (for Deep Learning)

- **Column space**: Span of the columns of a weight matrix — related to what linear transformations a layer can produce.
- **Null space**: Inputs that are mapped to zero — can relate to information loss.
- **Eigenvectors / Eigenvalues**: Appear in analyses of optimization landscapes and in PCA.

These are useful when reading papers on optimization or representation learning.

---

## 5. Neuron Limitations

- A single linear neuron can only solve linearly separable problems.
- Non-linear activations (ReLU, sigmoid, tanh) are what allow networks to model complex functions.
- Softmax converts raw scores into a probability distribution over classes.

---

## How This Fits

| Topic | Existing Coverage | This Supplement |
|-------|-------------------|-----------------|
| Losses | CrossEntropy mentioned | Entropy / KL intuition |
| Training | Backprop high-level | Chain-rule intuition |
| Optimizers | Adam, SGD | Why mini-batch is theoretically OK |
| Math | Limited | Column/null space, eigenvalues |

Use alongside `FUNDAMENTALS_DL_SUMMARY.md` and `MOST_IMPORTANT_CONCEPTS.md`.

Last updated: 2026-11-30

**See also (added 2026-12-14):** derivations in [../docs/DL_MATH.md](../docs/DL_MATH.md), chapter notes in [../docs/pdf_notes/fundamentals_of_dl/](../docs/pdf_notes/fundamentals_of_dl/README.md) (chapters 1-5), runnable demos in [../concepts_code/](../concepts_code/README.md).
