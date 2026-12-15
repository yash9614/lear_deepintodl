# 01. Linear algebra for deep learning

<!-- nav -->
**[← Back to README](../../../README.md)** · [Book notes index](./README.md) · [Docs map](../../README.md) · Next: [Ch. 02](./02_probability.md) →
<!-- /nav -->

> **Source:** *Fundamentals of Deep Learning*, 2nd ed. (Nithin Buduma, Nikhil Buduma, Joe Papa; O'Reilly, 2022), chapter 1. These are paraphrased study notes with added formulas, code pointers and exam angles, not a reproduction of the book. Index: [README](./README.md).

**Repo sections:** [DL_MATH §1, §3, §19](../../DL_MATH.md#1-vectors-matrices-and-shapes) · [Cheat sheet §28](../../DL_CONCEPTS_CHEATSHEET.md#28-linear-algebra-probability-and-information-refresher) · [Must-know #41](../../MUST_KNOW_CONCEPTS.md#book-derived-extras-4150)

## What to take away

1. **Matrices are the data structure of deep learning.** A dataset is an $n\times d$ matrix (rows = samples, columns = features); a layer's weights are a matrix. The matrix hides labels and units, so you must track what each row and column means yourself.
2. **Matrix product** $(AB)_{ij}=\sum_k A_{ik}B_{kj}$ needs matching inner dimensions ($m\times k$ times $k\times n$ gives $m\times n$). It is **associative and distributive but not commutative**. There is no matrix division; the substitute is the **inverse** $A^{-1}$ with $AA^{-1}=I$, which exists only for square, full-rank matrices.
3. **Two ways to read $AB$.** (a) Entry $(i,j)$ is the dot product of row $i$ of $A$ with column $j$ of $B$. (b) Column $j$ of $AB$ is $A$ applied to column $j$ of $B$. View (b) makes a layer $XW^\top$ easy to see: every sample is transformed by the same map.
4. **Matrix-vector product as a linear combination.** $A\mathbf v$ is a combination of the columns of $A$ weighted by the entries of $\mathbf v$. That motivates the next two spaces.
5. **Column space $C(A)$** = all outputs $A\mathbf v$ (everything the layer can produce). If $C(A)$ has lower dimension than the output space, some targets are unreachable by that linear layer.
6. **Null space $N(A)$** = all $\mathbf v$ with $A\mathbf v=\mathbf 0$ (information the layer throws away). A wide layer ($n_{in}>n_{out}$) always has a non-trivial null space. **Rank** = dimension of the column space = $n_{in}-\dim N(A)$.
7. **Eigenvectors/eigenvalues** (square matrices only): $A\mathbf v=c\,\mathbf v$. The matrix just rescales these directions. They matter in deep learning for PCA, for the curvature of the loss (the Hessian's eigenvalues, [chapter 6 notes](./06_beyond_gradient_descent.md)), and for gradient flow through repeated products (powers of $W$ scale by $c^k$, the root of vanishing/exploding gradients in RNNs).

## Worked example: rank and the null space

For $A=\begin{pmatrix}1&2&3\\2&4&6\end{pmatrix}$ the second row is $2\times$ the first, so rank$(A)=1$, the column space is a line in $\mathbb R^2$, and the null space is a plane in $\mathbb R^3$ ($\dim N=3-1=2$): e.g. $(2,-1,0)$ and $(3,0,-1)$ both map to $\mathbf 0$.

## Gotchas and interview angles

- Shape errors are the most common bug: write shapes in comments (`(B, n_in) @ (n_in, n_out)`).
- Eigenvalues are defined only for square matrices; for rectangular matrices use the **SVD**, which PCA is closely tied to ([chapter 8](./08_embeddings_and_representation_learning.md)).
- Matrix **inversion** is almost never done in deep learning: we solve by gradient descent. Know why (cost, conditioning).
- Interview: *"What does it mean for a weight matrix to be rank-deficient?"* Several input directions collapse to the same output, so the layer loses information; low-rank structure is exactly what LoRA exploits on purpose ([Interview C-30](../../DL_INTERVIEW_QUESTIONS.md#c4-recent-topics)).

**Practice:** `numpy.linalg.matrix_rank`, `numpy.linalg.eig`, `numpy.linalg.svd`; [01_mlp_from_scratch_numpy.py](../../../concepts_code/01_mlp_from_scratch_numpy.py) for shape bookkeeping.

---

<!-- footnav -->
**[← Back to README](../../../README.md)** · [Book notes index](./README.md) · [Docs map](../../README.md) · Next: [Ch. 02](./02_probability.md) →
<!-- /footnav -->
