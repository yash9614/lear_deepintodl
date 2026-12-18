# 08. Embeddings and representation learning

<!-- nav -->
**[← Back to README](../../../README.md)** · [Book notes index](./README.md) · [Docs map](../../README.md) · ← Prev: [Ch. 07](./07_convolutional_neural_networks.md) · Next: [Ch. 09](./09_models_for_sequence_analysis.md) →
<!-- /nav -->

> **Source:** *Fundamentals of Deep Learning*, 2nd ed. (Nithin Buduma, Nikhil Buduma, Joe Papa; O'Reilly, 2022), chapter 8. These are paraphrased study notes with added formulas, code pointers and exam angles, not a reproduction of the book. Index: [README](./README.md).

**Repo sections:** [Cheat sheet §19, §22](../../DL_CONCEPTS_CHEATSHEET.md#19-autoencoders-and-vaes) · [DL_MATH §19](../../DL_MATH.md#19-eigenvectors-pca-and-the-svd) (PCA via eigenvectors) · [Diagrams 18, 37, 38](../../DL_DIAGRAMS.md#37-pca-vs-autoencoder-vs-denoising-and-sparse-autoencoders) · [Must-know #27, #33](../../MUST_KNOW_CONCEPTS.md#modern-practice-and-deployment-3340) · code: [09](../../../concepts_code/09_autoencoder_and_vae.py), [12](../../../concepts_code/12_word_embeddings_skipgram.py)

## Why learn lower-dimensional representations

Raw inputs are huge and redundant. A good low-dimensional **code** keeps the information that matters, makes downstream learning cheaper, and can be visualized.

## PCA (the linear baseline)

- Find orthogonal axes ordered by variance (variance as a proxy for information). With data matrix $X\in\mathbb R^{n\times d}$ (z-scored), take the top $m$ eigenvectors $W\in\mathbb R^{d\times m}$ of $\tfrac1n X^\top X$ and embed $T=XW$. Closely related to the SVD.
- **Limitation:** it only finds linear structure. For points on two concentric circles every direction has the same variance, so PCA cannot separate them, although a polar transform ($r$, angle) would. We need **nonlinear** dimensionality reduction.

## Autoencoders

- **Encoder** $f$ maps input to a bottleneck code; **decoder** $g$ reconstructs. Train with reconstruction loss ($\lVert x-g(f(x))\rVert^2$ or cross-entropy). The book builds a MNIST autoencoder in PyTorch. A linear autoencoder with MSE learns the same subspace as PCA; nonlinear layers go beyond it.
- **Denoising autoencoder** (Vincent et al. 2008): corrupt the input (e.g. zero out a fraction of pixels), reconstruct the **clean** input. The model cannot just copy; it must learn structure that survives corruption, like a brain filling in a noisy digit. ([09_autoencoder_and_vae.py](../../../concepts_code/09_autoencoder_and_vae.py) shows about a 6x lower reconstruction error with denoising.)
- **Sparse autoencoder:** dense codes entangle many features in every component, so changing the input changes the code unpredictably. Add a **sparsity penalty** (e.g. an L1 term on activations, or a KL penalty toward a small target activation) so each input uses few code units. Codes become closer to one-component-per-feature and more **interpretable**, and an over-complete code (wider than the input) cannot simply copy the input.

## When context is more informative than the input

For words, one-hot vectors are orthogonal and say nothing about meaning, but a word's **context** does. Two ways to use context: predict the target from its context (CBOW) or predict context words from the target (**skip-gram**).

## Word2Vec

- **CBOW:** encode the whole context, predict the target word; works better on small datasets.
- **Skip-gram:** from a target word, predict one context word. For "the boy went to the bank" with window 1, the pair (context, target) $([\text{the},\text{went}],\text{boy})$ becomes the training pairs (boy, the) and (boy, went).
- **Encoder = lookup table** with $V$ rows (`nn.Embedding(V, d)`); looking up row $i$ equals multiplying the table by a one-hot vector, but is far cheaper.
- **Decoder trick (noise-contrastive estimation / negative sampling):** a full softmax over a huge vocabulary is expensive, so instead train a binary classifier to distinguish the true context word from a few randomly sampled non-context words. Word2Vec is not deep, but it shows the general strategy of **learning embeddings from context**, reused for skip-thought vectors and, much later, masked-language-model pretraining.

## Sparse autoencoder KL penalty

To keep an over-complete autoencoder from learning the identity function—and to encourage more interpretable, part-like features—a **sparse autoencoder** constrains the average activation $\hat\rho_j = \frac{1}{N}\sum_{i=1}^{N} h_j(x_i)$ of each hidden unit $j$ to stay near a small target $\rho$ (e.g. $\rho = 0.05$):

$$\mathcal{L}_{\text{sparse}} = \mathcal{L}_{\text{recon}} + \beta \sum_{j=1}^{H} \mathrm{KL}(\rho \,\|\, \hat\rho_j), \qquad \mathrm{KL}(\rho \,\|\, \hat\rho_j) = \rho\log\frac{\rho}{\hat\rho_j} + (1-\rho)\log\frac{1-\rho}{1-\hat\rho_j}$$

The penalty is $0$ when $\hat\rho_j = \rho$ and grows sharply as $\hat\rho_j \to 0$ or $1$ (checked numerically in [18_book_and_ref_notebooks_verified.py](../../../concepts_code/18_book_and_ref_notebooks_verified.py)).

## Gotchas and interview angles

- *"PCA vs autoencoder?"* Linear vs nonlinear; closed-form vs trained.
- *"Why can an over-complete autoencoder learn nothing useful?"* It can copy; denoising or sparsity prevents the identity solution.
- *"Why negative sampling?"* Avoids normalizing over $V$ words; cost depends on the number of negatives instead of $V$.
- *"One-hot vs embedding?"* Orthogonal and huge vs dense with similarity structure.

---

<!-- footnav -->
**[← Back to README](../../../README.md)** · [Book notes index](./README.md) · [Docs map](../../README.md) · ← Prev: [Ch. 07](./07_convolutional_neural_networks.md) · Next: [Ch. 09](./09_models_for_sequence_analysis.md) →
<!-- /footnav -->
