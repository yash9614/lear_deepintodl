# Generative Models & Interpretability — Key Concepts

Synthesized from *Fundamentals of Deep Learning* (Buduma et al.).  
Covers generative modeling (GANs, VAEs, score-based) and interpretability methods. Complements existing notes.

---

## 1. Discriminative vs Generative Models

- **Discriminative**: Learn $p(y|x)$ — map input to label (classification, regression). Easier; only needs to separate classes.
- **Generative**: Learn $p(x)$ or $p(x,z)$ — model the full data distribution. Harder; can generate new samples and implicitly learn latent factors (digit identity, style, thickness, etc. in MNIST).

Generative modeling is a harder problem but enables sampling, data augmentation, and representation learning.

---

## 2. Generative Adversarial Networks (GANs)

Introduced by Goodfellow et al. (2014).

- **Generator**: Maps noise $z \sim p(z)$ (e.g., Gaussian) → fake sample $G(z)$.
- **Discriminator**: Classifies real vs. fake samples.
- **Training**: Minimax game — generator tries to fool discriminator; discriminator tries to distinguish real from fake.
- As generator improves, discriminator’s job becomes harder → equilibrium when generator produces realistic samples.
- Known challenges: mode collapse, training instability, vanishing gradients for generator.

**Intuition**: Two networks in competition; the generator learns by trying to win the game against the discriminator.

---

## 3. Variational Autoencoders (VAEs)

Introduced by Kingma & Welling (2014). More probabilistic than GANs.

- Assumes latent variables $z$ generate observed data $x$: $p(x,z) = p(x|z)p(z)$.
- **Prior** $p(z)$: usually standard Gaussian.
- **Encoder** approximates posterior $q_\phi(z|x)$.
- **Decoder** models $p_\theta(x|z)$.
- Training maximizes Evidence Lower Bound (ELBO): reconstruction term + KL divergence regularizer that keeps $q(z|x)$ close to the prior.
- Enables both generation (sample $z$, decode) and structured latent representations.

**Key difference from standard autoencoder**: Probabilistic latent space with explicit prior → smoother interpolation and better generation.

---

## 4. Score-Based Generative Models

- Learn the **score** $\nabla_x \log p(x)$ (gradient of log-density).
- Generation via Langevin dynamics or reverse diffusion processes.
- Related to denoising score matching.
- Foundation for modern diffusion models (iteratively denoise from pure noise).

---

## 5. Methods in Interpretability

Neural networks are often called “opaque” because the composition of learned weights is a complex function.

### Saliency Mapping
- Compute gradient of output w.r.t. input.
- High-magnitude gradient positions indicate inputs that most influence the prediction.
- Can be noisy at pixel level.

### Other Techniques Mentioned
- **Permutation Feature Importance**: Shuffle a feature and measure drop in performance.
- **Partial Dependence Plots (PDP)**: Show average effect of a feature while marginalizing others.
- **Extractive Rationalization**: Identify minimal subsets of input that justify the prediction.
- Decision trees and linear models are inherently more interpretable; post-hoc methods are needed for deep nets.

**Industrial note**: Interpretability is increasingly required in high-stakes domains (healthcare, finance, regulated systems).

---

## 6. Transition to Self-Attention & Transformers

- Early attention (Bahdanau et al., 2015): feed-forward network computes alignment scores between encoder states and current decoder state.
- **Scaled dot-product attention**: Simpler and more efficient — alignment via dot products, scaled by $\sqrt{d_k}$, then softmax.
- Self-attention allows every token to attend to every other token in parallel.
- Transformers largely replaced LSTMs for sequence tasks due to parallelization and better long-range dependency modeling.

(See `TRANSFORMERS_IN_DEPTH.md` for full architectural details.)

---

## How This Fits

| Document | Focus |
|----------|-------|
| `FUNDAMENTALS_DL_SUMMARY.md` | High-level foundations |
| `BOOK_CONCEPTS_EXPANDED.md` | Optimizers, CNNs, autoencoders, sequence basics |
| `GENERATIVE_AND_INTERPRETABILITY.md` | GANs, VAEs, score-based, interpretability |
| `TRANSFORMERS_IN_DEPTH.md` | Attention math and modern variants |

**See also (added 2026-12-14):** [chapter 10 notes (generative models)](../docs/pdf_notes/fundamentals_of_dl/10_generative_models.md) · [chapter 11 notes (interpretability)](../docs/pdf_notes/fundamentals_of_dl/11_interpretability.md) · demos [09_autoencoder_and_vae.py](../concepts_code/09_autoencoder_and_vae.py), [10_gan_1d.py](../concepts_code/10_gan_1d.py), [15](../concepts_code/15_interpretability_permutation_and_pdp.py), [16](../concepts_code/16_score_matching_and_langevin.py) · diagrams [18](../docs/DL_DIAGRAMS.md#18-variational-autoencoder), [19](../docs/DL_DIAGRAMS.md#19-gan-training-step), [40](../docs/DL_DIAGRAMS.md#40-three-families-of-generative-models), [41](../docs/DL_DIAGRAMS.md#41-choosing-an-interpretability-method).
