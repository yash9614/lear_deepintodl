# 10. Generative models: GANs, VAEs and score-based models

<!-- nav -->
**[← Back to README](../../../README.md)** · [Book notes index](./README.md) · [Docs map](../../README.md) · ← Prev: [Ch. 09](./09_models_for_sequence_analysis.md) · Next: [Ch. 11](./11_interpretability.md) →
<!-- /nav -->

> **Source:** *Fundamentals of Deep Learning*, 2nd ed. (Nithin Buduma, Nikhil Buduma, Joe Papa; O'Reilly, 2022), chapter 10. These are paraphrased study notes with added formulas, code pointers and exam angles, not a reproduction of the book. Index: [README](./README.md).

**Repo sections:** [Cheat sheet §19–20, §27](../../DL_CONCEPTS_CHEATSHEET.md#27-score-based-generative-models-and-langevin-dynamics) · [DL_MATH §14–15, §20](../../DL_MATH.md#20-score-functions-langevin-dynamics-and-denoising-score-matching) · [Diagrams 18, 19, 40](../../DL_DIAGRAMS.md#40-three-families-of-generative-models) · [Must-know #33–34, #48](../../MUST_KNOW_CONCEPTS.md#book-derived-extras-4150) · code: [09](../../../concepts_code/09_autoencoder_and_vae.py), [10](../../../concepts_code/10_gan_1d.py), [16](../../../concepts_code/16_score_matching_and_langevin.py)

A generative model learns (implicitly or explicitly) the data distribution $p(x)$ so it can produce new samples. The chapter presents three families that differ in *what they model*.

## 1. GANs: an implicit model trained by a game

- **Generator** $G$ maps noise $z\sim p(z)$ to a sample; $G$ is deterministic but implicitly defines a distribution $p_g(x)$ that we can sample but cannot evaluate. **Discriminator** $D$ outputs the probability that $x$ came from the dataset.
- The two play a **minimax game**:
$$\min_G\max_D\ \mathbb E_{x\sim p_{data}}[\log D(x)]+\mathbb E_{z\sim p(z)}[\log(1-D(G(z)))].$$
- For fixed $G$ the optimal discriminator is $D^*(x)=\dfrac{p_{data}(x)}{p_{data}(x)+p_g(x)}$ (a Bayes-rule posterior). At the optimum $p_g=p_{data}$, so $D^*\equiv\tfrac12$: the discriminator is "perfectly confused" ([DL_MATH §15](../../DL_MATH.md#15-gan-minimax-objective)).
- Practical notes: use the non-saturating generator loss, keep $G$ and $D$ balanced, watch for **mode collapse** and unstable training.

## 2. VAEs: an explicit latent-variable model

- Assume unobserved latents $z$ generate data: $p(x,z)=p_\theta(x\mid z)\,p(z)$ with a simple prior (Gaussian). The **decoder** is $p_\theta(x\mid z)$; the true posterior $p(z\mid x)$ is intractable, so the **encoder** $q_\phi(z\mid x)$ approximates it (a Gaussian whose mean and standard deviation are outputs of the network). The coin-flip analogy: a prior over the coin bias updated to a posterior as flips arrive.
- Two key ideas of Kingma and Welling: (1) the **ELBO**, $\mathbb E_{q}[\log p_\theta(x\mid z)]-\mathrm{KL}(q_\phi(z\mid x)\Vert p(z))$, is a tractable lower bound on $\log p(x)$; (2) the **reparameterization trick** $z=\mu+\sigma\odot\epsilon$ makes sampling differentiable. Closed-form KL for Gaussians: $\tfrac12\sum_j(\mu_j^2+\sigma_j^2-\log\sigma_j^2-1)$ ([DL_MATH §14](../../DL_MATH.md#14-kl-divergence-and-the-vae-elbo)).
- The book implements a VAE on MNIST (784 → 200 hidden → 20 latent mean and variance heads, decoder back to 784). If decoder log-likelihoods stay low, the approximate posterior may not be expressive enough: **increase the latent size** and retrain.
- Generation: sample $z\sim p(z)$, decode. Trade-off: samples are often blurrier than GANs but training is stable and gives a smooth latent space.

## 3. Score-based models: model the gradient of the log density

- **Langevin dynamics** (an MCMC method) samples from $p(x)$ using only its **score** $\nabla_x\log p(x)$:
$$x_{i+1}=x_i+\eta\,\nabla_x\log p(x_i)+\sqrt{2\eta}\,\epsilon,\qquad\epsilon\sim\mathcal N(0,I).$$
 Without the noise it would be gradient ascent to a mode; the noise keeps exploring high-density regions instead of collapsing to one point.
- Problem: we do not know $p$. Even modelling it directly requires a normalizing constant $Z(\theta)=\int q_\theta(x)dx$, which is intractable. **Key trick:** the score of the unnormalized density equals the score of the normalized one, $\nabla_x\log q_\theta=\nabla_x\log p_\theta$, because $\log Z(\theta)$ does not depend on $x$.
- So learn the score directly by **score matching** (Hyvärinen 2005): minimize $\mathbb E\lVert s_\theta(x)-\nabla_x\log p(x)\rVert^2$.
- **Denoising score matching** (Vincent 2011) connects this to denoising autoencoders: corrupt data with Gaussian noise $x'=x+\sigma\epsilon$; the denoiser's job is equivalent to learning the score of the noisy-data distribution, avoiding the unknown $\nabla\log p$ ([DL_MATH §20](../../DL_MATH.md#20-score-functions-langevin-dynamics-and-denoising-score-matching)). This line of work leads directly to modern diffusion models.

## Diagram: three families of generative models

```mermaid
flowchart TD
    Z["Noise or latent z"] --> GAN["GAN generator<br/>z to sample"]
    GAN --> D{"Discriminator:<br/>real or fake?"}
    D -. "adversarial signal" .-> GAN
    X["Data x"] --> ENC["VAE encoder<br/>mu, sigma"]
    ENC --> ZR["z = mu + sigma·eps"]
    ZR --> DEC["VAE decoder<br/>reconstruction"]
    X --> NOISE["Score-based:<br/>add noise"]
    NOISE --> SCORE["Learn score<br/>by denoising"]
    SCORE --> LANG["Sample with<br/>Langevin steps"]
```

## Side-by-side

| | GAN | VAE | Score-based |
|---|---|---|---|
| Models | implicit $p_g$ via $G(z)$ | explicit $p_\theta(x\mid z)$ + encoder | the score $\nabla_x\log p(x)$ |
| Training signal | adversarial game | ELBO (reconstruction + KL) | (denoising) score matching |
| Sampling | one forward pass | one decoder pass | iterative Langevin steps |
| Typical issue | instability, mode collapse | blurry samples | slow sampling |
| Likelihood | none | lower bound | none (unnormalized) |

[Diagram 40](../../DL_DIAGRAMS.md#40-three-families-of-generative-models) shows the same comparison as a flow.

## Key derivations from the chapter

- **Optimal GAN discriminator & Jensen-Shannon divergence:** for a fixed generator distribution $p_g(x)$, maximizing $p_{\text{data}}(x)\log D(x) + p_g(x)\log(1-D(x))$ pointwise gives
  $$D^*(x) = \frac{p_{\text{data}}(x)}{p_{\text{data}}(x) + p_g(x)}$$
  Plugging $D^*$ back into the minimax objective yields $2\,\mathrm{JSD}(p_{\text{data}} \,\|\, p_g) - \log 4$, which is minimized at $p_g = p_{\text{data}}$ (where $D^*(x) = \tfrac{1}{2}$ everywhere).
- **VAE closed-form Gaussian KL:** with prior $p(z)=\mathcal{N}(0,I)$ and diagonal posterior $q_\phi(z|x)=\mathcal{N}(\mu,\operatorname{diag}(\sigma^2))$, the KL term in the ELBO needs no Monte Carlo sampling:
  $$\mathrm{KL}\big(q_\phi(z|x)\,\|\,p(z)\big) = -\frac{1}{2}\sum_{j=1}^{d}\big(1 + \log\sigma_j^2 - \mu_j^2 - \sigma_j^2\big)$$
  Verified against a 200,000-sample Monte Carlo estimate in [18_book_and_ref_notebooks_verified.py](../../../concepts_code/18_book_and_ref_notebooks_verified.py).
- **Why multi-scale noise (Annealed Langevin dynamics) matters:** plain score matching fails in low-density regions between separated modes, so Langevin chains miss the true mode weights (as seen in [16_score_matching_and_langevin.py](../../../concepts_code/16_score_matching_and_langevin.py)). Perturbing the data across a decreasing noise ladder $\sigma_1 > \sigma_2 > \dots > \sigma_L$ fills low-density valleys at large $\sigma$ (recovering global mode weights) and sharpens details at small $\sigma$.

## Gotchas and interview angles

- *"Why can't you compute $p_g(x)$ for a GAN?"* It is defined implicitly by pushing noise through $G$.
- *"Why the reparameterization trick?"* Sampling is not differentiable; moving the randomness into $\epsilon$ is.
- *"Why is the partition function not a problem for score matching?"* It disappears under $\nabla_x\log$.
- *"GAN vs VAE vs diffusion?"* See the table.

---

<!-- footnav -->
**[← Back to README](../../../README.md)** · [Book notes index](./README.md) · [Docs map](../../README.md) · ← Prev: [Ch. 09](./09_models_for_sequence_analysis.md) · Next: [Ch. 11](./11_interpretability.md) →
<!-- /footnav -->
