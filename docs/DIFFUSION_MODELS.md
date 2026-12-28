# Diffusion Models (Practical Overview)

<!-- nav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · [Roadmap Phase 8](../ROADMAP.md#phase-8-generative-models)
<!-- /nav -->

Deeper notes on modern generative models beyond the GANs and VAEs already covered in the repo.

## Core Idea

Diffusion models learn to reverse a gradual noising process.

1. **Forward process**: repeatedly add Gaussian noise until the data becomes pure noise.
2. **Reverse process**: train a network to predict the noise (or the clean image) at each step and iteratively denoise.

The training objective is typically a simple noise-prediction loss (mean-squared error), which is stable compared with the minimax game of GANs.

## Denoising Diffusion Probabilistic Models (DDPM)

- Parameterize the reverse step as a Gaussian whose mean depends on the predicted noise.
- Sample by starting from pure noise and running the reverse process for many steps (often 50–1000).
- Sampling can be accelerated with DDIM, DPM-Solver, or other fast samplers.

**Key practical knobs**
- Number of diffusion steps (training vs sampling can differ).
- Noise schedule (linear, cosine).
- Guidance scale for conditional generation.

## Diagram: DDPM training and sampling

```mermaid
flowchart LR
    X0["Clean data x0"] --> FWD["Forward process:<br/>add noise at step t"]
    EPS["Noise eps"] --> FWD
    FWD --> XT["Noisy xt"]
    XT --> NET["Network predicts<br/>the noise"]
    T["Step t<br/>embedding"] --> NET
    NET --> LOSS["MSE between<br/>true and predicted noise"]
    EPS --> LOSS
    NOISE["Start from<br/>pure noise xT"] --> REV["Reverse steps:<br/>denoise t to t-1"]
    NET -.-> REV
    REV --> OUT["Generated sample"]
```

## Score-Based and Continuous Views

- Score function = gradient of the log-density.
- Langevin dynamics and SDEs connect the discrete DDPM steps to continuous-time formulations.
- The repo already has a 1-D score-matching demo: [16_score_matching_and_langevin.py](../concepts_code/16_score_matching_and_langevin.py).

## Conditional Generation (Modern Practice)

- **Classifier-free guidance**: train with and without the condition; at inference, amplify the difference. Used heavily in text-to-image models.
- **Latent diffusion** (Stable Diffusion style): run diffusion in a compressed latent space of a VAE. Much cheaper than pixel-space diffusion.
- Conditioning signals: text embeddings (CLIP), class labels, control images (ControlNet), etc.

## Comparison with Earlier Generative Models

| Model | Strengths | Weaknesses |
|-------|-----------|------------|
| GAN | Fast sampling once trained | Unstable training, mode collapse |
| VAE | Stable, probabilistic latent space | Often blurrier samples |
| Diffusion | High quality, stable training | Slow sampling (mitigated by fast samplers and latent space) |

## Practical Starting Points

- Hugging Face Diffusers library for fine-tuning or inference.
- Small experiments: train a tiny DDPM on MNIST or a 2-D point cloud.
- Related repo notes: [GENERATIVE_AND_INTERPRETABILITY.md](../Krish_Naik_Bootcamp_DL/GENERATIVE_AND_INTERPRETABILITY.md), [cheat sheet §27](./DL_CONCEPTS_CHEATSHEET.md#27-score-based-generative-models-and-langevin-dynamics).

## Hands-on: train a tiny DDPM on 2-D data

[concepts_code/20_ddpm_toy.py](../concepts_code/20_ddpm_toy.py) trains a small DDPM on a ring of 8 Gaussians and runs in seconds on CPU. It shows the four pieces above in code:

1. **Forward process.** With a linear $\beta$ schedule, $\bar\alpha_t = \prod_{s \le t} (1 - \beta_s)$ and $x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon$, $\epsilon \sim \mathcal N(0, I)$. The script prints $\bar\alpha_t$ at four noise levels; at the last step it is close to 0, so $x_T$ is almost pure noise.
2. **Noise-prediction network.** An MLP takes $x_t$ and a sinusoidal embedding of $t$ and predicts the noise.
3. **Loss.** $\|\epsilon - \epsilon_\theta(x_t, t)\|^2$, averaged over random data points and random time steps.
4. **Ancestral sampling.** Start from $x_T \sim \mathcal N(0, I)$ and go backwards:

$$
x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\, \epsilon_\theta(x_t, t)\right) + \sigma_t z, \qquad z \sim \mathcal N(0, I), \ \sigma_t = \sqrt{\beta_t}
$$

with no noise added at the last step.

Measured on one CPU run (3,000 training steps, $T = 200$): mean noise-prediction loss 0.5427 over the first 50 steps and 0.2704 over the last 200; 94.2% of 2,048 generated points land on the ring (data: 100%); all 8 modes are covered, with mode shares between 0.101 and 0.168 (uniform would be 0.125). See [Diagram 49](./DL_DIAGRAMS.md#49-ddpm-forward-noising-training-and-ancestral-sampling).

The noise prediction $\epsilon_\theta$ is proportional to the score: $\nabla_{x_t} \log q(x_t \mid x_0) = -\epsilon / \sqrt{1 - \bar\alpha_t}$. That links this demo to the score-matching script [16_score_matching_and_langevin.py](../concepts_code/16_score_matching_and_langevin.py).

## Interview angles

- Why is the training objective of diffusion models simpler than that of GANs?
- What does classifier-free guidance do?
- Why do people run diffusion in latent space rather than pixel space?
- How does the reverse process relate to the score function?

Last updated: 2026-12-21
