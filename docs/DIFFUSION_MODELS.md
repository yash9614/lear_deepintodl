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

## Interview angles

- Why is the training objective of diffusion models simpler than that of GANs?
- What does classifier-free guidance do?
- Why do people run diffusion in latent space rather than pixel space?
- How does the reverse process relate to the score function?

Last updated: 2026-12-21
