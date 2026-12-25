# 8 Types of Neural Networks

An intuitive visual overview of the major neural network architectures covered in this repository and beyond.

![8 Types of Neural Networks](./images/8_types_of_neural_networks.jpg)

---

## 1. MLP — Multilayer Perceptron

**Idea**: Fully connected layers. Each neuron combines weighted inputs with a bias, then applies a non-linearity.

$$h^{(l)} = \sigma(W^{(l)} h^{(l-1)} + b^{(l)})$$

**Use for**: Tabular data, simple classification and regression.

**In this repo**: [Neural Networks notebook](../NeuralNetworks_PyTorch_Exercise/Neural_Networks_PyTorch_Solutions_Clean.ipynb), [script 01](../concepts_code/01_mlp_from_scratch_numpy.py)

---

## 2. CNN — Convolutional Neural Network

**Idea**: Slide small filters over spatial data (images) to detect local patterns. Early layers find edges; deeper layers find objects.

**Use for**: Images, video, any grid-like data.

**In this repo**: [CNN notebook](../CNN_Exercise/CNNs_Solutions_Clean.ipynb), [script 05](../concepts_code/05_cnn_shapes_and_resnet_block.py)

---

## 3. LSTM — Long Short-Term Memory

**Idea**: Process sequences step by step. Gates (forget, input, output) decide what to remember and what to discard, solving vanishing gradients in plain RNNs.

$$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$$

**Use for**: Time series, short text, speech (before Transformers).

**In this repo**: [script 06](../concepts_code/06_rnn_lstm_gru_pytorch.py), Streamlit apps

---

## 4. Transformer

**Idea**: Every token attends to every other token in parallel via scaled dot-product attention. No recurrence needed.

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

**Use for**: Language, code, multimodal models (LLMs).

**In this repo**: [Transformers notebook](../Transformers_Exercise/Transformers_Solutions_Clean.ipynb), [script 08](../concepts_code/08_transformer_from_scratch.py), [TRANSFORMERS_IN_DEPTH.md](../Krish_Naik_Bootcamp_DL/TRANSFORMERS_IN_DEPTH.md)

---

## 5. Autoencoder

**Idea**: Compress data into a small bottleneck, then reconstruct it. The bottleneck learns a compact representation.

$$L = \|x - \hat{x}\|^2$$

**Use for**: Dimensionality reduction, denoising, anomaly detection.

**In this repo**: [script 09](../concepts_code/09_autoencoder_and_vae.py)

---

## 6. GAN — Generative Adversarial Network

**Idea**: A generator creates fake samples; a discriminator tries to tell real from fake. They improve together until the fakes look real.

$$\min_G \max_D \; \mathbb{E}_{x \sim p_{\text{data}}}[\log D(x)] + \mathbb{E}_{z \sim p_z}[\log(1 - D(G(z)))]$$

**Use for**: Image generation, data augmentation.

**In this repo**: [script 10](../concepts_code/10_gan_1d.py)

---

## 7. Diffusion Model

**Idea**: Gradually add noise to data, then train a model to reverse the process. Start from pure noise and iteratively denoise to generate samples.

$$x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon$$

**Use for**: High-quality image and audio generation (Stable Diffusion, etc.).

**In this repo**: [DIFFUSION_MODELS.md](./DIFFUSION_MODELS.md), [script 16](../concepts_code/16_score_matching_and_langevin.py)

---

## 8. GNN — Graph Neural Network

**Idea**: Each node updates its representation by aggregating information from its neighbours. Message passing on graph structure.

$$h_i^{(k+1)} = \sigma\left(W \cdot \text{mean}_{j \in \mathcal{N}(i)} h_j^{(k)}\right)$$

**Use for**: Molecules, social networks, knowledge graphs, recommendation systems.

---

## How they relate

```mermaid
flowchart TD
    MLP[MLP<br/>Tabular] --> CNN[CNN<br/>Images]
    MLP --> LSTM[LSTM<br/>Sequences]
    LSTM --> Transformer[Transformer<br/>Long sequences]
    MLP --> AE[Autoencoder<br/>Representation]
    AE --> VAE[VAE]
    MLP --> GAN[GAN<br/>Generation]
    GAN --> Diffusion[Diffusion<br/>Generation]
    MLP --> GNN[GNN<br/>Graphs]
```

---

## Quick decision guide

| Your data looks like… | Start with… |
|------------------------|---------------|
| Table of numbers | MLP |
| Images | CNN (or ViT) |
| Short sequences / time series | LSTM / GRU |
| Long text or code | Transformer |
| Need to compress or detect anomalies | Autoencoder |
| Need to generate images | Diffusion (or GAN) |
| Nodes and edges | GNN |

---

**Related**: [Roadmap](../ROADMAP.md) · [Cheat sheet](./DL_CONCEPTS_CHEATSHEET.md) · [Modern Vision](./MODERN_VISION.md) · [Diffusion Models](./DIFFUSION_MODELS.md)

Last updated: 2026-12-25
