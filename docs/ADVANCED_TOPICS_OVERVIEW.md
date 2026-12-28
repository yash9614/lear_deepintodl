# Advanced Topics Overview: Distributed Training, Preference Optimization and Multimodal Models

<!-- nav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · [Large-scale training](./LARGE_SCALE_TRAINING.md) · [Modern vision](./MODERN_VISION.md)
<!-- /nav -->

Short, high-signal overviews of three areas that interviews increasingly touch but that the core phases only mention: **large-scale distributed training**, **RLHF and preference optimization**, and **multimodal models**. Each section gives the vocabulary, the key trade-offs and likely interview questions.

## Contents

- [1. Large-scale distributed training](#1-large-scale-distributed-training)
- [2. RLHF and preference optimization (DPO)](#2-rlhf-and-preference-optimization-dpo)
- [3. Multimodal models and vision-language models](#3-multimodal-models-and-vision-language-models)

---

## 1. Large-scale distributed training

[Large-scale training](./LARGE_SCALE_TRAINING.md) covers mixed precision, gradient accumulation, DDP and FSDP. This section adds how the parallelism strategies compare.

| Strategy | What is split across devices | Communication | Use when |
|---|---|---|---|
| **Data parallel (DDP)** | Nothing: every GPU holds a full model copy and processes different data | All-reduce of gradients each step | The model fits on one GPU and you want speed |
| **ZeRO stage 1** | Optimizer states | Similar to DDP | Optimizer memory dominates (Adam keeps two extra copies) |
| **ZeRO stage 2** | Optimizer states + gradients | Similar to DDP | More memory needed |
| **ZeRO stage 3 / FSDP** | Optimizer states + gradients + parameters | All-gather parameters before use, reduce-scatter gradients | The model itself does not fit on one GPU |
| **Tensor parallelism (TP)** | Individual matrix multiplications within a layer | Frequent, inside each layer; needs fast interconnects | Very wide layers; usually within one node |
| **Pipeline parallelism (PP)** | Layers (stages) | Activations passed between stages; pipeline bubbles | Very deep models across nodes |
| **Sequence / context parallelism** | Sequence dimension | Attention communication across devices | Very long contexts |

**Memory picture for mixed-precision Adam training** (per parameter, approximate): FP16/BF16 weights (2 bytes) + FP16/BF16 gradients (2 bytes) + FP32 master weights (4 bytes) + Adam first and second moments (4 + 4 bytes) ≈ 16 bytes, before activations. ZeRO/FSDP divides the model-state part by the number of data-parallel devices.

**3D parallelism** combines data, tensor and pipeline parallelism for the largest models.

**Other memory levers:** activation (gradient) checkpointing, CPU offloading of optimizer states, and mixed precision.

**Interview prompts**
- What is the difference between DDP and FSDP in memory and communication?
- What do ZeRO stages 1, 2 and 3 shard?
- When would you add tensor or pipeline parallelism instead of FSDP?
- Why does pipeline parallelism have bubbles, and how do micro-batches reduce them?

---

## 2. RLHF and preference optimization (DPO)

After pretraining and supervised fine-tuning (SFT), models are often **aligned** with human preferences: helpful, harmless, following instructions in the preferred style ([C4.29](./DL_INTERVIEW_QUESTIONS.md#c4-recent-topics)).

**Typical pipeline**

```mermaid
flowchart LR
    PRE["Pretrained<br/>base model"] --> SFT["Supervised<br/>fine-tuning"]
    SFT --> PREF["Collect preference<br/>pairs"]
    PREF --> RM["Train reward<br/>model"]
    RM --> PPO["RLHF with PPO<br/>+ KL penalty"]
    PREF --> DPO["DPO:<br/>direct preference<br/>objective"]
    PPO --> ALIGNED["Aligned<br/>model"]
    DPO --> ALIGNED
```

**Preference data.** For a prompt $x$, annotators (or a model) compare two responses and mark the preferred one $y_w$ (winner) and the rejected one $y_l$ (loser).

**Reward model.** Trained on pairs with a Bradley–Terry style loss:

$$
\mathcal L_{RM} = -\log \sigma\bigl(r_\phi(x, y_w) - r_\phi(x, y_l)\bigr)
$$

**RLHF with PPO.** Optimize the policy to maximize reward while staying close to the SFT model:

$$
\max_\pi \; \mathbb E\bigl[r_\phi(x, y)\bigr] - \beta\, \mathrm{KL}\bigl(\pi(\cdot \mid x) \Vert \pi_{\text{ref}}(\cdot \mid x)\bigr)
$$

The KL penalty limits **reward hacking**, where the policy exploits flaws in the reward model. PPO needs the policy, reference model, reward model and a value model in memory, and is sensitive to tuning.

**Direct Preference Optimization (DPO).** Skips the separate reward model and RL loop. It optimizes the policy directly on preference pairs:

$$
\mathcal L_{DPO} = -\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)
$$

It raises the relative likelihood of preferred responses and lowers that of rejected ones, measured against the reference model. It is simpler and more stable than PPO, but depends on the quality and coverage of the preference data.

| | RLHF (PPO) | DPO |
|---|---|---|
| Reward model | Trained separately | Implicit |
| Sampling during training | Yes, from the current policy | No, offline pairs |
| Models in memory | Policy, reference, reward, value | Policy, reference |
| Tuning | More sensitive | Simpler |

Related variants you may hear: RLAIF (AI feedback instead of human labels), rejection-sampling fine-tuning, and odds-ratio or reference-free preference losses.

**Interview prompts**
- What are the stages of training an instruction-following LLM?
- Why add a KL penalty in RLHF?
- How does DPO differ from RLHF with PPO?
- What is reward hacking?

---

## 3. Multimodal models and vision-language models

**Multimodal models** take or produce more than one modality, such as text + image, text + audio, or text + video.

**CLIP (contrastive image-text pretraining).** An image encoder and a text encoder map paired images and captions into a shared embedding space. With a batch of $N$ pairs, the loss pulls the $N$ matching pairs together and pushes the $N^2 - N$ mismatched pairs apart (symmetric cross-entropy over cosine similarities). Uses: zero-shot classification (compare an image embedding with text prompts such as "a photo of a dog"), retrieval, and as the vision encoder in generative models.

**Vision-language models (VLMs).** A vision encoder produces image features; a connector (linear projection, MLP, or a resampler such as Q-Former) maps them into the LLM's token embedding space; the LLM generates text conditioned on those visual tokens. Training usually has stages: align the connector, then instruction-tune on image-question-answer data, often with LoRA.

**Other patterns**
- **Cross-attention fusion:** text tokens attend to image features inside the language model.
- **Early fusion / single Transformer:** image patches and text tokens are concatenated and processed together.
- **Any-to-any models:** shared token spaces for several modalities, including generation of images or audio.

**Evaluation:** VQA accuracy, captioning metrics, hallucination checks (mentioning objects not in the image), OCR and document understanding, and robustness to image resolution changes.

**Interview prompts**
- How does CLIP learn a joint image-text space, and how is it used for zero-shot classification?
- How does a vision-language model feed image information into an LLM?
- What is multimodal hallucination and how would you evaluate it?

See also [Modern vision](./MODERN_VISION.md) (Vision Transformers) and [Diffusion models](./DIFFUSION_MODELS.md) (text-conditioned generation).

---

## Related material

- [Large-scale training](./LARGE_SCALE_TRAINING.md) · [Modern vision](./MODERN_VISION.md) · [Diffusion models](./DIFFUSION_MODELS.md)
- [Generative AI learning path](https://github.com/yash9614/generative-ai-learning-path) for RAG and LLM application patterns
- [Recommended learning tracks](../ROADMAP.md#recommended-learning-tracks)

---

<!-- footnav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · [Large-scale training](./LARGE_SCALE_TRAINING.md) →
<!-- /footnav -->
