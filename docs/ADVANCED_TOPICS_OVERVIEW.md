# Advanced Topics Overview: Distributed Training, Preference Optimization and Multimodal Models

<!-- nav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · [Large-scale training](./LARGE_SCALE_TRAINING.md) · [Modern vision](./MODERN_VISION.md)
<!-- /nav -->

Interview-grade notes on three areas that interviews increasingly touch but that the core phases only mention: **large-scale distributed training**, **RLHF and preference optimization**, and **multimodal models**. Each section gives the vocabulary, the key trade-offs and likely interview questions.

## Contents

- [1. Large-scale distributed training](#1-large-scale-distributed-training)
  - [1.1 Where training memory goes](#11-where-training-memory-goes)
  - [1.2 Data parallelism and DDP](#12-data-parallelism-and-ddp)
  - [1.3 ZeRO stages and FSDP](#13-zero-stages-and-fsdp)
  - [1.4 Tensor parallelism (Megatron-style)](#14-tensor-parallelism-megatron-style)
  - [1.5 Pipeline parallelism](#15-pipeline-parallelism)
  - [1.6 Activation checkpointing and FlashAttention](#16-activation-checkpointing-and-flashattention)
  - [1.7 Which parallelism when?](#17-which-parallelism-when)
  - [1.8 Interview questions: distributed training](#18-interview-questions-distributed-training)
- [2. RLHF and preference optimization](#2-rlhf-and-preference-optimization)
  - [2.1 The three-stage RLHF pipeline](#21-the-three-stage-rlhf-pipeline)
  - [2.2 Direct Preference Optimization (DPO)](#22-direct-preference-optimization-dpo)
  - [2.3 Comparing preference optimization methods](#23-comparing-preference-optimization-methods)
  - [2.4 Reward hacking, sycophancy and evaluation pitfalls](#24-reward-hacking-sycophancy-and-evaluation-pitfalls)
  - [2.5 Interview questions: preference optimization](#25-interview-questions-preference-optimization)
- [3. Multimodal models and vision-language models](#3-multimodal-models-and-vision-language-models)

---

## 1. Large-scale distributed training

[Large-scale training](./LARGE_SCALE_TRAINING.md) covers mixed precision, gradient accumulation, DDP and FSDP. This section goes deeper: where training memory goes, how each parallelism strategy shards it and communicates, and how to choose.

### 1.1 Where training memory goes

For mixed-precision training (FP16 or BF16 compute) with Adam or AdamW, the **model states** per parameter are:

| Component | Precision | Bytes per parameter |
|---|---|---|
| Weights used in forward/backward | FP16 / BF16 | 2 |
| Gradients | FP16 / BF16 | 2 |
| Master weights (optimizer copy) | FP32 | 4 |
| Adam first moment $m$ | FP32 | 4 |
| Adam second moment $v$ | FP32 | 4 |
| **Total model states** | | **16** |

So a model with $\Psi$ parameters needs about $16\Psi$ bytes for model states, **before activations**. Example only: a 7-billion-parameter model needs about $16 \times 7 \times 10^9 \approx 112$ GB for model states alone, which is why it does not fit on one 80 GB GPU without sharding. BF16 has the same size as FP16 but a wider exponent range, so it usually does not need loss scaling.

**Activations** are stored during the forward pass for the backward pass. Their memory grows with batch size × sequence length × hidden size × number of layers, and for attention also with sequence length squared unless FlashAttention is used (see [1.6](#16-activation-checkpointing-and-flashattention)).

### 1.2 Data parallelism and DDP

- Every GPU holds a full copy of the model and processes a different shard of the batch.
- After `backward()`, gradients are **all-reduced** (summed and shared) so every replica applies the same update.
- **Gradient bucketing:** DDP groups gradients into buckets (default about 25 MB) and starts all-reducing a bucket as soon as all its gradients are ready, overlapping communication with the rest of the backward pass.
- **Effective batch size** = per-GPU batch × number of GPUs × gradient-accumulation steps.
- **Learning-rate scaling:** a common starting point is the linear scaling rule (multiply the LR by the factor the batch grew by, with warmup). It is a heuristic; large batches often need tuning, and square-root scaling is sometimes used for adaptive optimizers.
- Limit: DDP only helps speed. It does not reduce per-GPU memory, because every GPU keeps all model states.

### 1.3 ZeRO stages and FSDP

ZeRO (Zero Redundancy Optimizer) removes the replication of model states across data-parallel GPUs. Let $N_d$ be the number of data-parallel GPUs and $\Psi$ the parameter count.

| Stage | Sharded | Model-state memory per GPU | Communication per step |
|---|---|---|---|
| DDP (baseline) | nothing | $16\Psi$ | all-reduce of gradients ($2\Psi$ elements' worth) |
| **ZeRO-1** | optimizer states (FP32 master weights, $m$, $v$: 12 bytes) | $4\Psi + 12\Psi / N_d$ | same volume as DDP: reduce-scatter + all-gather instead of one all-reduce |
| **ZeRO-2** | optimizer states + gradients | $2\Psi + 14\Psi / N_d$ | same volume as DDP |
| **ZeRO-3 / FSDP** | optimizer states + gradients + parameters | $16\Psi / N_d$ | about $1.5\times$ DDP: all-gather parameters in forward, all-gather again in backward, reduce-scatter gradients |

**Communication patterns**
- **All-reduce:** every GPU ends with the sum of everyone's data. Equivalent to a reduce-scatter followed by an all-gather.
- **Reduce-scatter:** sum across GPUs, but each GPU keeps only its own shard of the result.
- **All-gather:** every GPU collects all shards to rebuild the full tensor.

In ZeRO-3 / FSDP, parameters are gathered just before a layer is used and freed right after, so only a few layers' full parameters are in memory at once. The cost is more communication, which can be hidden by prefetching the next layer's parameters.

**Offloading:** ZeRO-Offload moves optimizer states and updates to CPU memory; ZeRO-Infinity extends this to NVMe. This trades speed for the ability to train larger models.

### 1.4 Tensor parallelism (Megatron-style)

Tensor parallelism splits **individual matrix multiplications** across GPUs.

- **Column-parallel linear layer:** split $Y = XA$ by columns of $A$, $A = [A_1, A_2]$. Each GPU computes $Y_i = XA_i$. A following element-wise activation can be applied locally. No communication is needed in the forward pass until the outputs must be combined.
- **Row-parallel linear layer:** split $A$ by rows and the input by columns, $X = [X_1, X_2]$. Each GPU computes $X_iA_i$, and an **all-reduce** sums the partial results.
- **MLP block:** column-parallel first layer (with GELU locally), then row-parallel second layer: **one all-reduce in the forward pass and one in the backward pass**.
- **Attention block:** split heads across GPUs (column-parallel Q, K, V projections), then a row-parallel output projection: again one all-reduce forward and one backward.
- These all-reduces happen **inside every layer**, so tensor parallelism needs very fast interconnects (NVLink within a node). It is usually kept within a node (for example up to 8 GPUs) and combined with pipeline or data parallelism across nodes.

### 1.5 Pipeline parallelism

Pipeline parallelism splits **layers into stages** on different GPUs. A batch is split into $m$ micro-batches that flow through the stages.

```mermaid
flowchart LR
    subgraph S1["Stage 1: layers 1-4"]
        A1["GPU 0"]
    end
    subgraph S2["Stage 2: layers 5-8"]
        A2["GPU 1"]
    end
    subgraph S3["Stage 3: layers 9-12"]
        A3["GPU 2"]
    end
    MB["Micro-batches"] --> A1
    A1 -- "activations" --> A2
    A2 -- "activations" --> A3
    A3 -- "loss" --> B3["Backward<br/>stage 3"]
    B3 -- "gradients" --> B2["Backward<br/>stage 2"]
    B2 -- "gradients" --> B1["Backward<br/>stage 1"]
```

- **GPipe schedule:** run all micro-batch forward passes, then all backward passes. Simple, but it must store activations for all $m$ micro-batches.
- **1F1B schedule (one forward, one backward):** after a warm-up, each stage alternates one forward and one backward micro-batch. The bubble is similar, but activations are stored for only about $p$ micro-batches instead of $m$, where $p$ is the number of stages.
- **Bubble fraction:** with $p$ stages and $m$ micro-batches, the idle fraction of the pipeline is approximately

$$
\text{bubble fraction} \approx \frac{p - 1}{m + p - 1}
$$

  Example only: $p = 4$ stages and $m = 4$ micro-batches gives $3/7 \approx 43\%$ idle; with $m = 32$ it drops to $3/35 \approx 9\%$. More micro-batches shrink the bubble, at the cost of more steps per batch.
- Communication between stages is point-to-point (activations forward, gradients backward), which is much smaller than tensor-parallel all-reduces, so pipeline parallelism works well across nodes.

### 1.6 Activation checkpointing and FlashAttention

| Technique | Saves | Costs |
|---|---|---|
| **Activation checkpointing** (gradient checkpointing) | Stores activations only at segment boundaries and recomputes the rest during backward. Checkpointing every layer cuts activation memory from $O(L)$ to about $O(\sqrt{L})$ for $L$ layers with evenly spaced checkpoints | About one extra forward pass, roughly 30% more compute (rule of thumb) |
| **FlashAttention** | Computes exact attention in tiles in on-chip SRAM and never writes the $n \times n$ attention matrix to GPU memory, so attention memory grows linearly with sequence length | Needs supported kernels; no change in results beyond numerics |

The two combine well: checkpointing reduces how many activations are stored, and FlashAttention reduces the size of the attention activations themselves.

### 1.7 Which parallelism when?

| Situation | Choice |
|---|---|
| Model fits on one GPU, want more speed | DDP, or ZeRO-1/2 to free memory for bigger batches |
| Model states do not fit on one GPU | ZeRO-3 / FSDP |
| Layers are very wide, fast NVLink available | Add tensor parallelism within the node |
| Model is very deep, or spans nodes with slower links | Add pipeline parallelism |
| Very long sequences | Sequence / context parallelism, FlashAttention |
| Still out of memory | Activation checkpointing, smaller micro-batches with gradient accumulation, CPU/NVMe offload |

**3D parallelism** combines data, tensor and pipeline parallelism for the largest models: tensor parallelism within a node, pipeline parallelism across nodes, data parallelism (often with ZeRO) across replicas.

```mermaid
flowchart TD
    Q1{"Model states fit<br/>on one GPU?"}
    Q1 -- yes --> DDP["DDP or ZeRO-1/2<br/>for speed"]
    Q1 -- no --> Z3["ZeRO-3 / FSDP"]
    Z3 --> Q2{"Still too big or<br/>layers too wide?"}
    Q2 -- "wide layers,<br/>fast NVLink" --> TP["Add tensor<br/>parallelism"]
    Q2 -- "deep model or<br/>many nodes" --> PP["Add pipeline<br/>parallelism"]
    Q2 -- no --> DONE["Train with FSDP"]
    TP --> CKPT["If memory is tight:<br/>checkpointing, accumulation"]
    PP --> CKPT
```

### 1.8 Interview questions: distributed training

<details>
<summary><b>How much memory does mixed-precision Adam training need per parameter?</b></summary>

About 16 bytes per parameter before activations: 2 for FP16/BF16 weights, 2 for FP16/BF16 gradients, 4 for FP32 master weights, and 4 + 4 for Adam's first and second moments. Activations add memory that grows with batch size, sequence length and depth.
</details>

<details>
<summary><b>What do ZeRO-1, ZeRO-2 and ZeRO-3 shard, and how does communication change?</b></summary>

ZeRO-1 shards optimizer states, ZeRO-2 adds gradients, and ZeRO-3 adds parameters. ZeRO-1 and ZeRO-2 communicate about as much as DDP, using reduce-scatter and all-gather instead of a single all-reduce. ZeRO-3 / FSDP all-gathers parameters in the forward and backward passes and reduce-scatters gradients, about 1.5× DDP's volume, in exchange for memory that shrinks with the number of GPUs.
</details>

<details>
<summary><b>Why is tensor parallelism usually kept inside one node?</b></summary>

Each Transformer block needs all-reduces inside the forward and backward passes, so communication is frequent and on the critical path. NVLink within a node is fast enough; slower cross-node links make tensor parallelism a bottleneck. Pipeline parallelism communicates less and is preferred across nodes.
</details>

<details>
<summary><b>What is the pipeline bubble, and how do you reduce it?</b></summary>

Stages sit idle while the pipeline fills and drains. With $p$ stages and $m$ micro-batches the idle fraction is about $(p-1)/(m+p-1)$, so more micro-batches reduce it. 1F1B scheduling keeps a similar bubble but stores fewer activations than GPipe.
</details>

<details>
<summary><b>How do activation checkpointing and FlashAttention reduce memory?</b></summary>

Checkpointing stores only some activations and recomputes the rest in the backward pass, trading about one extra forward pass for less memory. FlashAttention computes exact attention tile by tile in fast on-chip memory, so the $n \times n$ attention matrix is never stored in GPU memory.
</details>

---

## 2. RLHF and preference optimization

After pretraining and supervised fine-tuning (SFT), models are often **aligned** with human preferences: helpful, harmless, following instructions in the preferred style ([C4.29](./DL_INTERVIEW_QUESTIONS.md#c4-recent-topics)).

### 2.1 The three-stage RLHF pipeline

```mermaid
flowchart LR
    PRE["Pretrained<br/>base model"] --> SFT["Stage 1: SFT on<br/>instruction-response<br/>demonstrations"]
    SFT --> RM["Stage 2: reward model<br/>on preference pairs<br/>(Bradley-Terry loss)"]
    SFT --> REF["Frozen reference<br/>policy (SFT copy)"]
    RM --> PPO["Stage 3: PPO<br/>maximize reward,<br/>KL penalty to reference"]
    REF --> PPO
    PPO --> ALIGNED["Aligned<br/>model"]
    SFT --> DPO["Alternative: DPO<br/>directly on pairs"]
    DPO --> ALIGNED
```

**Preference data.** For a prompt $x$, annotators (or a model) compare two responses and mark the preferred one $y_w$ (winner) and the rejected one $y_l$ (loser).

**Stage 1: supervised fine-tuning.** Fine-tune the pretrained model on curated instruction–response demonstrations with the usual next-token cross-entropy loss. The SFT model is the starting policy and the frozen reference.

**Stage 2: reward model.** Start from the SFT model, replace the language-model head with a scalar head, and train on preference pairs with the **Bradley–Terry** pairwise loss:

$$
\mathcal L_{RM} = -\log \sigma\bigl(r_\phi(x, y_w) - r_\phi(x, y_l)\bigr)
$$

The reward is only defined up to a constant, so only differences between responses to the same prompt matter.

**Stage 3: reinforcement learning with PPO.** Sample prompts, generate responses with the current policy, score them with the reward model, and update the policy with PPO while penalizing drift from the frozen reference:

$$
\max_\pi \; \mathbb E_{x,\,y \sim \pi}\bigl[r_\phi(x, y)\bigr] - \beta\, \mathrm{KL}\bigl(\pi(\cdot \mid x) \Vert \pi_{\text{ref}}(\cdot \mid x)\bigr)
$$

In practice the KL term is often added to the per-token reward. PPO maximizes the **clipped surrogate objective**:

$$
\mathcal L^{\text{CLIP}}(\theta) = \mathbb E_t\Bigl[\min\bigl(\rho_t(\theta)\,\hat A_t,\; \mathrm{clip}(\rho_t(\theta), 1-\epsilon, 1+\epsilon)\,\hat A_t\bigr)\Bigr],
\qquad \rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}
$$

where $\hat A_t$ is the estimated advantage (often from GAE using the value model). Clipping stops a single update from moving the policy too far.

**Memory footprint.** Classic PPO-based RLHF keeps four models:

| Model | Role | Trained? |
|---|---|---|
| Policy (actor) | Generates responses and is updated | Yes |
| Value model (critic) | Estimates expected reward for advantage estimates | Yes |
| Reference policy | Frozen SFT model for the KL penalty | No |
| Reward model | Scores responses | No |

That is a lot of memory, which is one reason simpler preference methods became popular. The KL penalty limits **reward hacking**, where the policy exploits flaws in the reward model.

### 2.2 Direct Preference Optimization (DPO)

DPO skips the separate reward model and the RL loop. It optimizes the policy directly on preference pairs:

$$
\mathcal L_{DPO} = -\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)
$$

**Implicit reward intuition.** The RLHF objective with a KL constraint has a closed-form optimal policy, which can be rearranged to express the reward as $r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$. Substituting this into the Bradley–Terry loss gives the DPO loss: the policy itself acts as its own reward model. The partition term $Z(x)$ cancels because both responses share the prompt.

**Why it drops the reward model and value head:** no reward model is trained, and no sampling or advantage estimation is needed during training, so there is no critic. Only the policy and the frozen reference are needed (and the reference log-probabilities can be precomputed).

**Practical pitfalls**
- **Offline data / distribution drift:** DPO learns from a fixed dataset. As the policy moves away from the data-generating policy, the preference signal becomes less reliable. Iterative variants regenerate and relabel responses.
- **Likelihood of preferred responses can fall:** DPO optimizes the *relative* margin, and the absolute log-probability of chosen responses can decrease while the margin grows.
- **Length bias:** summed log-probabilities favour certain lengths; length-normalized variants (such as SimPO) address this.
- **Data quality:** noisy or inconsistent preference labels hurt DPO as much as they hurt a reward model.
- **Over-optimization:** training too long can degrade general capabilities, so watch held-out evaluations.

### 2.3 Comparing preference optimization methods

| Method | Reward model | Online sampling | Reference model | Key idea |
|---|---|---|---|---|
| **PPO (RLHF)** | Yes, separate | Yes | Yes (KL penalty) | RL on reward-model scores with clipped updates and a critic |
| **DPO** | Implicit in the policy | No | Yes | Classification-style loss on preference pairs |
| **GRPO** | Yes (or verifiable rewards) | Yes | Optional KL term | Replaces the critic with the average reward of a group of sampled responses to the same prompt; used for reasoning models |
| **ORPO** | No | No | No | Adds an odds-ratio preference penalty to the SFT loss, combining SFT and preference tuning in one stage |
| **SimPO** | No | No | No | Length-normalized average log-probability as the implicit reward, with a target margin |
| **RLAIF** | Yes, trained on AI-generated preferences | Yes | Yes | Same as RLHF, but preferences come from an AI model instead of humans; Constitutional AI is a well-known example |

### 2.4 Reward hacking, sycophancy and evaluation pitfalls

- **Reward hacking:** the policy finds responses that score high on the reward model but are not actually better, for example overly long, heavily formatted or flattering answers. Mitigations: KL penalty, better reward data, reward-model ensembles, early stopping.
- **Sycophancy:** the model agrees with the user's stated views instead of being truthful, because annotators or reward models sometimes prefer agreeable answers.
- **Length bias:** longer answers are often rated higher, so models learn to be verbose.
- **Evaluation pitfalls:** win rates judged by another LLM can inherit that judge's biases (position, length, style); reward-model scores can rise while human quality falls; small evaluation sets are noisy. Use held-out human evaluation, multiple judges, length-controlled comparisons, and capability benchmarks to catch regressions.

### 2.5 Interview questions: preference optimization

<details>
<summary><b>What are the three stages of RLHF?</b></summary>

(1) Supervised fine-tuning on demonstrations. (2) Train a reward model on preference pairs with the Bradley–Terry loss. (3) Optimize the policy with PPO to maximize reward while a KL penalty keeps it close to the frozen SFT reference.
</details>

<details>
<summary><b>Why does PPO in RLHF need four models, and what does DPO remove?</b></summary>

PPO uses the policy (actor), a value model (critic) for advantages, the frozen reference for the KL penalty, and the reward model for scores. DPO removes the reward model and the critic because the policy's log-probability ratio to the reference acts as an implicit reward, and training uses offline preference pairs.
</details>

<details>
<summary><b>What is the intuition behind DPO's implicit reward?</b></summary>

For the KL-constrained reward objective, the optimal policy satisfies $r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$. Plugging this into the Bradley–Terry preference loss gives a loss written only in terms of policy and reference probabilities.
</details>

<details>
<summary><b>How does GRPO differ from PPO?</b></summary>

GRPO drops the value model. For each prompt it samples a group of responses, scores them, and uses the group's mean and standard deviation to compute advantages, which saves the memory of a critic.
</details>

<details>
<summary><b>What is reward hacking, and how is it limited?</b></summary>

The policy exploits weaknesses of the reward model to get high scores without genuinely better answers, for example by being verbose or sycophantic. A KL penalty to the reference, better preference data, and careful held-out evaluation help limit it.
</details>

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
