# Deep Learning Diagrams

<!-- nav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · ← Prev: [Math for DL](./DL_MATH.md) · Next: [Interview Q&A](./DL_INTERVIEW_QUESTIONS.md) →
<!-- /nav -->

All diagrams are [Mermaid](https://mermaid.js.org/), which GitHub renders natively. Shapes and sizes are taken from the notebooks in this repository where noted.

**Reading the diagrams:** yellow diamonds are decisions (follow the yes/no edge); dotted arrows point to where to practise or to a side detail; `<br/>` just wraps long labels. Diagram numbers are stable and used as references elsewhere (for example "diagram 25").

> **Where this fits:** the pictures for the ideas in the [Cheat sheet](./DL_CONCEPTS_CHEATSHEET.md); the formulas behind them are in [DL_MATH](./DL_MATH.md), and the checklist is [Must-know concepts](./MUST_KNOW_CONCEPTS.md).

## Contents

1. [Learning roadmap](#1-learning-roadmap)
2. [The training loop](#2-the-training-loop)
3. [Forward and backward flow](#3-forward-and-backward-flow)
4. [Choosing activation and loss](#4-choosing-activation-and-loss)
5. [Diagnosing training curves](#5-diagnosing-training-curves)
6. [Regularization toolbox](#6-regularization-toolbox)
7. [CNN pipeline (this repo's FashionMNIST model)](#7-cnn-pipeline-this-repos-fashionmnist-model)
8. [Transfer learning with ResNet18](#8-transfer-learning-with-resnet18)
9. [Text pipeline for RNN/LSTM models](#9-text-pipeline-for-rnnlstm-models)
10. [RNN to LSTM to Transformer](#10-rnn-to-lstm-to-transformer)
11. [LSTM cell](#11-lstm-cell)
12. [Encoder-decoder with attention](#12-encoder-decoder-with-attention)
13. [Transformer encoder block](#13-transformer-encoder-block)
14. [BERT fine-tuning pipeline](#14-bert-fine-tuning-pipeline)
15. [Tabular ANN deployment flow](#15-tabular-ann-deployment-flow)
16. [Repository map](#16-repository-map)
17. [Residual block (ResNet BasicBlock)](#17-residual-block-resnet-basicblock)
18. [Variational Autoencoder](#18-variational-autoencoder)
19. [GAN training step](#19-gan-training-step)
20. [Causal (decoder) self-attention mask](#20-causal-decoder-self-attention-mask)
21. [Early stopping and checkpointing](#21-early-stopping-and-checkpointing)
22. [Choosing a normalization layer](#22-choosing-a-normalization-layer)
23. [Computational graph and backprop for a 2-layer net](#23-computational-graph-and-backprop-for-a-2-layer-net)
24. [Optimizer family tree](#24-optimizer-family-tree)
25. [Bias-variance decision flow](#25-bias-variance-decision-flow)
26. [BatchNorm vs LayerNorm axes](#26-batchnorm-vs-layernorm-axes)
27. [Attention QKV flow](#27-attention-qkv-flow)
28. [Multi-head attention](#28-multi-head-attention)
29. [Encoder-only vs decoder-only vs encoder-decoder](#29-encoder-only-vs-decoder-only-vs-encoder-decoder)
30. [LoRA adapter](#30-lora-adapter)
31. [RAG pipeline](#31-rag-pipeline)
32. [Deployment and MLOps pipeline](#32-deployment-and-mlops-pipeline)
33. [Debugging a model that is not learning](#33-debugging-a-model-that-is-not-learning)
34. [KV cache in autoregressive decoding](#34-kv-cache-in-autoregressive-decoding)
35. [Why training is hard and what fixes it](#35-why-training-is-hard-and-what-fixes-it)
36. [Neural style transfer: Gram-matrix losses](#36-neural-style-transfer-gram-matrix-losses)
37. [PCA vs autoencoder vs denoising and sparse autoencoders](#37-pca-vs-autoencoder-vs-denoising-and-sparse-autoencoders)
38. [Word2Vec: skip-gram with noise-contrastive training](#38-word2vec-skip-gram-with-noise-contrastive-training)
39. [Beam search: expand and prune](#39-beam-search-expand-and-prune)
40. [Three families of generative models](#40-three-families-of-generative-models)
41. [Choosing an interpretability method](#41-choosing-an-interpretability-method)
42. [Reference-notebook artifact and leakage checklist](#42-reference-notebook-artifact-and-leakage-checklist)
43. [Normalization axes: BatchNorm vs LayerNorm vs GroupNorm](#43-normalization-axes-batchnorm-vs-layernorm-vs-groupnorm)
44. [Valid vs same padding, and a filter larger than the input](#44-valid-vs-same-padding-and-a-filter-larger-than-the-input)
45. [LSTM cell state vs hidden state](#45-lstm-cell-state-vs-hidden-state)
46. [Hard vs soft parameter sharing](#46-hard-vs-soft-parameter-sharing)
47. [Static vs contextual word embeddings](#47-static-vs-contextual-word-embeddings)
48. [GAN variants by what conditions the generator](#48-gan-variants-by-what-conditions-the-generator)
49. [DDPM: forward noising, training and ancestral sampling](#49-ddpm-forward-noising-training-and-ancestral-sampling)
50. [LoRA: frozen weights plus a low-rank update](#50-lora-frozen-weights-plus-a-low-rank-update)
51. [Experiment tracking loop](#51-experiment-tracking-loop)
52. [Capstone: SMS spam classifier pipeline](#52-capstone-sms-spam-classifier-pipeline)

---

# Part 1: Core diagrams (1–16)

## 1. Learning roadmap

The 11 phases of [ROADMAP.md](../ROADMAP.md) (dotted boxes: where to practice in this repo). Vision (4-5) and sequence (6-7) branches can be done in either order.

```mermaid
flowchart TD
    P0["0 Prerequisites"] --> P1["1 Neural networks"] --> P2["2 Optimization"] --> P3["3 Regularization and tuning"]
    P3 --> P4["4 CNNs"] --> P5["5 Transfer learning"]
    P3 --> P6["6 RNN, LSTM, GRU"] --> P7["7 Transformers"]
    P5 --> P8["8 Generative models"]
    P7 --> P8
    P8 --> P9["9 Deployment and MLOps"] --> P10["10 Capstone"]

    P1 -.-> N1["NeuralNetworks_PyTorch_Exercise"]
    P2 -.-> N2["Model_Optimization_* exercises"]
    P4 -.-> N4["CNN_Exercise"]
    P7 -.-> N7["Transformers_Exercise"]
    P8 -.-> N8["concepts_code 09, 10"]
    P10 -.-> N10["MUST_DO_PROJECTS.md"]
```

The shorter, course-only 7-phase path is [Krish_Naik_Bootcamp_DL/DL_LEARNING_ROADMAP.md](../Krish_Naik_Bootcamp_DL/DL_LEARNING_ROADMAP.md).

## 2. The training loop

```mermaid
flowchart LR
    A["Batch X, y from DataLoader"] --> B["optimizer.zero_grad()"]
    B --> C["Forward: y_hat = model(X)"]
    C --> D["Loss: loss_fn(y_hat, y)"]
    D --> E["loss.backward()"]
    E --> F["optimizer.step()"]
    F --> G{"More batches?"}
    G -- yes --> A
    G -- no --> H["Validate with model.eval() and no_grad"]
    H --> I{"Val loss improved?"}
    I -- yes --> J["Save checkpoint"]
    I -- no --> K["Early stopping counter +1"]
    J --> L{"More epochs?"}
    K --> L
    L -- yes --> A
    L -- no --> M["Done"]
    classDef decision fill:#fff4d6,stroke:#c99a00,color:#222
    class G,I,L decision
```

## 3. Forward and backward flow

```mermaid
flowchart LR
    X["Input x"] -->|"W1, b1"| Z1["z1"]
    Z1 -->|"activation"| A1["a1"]
    A1 -->|"W2, b2"| Z2["z2"]
    Z2 -->|"activation"| A2["y_hat"]
    A2 --> L["Loss L(y_hat, y)"]

    L -. "dL/dy_hat" .-> A2
    A2 -. "delta2" .-> Z2
    Z2 -. "dL/dW2 = delta2 * a1" .-> A1
    A1 -. "delta1" .-> Z1
    Z1 -. "dL/dW1 = delta1 * x" .-> X
```

Solid arrows are the forward pass. Dotted arrows are the backward pass: each layer receives the gradient from the layer above, multiplies by its local derivative (the chain rule), and emits gradients for its own weights.

## 4. Choosing activation and loss

```mermaid
flowchart TD
    S["What is the task?"] --> R["Regression"]
    S --> B["Binary classification"]
    S --> M["Multi-class, one label"]
    S --> ML["Multi-label"]

    R --> R1["Output: 1 unit, no activation"]
    R1 --> R2["Loss: MSE or MAE"]

    B --> B1["Output: 1 logit"]
    B1 --> B2["Loss: BCEWithLogitsLoss"]
    B --> B3["Or Sigmoid + BCELoss"]

    M --> M1["Output: K logits"]
    M1 --> M2["Loss: CrossEntropyLoss"]
    M --> M3["Or LogSoftmax + NLLLoss"]

    ML --> ML1["Output: K logits"]
    ML1 --> ML2["Loss: BCEWithLogitsLoss per label"]
```

## 5. Diagnosing training curves

```mermaid
flowchart TD
    Q["Plot train and validation loss"] --> A{"Both high and flat?"}
    A -- yes --> U["Underfitting: bigger model, higher<br/>LR, train longer"]
    A -- no --> B{"Train falls, val rises?"}
    B -- yes --> O["Overfitting: dropout, weight<br/>decay, augmentation, early<br/>stopping"]
    B -- no --> C{"Loss spikes or NaN?"}
    C -- yes --> D["Lower LR, clip gradients, check<br/>input scaling"]
    C -- no --> E["Healthy: both decrease and track<br/>each other"]
    classDef decision fill:#fff4d6,stroke:#c99a00,color:#222
    class A,B,C decision
```

## 6. Regularization toolbox

```mermaid
mindmap
  root((Reduce overfitting))
    Data
      More data
      Augmentation
    Training
      Early stopping
      Smaller learning rate
      Smaller batch noise
    Model
      Smaller network
      Dropout
      BatchNorm
    Penalties
      L2 weight decay
      L1 sparsity
```

## 7. CNN pipeline (this repo's FashionMNIST model)

Shapes come from [CNNs_Solutions_Clean.ipynb](../CNN_Exercise/CNNs_Solutions_Clean.ipynb) (kernel 3, padding 1, max-pool 2).

```mermaid
flowchart LR
    I["Input 1x28x28"] --> C1["Conv2d 1 to 32, 3x3"]
    C1 --> R1["ReLU"]
    R1 --> P1["MaxPool 2x2 gives 32x14x14"]
    P1 --> C2["Conv2d 32 to 64, 3x3"]
    C2 --> R2["ReLU"]
    R2 --> P2["MaxPool 2x2 gives 64x7x7"]
    P2 --> F["Flatten to 3136"]
    F --> D1["Linear 3136 to 128 + ReLU"]
    D1 --> DR["Dropout 0.5"]
    DR --> D2["Linear 128 to 10"]
    D2 --> LS["LogSoftmax"]
    LS --> O["NLLLoss"]
```

## 8. Transfer learning with ResNet18

Following [Transfer_Learning_Solutions_Clean.ipynb](../CNN_Exercise/Transfer_Learning_Solutions_Clean.ipynb) (Oxford Flowers102, 102 classes).

```mermaid
flowchart LR
    IMG["Image, resized and ImageNet-normalized"] --> BB["ResNet18 backbone, ImageNet<br/>weights, FROZEN"]
    BB --> FEAT["512-d feature vector"]
    FEAT --> HEAD["New fc layer: Linear 512 to 102, TRAINED"]
    HEAD --> CE["CrossEntropyLoss"]
    CE -. "gradients update head only" .-> HEAD
```

## 9. Text pipeline for RNN/LSTM models

This is the pattern used by the IMDB sentiment and next-word apps (Keras versions live in the [reference repo](./REFERENCE_REPO_MAP.md)).

```mermaid
flowchart LR
    T["Raw text"] --> TK["Tokenize and map to integer ids"]
    TK --> PD["Pad or truncate to fixed length"]
    PD --> EM["Embedding layer: ids to dense vectors"]
    EM --> RN["SimpleRNN, LSTM or GRU"]
    RN --> HD["Dense head"]
    HD --> OUT1["Sigmoid: sentiment probability"]
    HD --> OUT2["Softmax over vocabulary: next word"]
```

## 10. RNN to LSTM to Transformer

```mermaid
flowchart LR
    A["Simple RNN: one hidden state,<br/>vanishing gradients"] --> B["LSTM / GRU: gates protect<br/>long-term memory"]
    B --> C["Seq2Seq: encoder-decoder with<br/>context vector"]
    C --> D["Attention: decoder looks at all<br/>encoder states"]
    D --> E["Transformer: attention only,<br/>parallel over tokens"]
    E --> F["BERT, GPT: pretrain, then fine-tune"]
```

## 11. LSTM cell

```mermaid
flowchart LR
    HP["h(t-1)"] --> G["Concatenate with x(t)"]
    XT["x(t)"] --> G
    G --> FG["Forget gate f"]
    G --> IG["Input gate i"]
    G --> CG["Candidate c~ (tanh)"]
    G --> OG["Output gate o"]
    CP["c(t-1)"] --> MUL1["f * c(t-1)"]
    FG --> MUL1
    IG --> MUL2["i * c~"]
    CG --> MUL2
    MUL1 --> ADD["c(t) = sum"]
    MUL2 --> ADD
    ADD --> TH["tanh"]
    TH --> MUL3["o * tanh(c(t))"]
    OG --> MUL3
    MUL3 --> HT["h(t)"]
```

## 12. Encoder-decoder with attention

```mermaid
flowchart LR
    subgraph Encoder
        E1["h1"] --> E2["h2"] --> E3["h3"]
    end
    subgraph Decoder
        S1["s1"] --> S2["s2"]
    end
    E1 --> AT["Attention weights alpha"]
    E2 --> AT
    E3 --> AT
    S1 --> AT
    AT --> CT["Context vector c = sum(alpha * h)"]
    CT --> S2
    S2 --> OUT["Next output token"]
```

## 13. Transformer encoder block

```mermaid
flowchart TD
    IN["Token embeddings + positional encoding"] --> MHA["Multi-head self-attention:<br/>softmax(QK^T / sqrt(dk)) V"]
    IN --> ADD1["Add (residual)"]
    MHA --> ADD1
    ADD1 --> LN1["LayerNorm"]
    LN1 --> FFN["Feed-forward network"]
    LN1 --> ADD2["Add (residual)"]
    FFN --> ADD2
    ADD2 --> LN2["LayerNorm"]
    LN2 --> OUT["Contextual representations,<br/>repeated N times"]
```

## 14. BERT fine-tuning pipeline

Matches [Transformers_Solutions_Clean.ipynb](../Transformers_Exercise/Transformers_Solutions_Clean.ipynb).

```mermaid
flowchart LR
    TXT["Tweets"] --> TOK["AutoTokenizer: bert-base-cased,<br/>max_length 128, truncation,<br/>padding"]
    TOK --> DS["Custom Dataset and DataLoader"]
    DS --> BERT["BertForSequenceClassification,<br/>num_labels = 2"]
    BERT --> LOG["Logits"]
    LOG --> LOSS["CrossEntropyLoss"]
    LOSS --> OPT["AdamW, lr 1e-5, 3 epochs"]
    OPT -. "update" .-> BERT
```

## 15. Tabular ANN deployment flow

This is the flow behind the churn Streamlit app in [ann_churn/](../Krish_Naik_Bootcamp_DL/ann_churn). The training notebooks are in the [reference repo](./REFERENCE_REPO_MAP.md).

```mermaid
flowchart LR
    subgraph Training
        CSV["Churn_Modelling.csv"] --> PRE["Drop id columns, encode Gender and<br/>Geography"]
        PRE --> SPLIT["Train/test split"]
        SPLIT --> SC["StandardScaler fit on train"]
        SC --> NET["Dense 64 relu, Dense 32 relu,<br/>Dense 1 sigmoid"]
        NET --> SAVE["Save model.h5 and scaler/encoder pickles"]
    end
    subgraph Serving
        UI["Streamlit form"] --> ENC["Load saved encoders and scaler"]
        ENC --> PRED["Load model and predict probability"]
        PRED --> THR{"p > 0.5?"}
        THR -- yes --> Y["Likely to churn"]
        THR -- no --> N["Not likely to churn"]
    end
    SAVE --> ENC
    classDef decision fill:#fff4d6,stroke:#c99a00,color:#222
    class THR decision
```

## 16. Repository map

```mermaid
flowchart TD
    ROOT["lear_deepintodl"] --> START["README.md and ROADMAP.md"]
    ROOT --> DOCS["docs/: cheat sheet, math,<br/>diagrams, interview Q&A, book<br/>notes"]
    ROOT --> CC["concepts_code/: 20 runnable demos"]
    ROOT --> EX["Exercise folders: PyTorch,<br/>NeuralNetworks,<br/>Model_Optimization_*, CNN,<br/>Transformers"]
    ROOT --> CS["colab_solutions/: 10 Colab-ready<br/>notebooks"]
    ROOT --> KN["Krish_Naik_Bootcamp_DL/: original<br/>notes, quizzes, Streamlit apps"]
    ROOT --> SS["SelfStudy_IndustryCV_VisualSort/:<br/>transfer-learning study"]
    ROOT --> MISC["gpt2 notebook, extras<br/>takeaways CH7-13 in release"]
```


---

# Part 2: Diagrams for the concepts_code demos (17–22)

## 17. Residual block (ResNet BasicBlock)

From [05_cnn_shapes_and_resnet_block.py](../concepts_code/05_cnn_shapes_and_resnet_block.py).

```mermaid
flowchart TD
    X["Input x"] --> C1["Conv 3x3, stride s"]
    C1 --> B1["BatchNorm"] --> R1["ReLU"]
    R1 --> C2["Conv 3x3"] --> B2["BatchNorm"]
    X --> SC{"Shape changes?"}
    SC -- no --> ID["Identity"]
    SC -- yes --> PR["1x1 conv + BatchNorm projection"]
    B2 --> ADD["Add: F(x) + shortcut(x)"]
    ID --> ADD
    PR --> ADD
    ADD --> R2["ReLU"] --> Y["Output"]
    classDef decision fill:#fff4d6,stroke:#c99a00,color:#222
    class SC decision
```

## 18. Variational Autoencoder

From [09_autoencoder_and_vae.py](../concepts_code/09_autoencoder_and_vae.py).

```mermaid
flowchart LR
    X["Input x"] --> ENC["Encoder"]
    ENC --> MU["mu"]
    ENC --> LV["log sigma^2"]
    EPS["eps ~ N(0, I)"] --> Z["z = mu + sigma * eps<br/>(reparameterization)"]
    MU --> Z
    LV --> Z
    Z --> DEC["Decoder"] --> XH["Reconstruction x_hat"]
    XH --> RL["Reconstruction loss"]
    MU --> KL["KL to N(0, I)"]
    LV --> KL
    RL --> L["Loss = recon + KL (negative ELBO)"]
    KL --> L
```

## 19. GAN training step

From [10_gan_1d.py](../concepts_code/10_gan_1d.py).

```mermaid
sequenceDiagram
    participant Z as Noise z
    participant G as Generator
    participant D as Discriminator
    participant R as Real data
    Note over G,D: Step 1: update D, with G frozen via detach()
    Z->>G: sample z
    G->>D: fake = G(z).detach(), label 0
    R->>D: real x, label 1
    D->>D: BCE loss, backward, opt_D.step()
    Note over G,D: Step 2: update G
    Z->>G: new z
    G->>D: G(z), labelled 1 (non-saturating loss)
    D->>G: gradients flow back through D into G
    G->>G: opt_G.step()
```

## 20. Causal (decoder) self-attention mask

From [08_transformer_from_scratch.py](../concepts_code/08_transformer_from_scratch.py). Each token may attend only to itself and earlier tokens, so a decoder cannot peek at the answer during training.

```mermaid
flowchart LR
    T1["token 1"] --> A1["attends to: 1"]
    T2["token 2"] --> A2["attends to: 1, 2"]
    T3["token 3"] --> A3["attends to: 1, 2, 3"]
    T4["token 4"] --> A4["attends to: 1, 2, 3, 4"]
    A4 --> P["predict token 5"]
```

## 21. Early stopping and checkpointing

From [11_metrics_and_overfitting.py](../concepts_code/11_metrics_and_overfitting.py) and [13_save_load_and_deploy_basics.py](../concepts_code/13_save_load_and_deploy_basics.py).

```mermaid
flowchart TD
    E["End of epoch"] --> V["Compute validation loss"]
    V --> Q{"Better than best by min_delta?"}
    Q -- yes --> S["best = val loss; save state_dict;<br/>bad_epochs = 0"]
    Q -- no --> C["bad_epochs + 1"]
    C --> P{"bad_epochs >= patience?"}
    P -- no --> N["Next epoch"]
    S --> N
    P -- yes --> RB["Stop and restore best weights"]
    RB --> EX["Export: state_dict + preprocessing<br/>+ threshold"]
    classDef decision fill:#fff4d6,stroke:#c99a00,color:#222
    class Q,P decision
```

## 22. Choosing a normalization layer

From [04_batchnorm_layernorm_dropout.py](../concepts_code/04_batchnorm_layernorm_dropout.py).

```mermaid
flowchart TD
    Q["Which normalization?"] --> M{"Model type"}
    M -- "CNN, batch size 16+" --> BN["BatchNorm2d"]
    M -- "CNN, tiny batches" --> GN["GroupNorm"]
    M -- "Transformer or RNN" --> LN["LayerNorm (pre-norm)"]
    BN --> R["Remember model.eval() at inference"]
    classDef decision fill:#fff4d6,stroke:#c99a00,color:#222
    class M decision
```


---

# Part 3: Math, modern architectures and practice (23–34)

The formulas behind these are in [DL_MATH.md](./DL_MATH.md); the concept checklist is [MUST_KNOW_CONCEPTS.md](./MUST_KNOW_CONCEPTS.md).

## 23. Computational graph and backprop for a 2-layer net

Forward pass left to right (solid), gradients right to left (dotted). Derivation in [DL_MATH §6](./DL_MATH.md#6-backpropagation-for-a-2-layer-network).

```mermaid
flowchart LR
    X["x (n)"] --> Z1["z1 = W1 x + b1 (h)"]
    W1["W1, b1"] --> Z1
    Z1 --> A1["a1 = ReLU(z1)"]
    A1 --> Z2["z2 = W2 a1 + b2 (K)"]
    W2["W2, b2"] --> Z2
    Z2 --> P["p = softmax(z2)"]
    P --> L["L = -log p_c"]
    L -. "dL/dz2 = p - y" .-> Z2
    Z2 -. "dL/dW2 = d2 a1ᵀ" .-> W2
    Z2 -. "dL/da1 = W2ᵀ d2" .-> A1
    A1 -. "d1 = (W2ᵀ d2) ⊙ 1[z1 > 0]" .-> Z1
    Z1 -. "dL/dW1 = d1 xᵀ" .-> W1
```

## 24. Optimizer family tree

How the common optimizers build on each other. Update rules in [DL_MATH §7](./DL_MATH.md#7-gradient-descent-momentum-and-adam).

```mermaid
flowchart TD
    GD["Gradient descent: θ -= η g"] --> SGD["Minibatch SGD"]
    SGD --> MOM["Momentum: velocity term"]
    MOM --> NAG["Nesterov: look-ahead gradient"]
    SGD --> ADAG["AdaGrad: per-parameter LR from sum of g²"]
    ADAG --> RMS["RMSProp: moving average of g²"]
    MOM --> ADAM["Adam: momentum + RMSProp + bias<br/>correction"]
    RMS --> ADAM
    ADAM --> ADAMW["AdamW: decoupled weight decay"]
    ADAM --> NADAM["NAdam: Adam + Nesterov"]
    ADAMW --> TIP["Default for Transformers;<br/>SGD+momentum still strong for CNNs"]
```

## 25. Bias-variance decision flow

What to change after reading the train and validation curves.

```mermaid
flowchart TD
    S["Train and evaluate"] --> T{"Training error high?"}
    T -- yes --> HB["High bias / underfitting"]
    HB --> B1["Bigger model, train longer, raise<br/>LR or tune optimizer, fewer<br/>regularizers"]
    B1 --> S
    T -- no --> V{"Validation error much higher<br/>than training?"}
    V -- yes --> HV["High variance / overfitting"]
    HV --> V1["More data or augmentation,<br/>dropout, weight decay, early<br/>stopping, smaller model"]
    V1 --> S
    V -- no --> TE{"Test error close to validation?"}
    TE -- no --> SH["Validation overfit or distribution<br/>shift: re-split, check leakage"]
    TE -- yes --> DONE["Ship it and monitor"]
    classDef decision fill:#fff4d6,stroke:#c99a00,color:#222
    class T,V,TE decision
```

## 26. BatchNorm vs LayerNorm axes

Which values share one mean and variance, for activations of shape (batch B, features C). Formulas in [DL_MATH §8](./DL_MATH.md#8-normalization-batchnorm-and-layernorm).

```mermaid
flowchart LR
    subgraph BN["BatchNorm: per feature, across the batch"]
        direction TB
        b1["sample 1: feature c"] --- b2["sample 2: feature c"] --- b3["sample B: feature c"]
        b3 --> bs["μ_c, σ_c from B values; running<br/>stats at eval"]
    end
    subgraph LN["LayerNorm: per sample, across features"]
        direction TB
        l1["sample b: feature 1"] --- l2["sample b: feature 2"] --- l3["sample b: feature C"]
        l3 --> ls["μ_b, σ_b from C values; same at<br/>train and eval"]
    end
```

## 27. Attention QKV flow

Scaled dot-product attention for one head. See [DL_MATH §11](./DL_MATH.md#11-scaled-dot-product-attention) for why we divide by √d_k.

```mermaid
flowchart LR
    X["Input X (n × d)"] --> Q["Q = X W_Q"]
    X --> K["K = X W_K"]
    X --> V["V = X W_V"]
    Q --> S["Scores = Q Kᵀ (n × n)"]
    K --> S
    S --> SC["Scale by 1/√d_k"]
    SC --> M["Add mask (padding or causal: -inf)"]
    M --> SM["Softmax over keys (rows sum to 1)"]
    SM --> O["Output = weights · V (n × d_v)"]
    V --> O
```

## 28. Multi-head attention

```mermaid
flowchart TD
    X["X (n × d_model)"] --> H1["Head 1: Q1 K1 V1 (d_model/h each)"]
    X --> H2["Head 2"]
    X --> H3["..."]
    X --> HH["Head h"]
    H1 --> A1["Attention 1"]
    H2 --> A2["Attention 2"]
    H3 --> A3["..."]
    HH --> AH["Attention h"]
    A1 --> C["Concat (n × d_model)"]
    A2 --> C
    A3 --> C
    AH --> C
    C --> WO["Linear W_O"]
    WO --> R["+ residual, LayerNorm"]
```

## 29. Encoder-only vs decoder-only vs encoder-decoder

```mermaid
flowchart TD
    T["Transformer families"] --> E["Encoder-only"]
    T --> D["Decoder-only"]
    T --> ED["Encoder-decoder"]
    E --> E1["Bidirectional attention, masked-LM<br/>pretraining"]
    E1 --> E2["BERT, RoBERTa: classification,<br/>NER, embeddings"]
    D --> D1["Causal mask, next-token prediction"]
    D1 --> D2["GPT, Llama, Mistral: chat, code,<br/>generation"]
    ED --> ED1["Encoder reads input; decoder uses<br/>cross-attention"]
    ED1 --> ED2["T5, BART, original Transformer:<br/>translation, summarization"]
```

## 30. LoRA adapter

Low-rank adaptation: the pretrained weight is frozen and only the small matrices A and B are trained.

```mermaid
flowchart LR
    X["x (d_in)"] --> W["Frozen W (d_out × d_in)"]
    X --> A["A (r × d_in), trainable"]
    A --> B["B (d_out × r), trainable, init 0"]
    B --> SC["scale α / r"]
    W --> SUM(("+"))
    SC --> SUM
    SUM --> Y["h = W x + (α/r) B A x"]
    Y --> MERGE["After training: merge W' = W +<br/>(α/r) B A, no extra latency"]
```

## 31. RAG pipeline

Retrieval-augmented generation: indexing offline, answering online.

```mermaid
flowchart LR
    subgraph OFF["Offline indexing"]
        direction TB
        DOC["Documents"] --> CH["Chunk (e.g. 300-800 tokens, overlap)"]
        CH --> EMB["Embedding model"]
        EMB --> VDB[("Vector store")]
    end
    subgraph ON["Online query"]
        direction TB
        Q["User question"] --> QE["Embed query"]
        QE --> RET["Top-k similarity search"]
        RET --> RR["Optional re-ranker"]
        RR --> PR["Prompt = instructions + retrieved<br/>chunks + question"]
        PR --> LLM["LLM"]
        LLM --> ANS["Answer with citations"]
    end
    VDB --> RET
```

## 32. Deployment and MLOps pipeline

```mermaid
flowchart LR
    DATA["Data + versioning"] --> TRAIN["Training with tracked config and seed"]
    TRAIN --> EVAL{"Beats baseline on held-out test?"}
    EVAL -- no --> DATA
    EVAL -- yes --> REG["Model registry: weights +<br/>preprocessing + metrics"]
    REG --> PKG["Package: state_dict / TorchScript<br/>/ ONNX in a container"]
    PKG --> SERVE["Serve: FastAPI, Streamlit, batch job"]
    SERVE --> MON["Monitor latency, errors, input<br/>drift, live accuracy"]
    MON -- "drift or decay" --> DATA
    classDef decision fill:#fff4d6,stroke:#c99a00,color:#222
    class EVAL decision
```

## 33. Debugging a model that is not learning

```mermaid
flowchart TD
    S["Loss not going down"] --> N{"NaN or inf?"}
    N -- yes --> N1["Lower LR, clip gradients, check<br/>log(0) and division, check input<br/>NaNs"]
    N -- no --> O{"Can it overfit 1 small batch?"}
    O -- no --> O1["Bug: check labels, loss input<br/>(logits vs probs), zero_grad,<br/>model.train(), shapes"]
    O -- yes --> L{"Train loss flat from the start?"}
    L -- yes --> L1["LR too low or too high, bad init,<br/>dead ReLUs, data not normalized"]
    L -- no --> V{"Validation much worse than train?"}
    V -- yes --> V1["Overfitting or leakage: see diagram 25"]
    V -- no --> G["Training works: tune for more accuracy"]
    classDef decision fill:#fff4d6,stroke:#c99a00,color:#222
    class N,O,L,V decision
```

## 34. KV cache in autoregressive decoding

Each new token only computes its own query, key and value; past keys and values are reused.

```mermaid
sequenceDiagram
    participant U as Prompt
    participant M as Decoder
    participant C as KV cache
    U->>M: Prefill: all prompt tokens at once
    M->>C: Store K and V for every layer and token
    loop Each new token
        M->>M: Compute q, k, v for the newest token only
        M->>C: Append k, v
        C-->>M: All past K, V
        M->>M: Attention of q over cached K, V, then sample next token
    end
    Note over M,C: Cost per step O(n) instead of O(n²), and memory grows with sequence length
```


---

# Part 4: From *Fundamentals of Deep Learning* (35–41)

Diagrams 35–41, from Buduma, Buduma and Papa (O'Reilly, 2nd ed.). Study notes per chapter: [pdf_notes/fundamentals_of_dl/](./pdf_notes/fundamentals_of_dl/README.md).

## 35. Why training is hard and what fixes it

Chapter 6: the real obstacles are saddles, flat regions and ill-conditioning, not bad local minima.

```mermaid
flowchart TD
    P["Training is slow or stuck"] --> Q{"What is going wrong?"}
    Q -- "Local minimum" --> LM["Mostly harmless: equivalent copies<br/>exist and most minima generalize<br/>well"]
    Q -- "Saddle or flat region" --> SD["Minibatch noise, momentum,<br/>adaptive optimizers; avoid pure<br/>Newton"]
    Q -- "Ill-conditioned valley" --> IC["Momentum, RMSProp or Adam,<br/>normalization layers"]
    Q -- "Bad step size" --> LR["Tune the LR; add warmup and decay"]
    LM --> A["Also make the architecture easier<br/>to optimize: ResNet, BatchNorm,<br/>attention"]
    SD --> A
    IC --> A
    LR --> A
    classDef decision fill:#fff4d6,stroke:#c99a00,color:#222
    class Q decision
```

## 36. Neural style transfer: Gram-matrix losses

Chapter 7: optimize the pixels of a new image so that content comes from one picture and style from another. Formulas in [DL_MATH §18](./DL_MATH.md#18-gram-matrices-and-neural-style-transfer).

```mermaid
flowchart LR
    C["Content photo p"] --> V1["Pretrained CNN (VGG): deep layer"]
    S["Style artwork a"] --> V2["Pretrained CNN: several layers,<br/>Gram matrices"]
    X["Generated image x (start: noise or<br/>the photo)"] --> V3["Same CNN"]
    V1 --> EC["Content loss: squared difference<br/>of feature maps"]
    V3 --> EC
    V2 --> ES["Style loss: squared difference of<br/>Gram matrices"]
    V3 --> ES
    EC --> T["Total loss = alpha * content +<br/>beta * style"]
    ES --> T
    T --> G["Backpropagate to the pixels of x,<br/>update x"]
    G --> X
```

## 37. PCA vs autoencoder vs denoising and sparse autoencoders

Chapter 8: from linear to nonlinear to robust and interpretable representations.

```mermaid
flowchart TD
    D["High-dimensional data"] --> PCA["PCA: top eigenvectors of the<br/>covariance, linear projection"]
    D --> AE["Autoencoder: encoder, bottleneck<br/>code, decoder, reconstruction loss"]
    PCA --> L["Fails on nonlinear structure<br/>(concentric circles)"]
    L --> AE
    AE --> DAE["Denoising AE: corrupt the input,<br/>reconstruct the clean one, robust<br/>codes"]
    AE --> SAE["Sparse AE: penalty makes few code<br/>units active, more interpretable"]
    AE --> VAE["VAE: probabilistic code with KL<br/>regularizer, can generate samples"]
    DAE --> SM["Link to score matching: denoiser<br/>approximates the score"]
```

## 38. Word2Vec: skip-gram with noise-contrastive training

```mermaid
flowchart LR
    T["Target word index"] --> E["Embedding lookup table V x d"]
    E --> U["Target vector"]
    CW["True context word"] --> E2["Same table"]
    NW["k random non-context words"] --> E2
    E2 --> V["Context vectors"]
    U --> LG["Binary logistic scores: is this<br/>word in the context?"]
    V --> LG
    LG --> LOSS["Loss: context word should score<br/>high, noise words low"]
    LOSS --> UP["Update the embeddings"]
```

## 39. Beam search: expand and prune

Chapter 9: instead of committing greedily, keep the best b hypotheses. Beam size b = 2 shown.

```mermaid
flowchart TD
    S0["Start"] --> H1["Hypothesis A: p = 0.5"]
    S0 --> H2["Hypothesis B: p = 0.4"]
    H1 --> A1["A + x1: 0.30"]
    H1 --> A2["A + x2: 0.15"]
    H2 --> B1["B + y1: 0.32"]
    H2 --> B2["B + y2: 0.04"]
    A1 --> K["Prune to the best b = 2: keep B +<br/>y1 (0.32) and A + x1 (0.30)"]
    B1 --> K
    A2 --> D["Dropped"]
    B2 --> D
    K --> N["Next step: expand each kept<br/>hypothesis again"]
```

A greedy decoder would have kept only hypothesis A and could never recover B + y1, which is better than every continuation of A except A + x1 (the book's garden-path example).

## 40. Three families of generative models

Chapter 10.

```mermaid
flowchart TD
    G["Goal: sample from p(x)"] --> GAN["GAN: implicit model"]
    G --> VAE["VAE: explicit latent-variable model"]
    G --> SB["Score-based: model the gradient of log p"]
    GAN --> G1["Generator G(z) vs discriminator D;<br/>minimax game"]
    G1 --> G2["Sample: one forward pass. Risk:<br/>mode collapse"]
    VAE --> V1["Encoder q(z|x), decoder p(x|z),<br/>maximize the ELBO,<br/>reparameterization"]
    V1 --> V2["Sample: z from the prior, then<br/>decode. Risk: blurry"]
    SB --> S1["Learn the score by (denoising)<br/>score matching"]
    S1 --> S2["Sample: Langevin dynamics, many<br/>small steps. Risk: slow"]
```

## 41. Choosing an interpretability method

Chapter 11 (the part contained in the supplied PDF).

```mermaid
flowchart TD
    Q["Need to explain a model"] --> W{"Scope?"}
    W -- "Global: what matters overall" --> G{"Model type"}
    W -- "One prediction" --> E["Extractive rationalization,<br/>saliency, LIME or SHAP (see notes)"]
    G -- "Tree or forest" --> T["Built-in importance from<br/>information gain"]
    G -- "Linear" --> L["Read the coefficients (scale<br/>features first)"]
    G -- "Black box" --> B{"Features correlated?"}
    B -- yes --> B1["Group features: permute them<br/>together, or drop one; be careful<br/>with PDP"]
    B -- no --> B2["Permutation importance and partial<br/>dependence plots"]
    classDef decision fill:#fff4d6,stroke:#c99a00,color:#222
    class W,G,B decision
```

## 42. Reference-notebook artifact and leakage checklist

Based on the seven Keras notebooks and three Streamlit apps in [REFERENCE_NOTEBOOKS_DEEP_DIVE.md](./REFERENCE_NOTEBOOKS_DEEP_DIVE.md).

```mermaid
flowchart TD
    D["Raw dataset"] --> SP["Split: train / val / test<br/>(touch test once at the end)"]
    SP --> Q1{"Using GridSearchCV?"}
    Q1 -- yes --> P1["Put StandardScaler inside<br/>sklearn Pipeline"]
    Q1 -- no --> P2["Fit encoders & scaler on<br/>X_train only"]
    P1 --> TR["Train with EarlyStopping<br/>on val split (never X_test)"]
    P2 --> TR
    TR --> SV["Save model + encoders +<br/>scaler + column order"]
    SV --> AP["Streamlit app: load once<br/>with @st.cache_resource"]
    classDef decision fill:#fff4d6,stroke:#c99a00,color:#222
    class Q1 decision
```

## 43. Normalization axes: BatchNorm vs LayerNorm vs GroupNorm

From *Fundamentals of Deep Learning* Ch. 7 ([07_convolutional_neural_networks.md](./pdf_notes/fundamentals_of_dl/07_convolutional_neural_networks.md)).

```mermaid
flowchart TD
    X["Activation tensor<br/>(N, C, H, W) or (N, T, d)"] --> Q1{"Sequence / Transformer?"}
    Q1 -- yes --> LN["LayerNorm<br/>normalize over feature dim d<br/>per token (batch-independent)"]
    Q1 -- no --> Q2{"Vision CNN:<br/>batch size N >= 16?"}
    Q2 -- yes --> BN["BatchNorm<br/>normalize over (N, H, W)<br/>per channel C"]
    Q2 -- "no (N = 1..8)" --> GN["GroupNorm<br/>split C into G groups,<br/>normalize over (C/G, H, W)"]
    GN -.-> EX["G = 1 -> LayerNorm<br/>G = C -> InstanceNorm"]
    classDef decision fill:#fff4d6,stroke:#c99a00,color:#222
    class Q1,Q2 decision
```

---

# Part 5: From a 2020 interview Q&A compilation (44–48)

Diagrams 44–48 go with [Interview Q&A Section D6](./DL_INTERVIEW_QUESTIONS.md#d6-from-a-2020-interview-qa-compilation) (questions 214–237).

## 44. Valid vs same padding, and a filter larger than the input

Output size is $\left\lfloor (n + 2p - k)/s \right\rfloor + 1$. Examples use a $5\times5$ input and stride 1 ([D6 Q217](./DL_INTERVIEW_QUESTIONS.md#d6-from-a-2020-interview-qa-compilation)).

```mermaid
flowchart TD
    IN["Input 5 x 5"] --> K{"Kernel size vs input"}
    K -- "3 x 3, valid (p = 0)" --> V["Output 3 x 3<br/>n - k + 1"]
    K -- "3 x 3, same (p = 1)" --> S["Output 5 x 5<br/>same size as input"]
    K -- "7 x 7, valid (p = 0)" --> BAD["5 - 7 + 1 = -1<br/>not defined"]
    BAD --> P1["Add p = 1: padded 7 x 7<br/>output 1 x 1"]
    BAD --> P3["Add p = 3 (same): padded 11 x 11<br/>output 5 x 5"]
    classDef decision fill:#fff4d6,stroke:#c99a00,color:#222
    class K decision
```

## 45. LSTM cell state vs hidden state

The cell state is the additive memory; the hidden state is the gated output ([D6 Q218](./DL_INTERVIEW_QUESTIONS.md#d6-from-a-2020-interview-qa-compilation)).

```mermaid
flowchart LR
    CP["Cell state c(t-1)"] --> FG["x forget gate f(t)"]
    FG --> ADD["+"]
    IG["Input gate i(t) x candidate"] --> ADD
    ADD --> CT["Cell state c(t)<br/>long-term memory,<br/>additive path for gradients"]
    CT --> TH["tanh"]
    TH --> OG["x output gate o(t)"]
    OG --> HT["Hidden state h(t)<br/>exposed output to next layer<br/>and next step"]
    HT -.-> NX["Next step gates use h(t-1)"]
```

## 46. Hard vs soft parameter sharing

Both share information across tasks. Soft sharing does not mean training one task at a time ([D6 Q225](./DL_INTERVIEW_QUESTIONS.md#d6-from-a-2020-interview-qa-compilation)).

```mermaid
flowchart TD
    MT["Multi-task learning"] --> H["Hard sharing"]
    MT --> SO["Soft sharing"]
    H --> HS["One shared trunk<br/>one head per task<br/>trunk updated by sum of losses"]
    SO --> SS["Separate model per task<br/>penalty keeps corresponding<br/>weights close"]
    MT -.-> NO["Not sharing: train each task<br/>on its own model, independently"]
```

## 47. Static vs contextual word embeddings

One vector per word type, or one vector per occurrence ([D6 Q226](./DL_INTERVIEW_QUESTIONS.md#d6-from-a-2020-interview-qa-compilation)).

```mermaid
flowchart TD
    W["Word 'bank' in two sentences"] --> ST["Static: word2vec, GloVe, fastText"]
    W --> CX["Contextual: ELMo, BERT, later Transformers"]
    ST --> SV["One vector per word type<br/>river bank = bank account"]
    CX --> CV["One vector per occurrence<br/>computed from surrounding words<br/>two senses get different vectors"]
    SV -.-> AD["Can still be trained on your corpus<br/>or loaded and fine-tuned"]
```

## 48. GAN variants by what conditions the generator

What the generator receives decides the variant ([D6 Q236](./DL_INTERVIEW_QUESTIONS.md#d6-from-a-2020-interview-qa-compilation)).

```mermaid
flowchart TD
    G["Generator input"] --> Z["Noise only"]
    G --> L["Noise + class label"]
    G --> I["Input image"]
    Z --> GAN["Plain GAN<br/>random samples from p(x)"]
    Z --> PG["Progressive growing<br/>start low resolution,<br/>add layers over training"]
    L --> CG["Conditional GAN<br/>choose the class, models p(x given y)"]
    I --> P2P["pix2pix<br/>paired image-to-image translation"]
    I --> CY["CycleGAN<br/>unpaired domains,<br/>cycle-consistency loss"]
    I --> SR["Super-resolution<br/>low resolution to high resolution"]
```

---

# Part 6: Review suggestions: diffusion, LoRA, tracking and capstone (49–52)

## 49. DDPM: forward noising, training and ancestral sampling

Goes with [concepts_code/20_ddpm_toy.py](../concepts_code/20_ddpm_toy.py) and the [diffusion notes](./DIFFUSION_MODELS.md#hands-on-train-a-tiny-ddpm-on-2-d-data).

```mermaid
flowchart LR
    X0["Data x0<br/>8 Gaussians on a ring"] --> FW["Forward: add noise<br/>x_t = sqrt(a_bar) x0 + sqrt(1 - a_bar) eps"]
    T["Random step t"] --> FW
    FW --> NET["Noise predictor<br/>MLP + time embedding"]
    T --> NET
    NET --> L["Loss: ||eps - eps_theta(x_t, t)||^2"]
    L -.-> TR["Trained model"]
    N["x_T ~ N(0, I)"] --> RV["Reverse step t -> t-1<br/>subtract predicted noise,<br/>add small noise"]
    TR --> RV
    RV --> RV
    RV --> OUT["x_0: samples on the ring"]
```

## 50. LoRA: frozen weights plus a low-rank update

Goes with the [LoRA lab](../LLM_PEFT_Exercise/README.md).

```mermaid
flowchart LR
    X["Input x"] --> W["Frozen weight W<br/>(d x k)"]
    X --> A["Trainable A<br/>(r x k), r << d"]
    A --> B["Trainable B<br/>(d x r), starts at 0"]
    W --> S["Output = W x + (alpha / r) B A x"]
    B --> S
    S --> M["Merge after training:<br/>W' = W + (alpha / r) B A"]
```

## 51. Experiment tracking loop

Goes with [Experiment tracking](./EXPERIMENT_TRACKING.md).

```mermaid
flowchart LR
    C["Config: lr, batch size,<br/>seed, LoRA rank"] --> RUN["Training run"]
    RUN --> LOG["mlflow.log_params<br/>mlflow.log_metric (per epoch)<br/>log artifacts and model"]
    LOG --> DB[("Local SQLite store<br/>mlflow.db")]
    DB --> UI["mlflow ui<br/>compare runs side by side"]
    UI --> Q{"Better than<br/>the last run?"}
    Q -- yes --> KEEP["Keep config,<br/>save model with run"]
    Q -- no --> C
    classDef decision fill:#fff4d6,stroke:#c99a00,color:#222
    class Q decision
```

## 52. Capstone: SMS spam classifier pipeline

Goes with the [capstone](../Capstone_Spam_LoRA/README.md).

```mermaid
flowchart TD
    D["SMS Spam Collection<br/>5,573 messages"] --> SP["Stratified split<br/>train 70% / val 10% / test 20%"]
    SP --> B["Baseline:<br/>TF-IDF + logistic regression"]
    SP --> F["DistilBERT frozen<br/>+ head"]
    SP --> LO["DistilBERT + LoRA<br/>q_lin, v_lin"]
    B --> TH["Pick threshold on validation<br/>(best spam F1)"]
    F --> TH
    LO --> TH
    TH --> TE["Test metrics: accuracy, precision,<br/>recall, F1, ROC-AUC, PR-AUC"]
    TE --> ML["MLflow: one run per model"]
    LO --> APP["Streamlit app"]
```

---

<!-- footnav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · ← Prev: [Math for DL](./DL_MATH.md) · Next: [Interview Q&A](./DL_INTERVIEW_QUESTIONS.md) →
<!-- /footnav -->
