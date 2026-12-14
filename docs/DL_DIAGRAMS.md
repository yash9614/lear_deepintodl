# Deep Learning Diagrams

All diagrams are [Mermaid](https://mermaid.js.org/), which GitHub renders natively. Shapes and sizes are taken from the notebooks in this repository where noted. For the formulas behind each picture see the [Concepts Cheat Sheet](./DL_CONCEPTS_CHEATSHEET.md) and [Math for DL](./DL_MATH.md).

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

---

## 1. Learning roadmap

```mermaid
flowchart TD
    P0["Phase 0: ML prerequisites"] --> P1["Phase 1: Neural networks and PyTorch"]
    P1 --> P2["Phase 2: Optimizers, regularization, tuning"]
    P2 --> P3["Phase 3: CNNs and transfer learning"]
    P3 --> P4["Phase 4: Sequence models: RNN, LSTM, GRU"]
    P4 --> P5["Phase 5: Attention and Transformers"]
    P5 --> P6["Phase 6: Projects and consolidation"]

    P1 -.-> N1["NeuralNetworks_PyTorch_Exercise"]
    P2 -.-> N2["Model_Optimization_* exercises"]
    P3 -.-> N3["CNN_Exercise"]
    P4 -.-> N4["Streamlit apps and reference repo notebooks"]
    P5 -.-> N5["Transformers_Exercise"]
    P6 -.-> N6["MUST_DO_PROJECTS.md"]
```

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
    A -- yes --> U["Underfitting: bigger model, higher LR, train longer"]
    A -- no --> B{"Train falls, val rises?"}
    B -- yes --> O["Overfitting: dropout, weight decay, augmentation, early stopping"]
    B -- no --> C{"Loss spikes or NaN?"}
    C -- yes --> D["Lower LR, clip gradients, check input scaling"]
    C -- no --> E["Healthy: both decrease and track each other"]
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
    IMG["Image, resized and ImageNet-normalized"] --> BB["ResNet18 backbone, ImageNet weights, FROZEN"]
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
    A["Simple RNN: one hidden state, vanishing gradients"] --> B["LSTM / GRU: gates protect long-term memory"]
    B --> C["Seq2Seq: encoder-decoder with context vector"]
    C --> D["Attention: decoder looks at all encoder states"]
    D --> E["Transformer: attention only, parallel over tokens"]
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
    IN["Token embeddings + positional encoding"] --> MHA["Multi-head self-attention: softmax(QK^T / sqrt(dk)) V"]
    IN --> ADD1["Add (residual)"]
    MHA --> ADD1
    ADD1 --> LN1["LayerNorm"]
    LN1 --> FFN["Feed-forward network"]
    LN1 --> ADD2["Add (residual)"]
    FFN --> ADD2
    ADD2 --> LN2["LayerNorm"]
    LN2 --> OUT["Contextual representations, repeated N times"]
```

## 14. BERT fine-tuning pipeline

Matches [Transformers_Solutions_Clean.ipynb](../Transformers_Exercise/Transformers_Solutions_Clean.ipynb).

```mermaid
flowchart LR
    TXT["Tweets"] --> TOK["AutoTokenizer: bert-base-cased, max_length 128, truncation, padding"]
    TOK --> DS["Custom Dataset and DataLoader"]
    DS --> BERT["BertForSequenceClassification, num_labels = 2"]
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
        CSV["Churn_Modelling.csv"] --> PRE["Drop id columns, encode Gender and Geography"]
        PRE --> SPLIT["Train/test split"]
        SPLIT --> SC["StandardScaler fit on train"]
        SC --> NET["Dense 64 relu, Dense 32 relu, Dense 1 sigmoid"]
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
```

## 16. Repository map

```mermaid
flowchart TD
    ROOT["lear_deepintodl"] --> DOCS["docs/: concepts, diagrams, reference map"]
    ROOT --> KN["Krish_Naik_Bootcamp_DL/: roadmap, notes, quizzes, Streamlit apps"]
    ROOT --> EX["Exercise folders: PyTorch, NeuralNetworks, Model_Optimization_*, CNN, Transformers"]
    ROOT --> CS["colab_solutions/: 10 Colab-ready solved notebooks"]
    ROOT --> SS["SelfStudy_IndustryCV_VisualSort/: transfer-learning study"]
    ROOT --> PDF["DL_Takeaways_CH7 to CH13 PDFs"]
    ROOT --> EXTRA["gpt2_next_word_prediction.ipynb, Download files/, cmqs of ld/"]
    ROOT --> CC["concepts_code/: 16 runnable PyTorch concept demos"]
```


---

# Part 2: Diagrams for the concepts_code demos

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
```

## 18. Variational Autoencoder

From [09_autoencoder_and_vae.py](../concepts_code/09_autoencoder_and_vae.py).

```mermaid
flowchart LR
    X["Input x"] --> ENC["Encoder"]
    ENC --> MU["mu"]
    ENC --> LV["log sigma^2"]
    EPS["eps ~ N(0, I)"] --> Z["z = mu + sigma * eps (reparameterization)"]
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
    Q -- yes --> S["best = val loss; save state_dict; bad_epochs = 0"]
    Q -- no --> C["bad_epochs + 1"]
    C --> P{"bad_epochs >= patience?"}
    P -- no --> N["Next epoch"]
    S --> N
    P -- yes --> RB["Stop and restore best weights"]
    RB --> EX["Export: state_dict + preprocessing + threshold"]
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
```

*Part 2 added: 2026-12-14*


---

**Part 3: math, modern architectures and practice.** The formulas behind these are in [DL_MATH.md](./DL_MATH.md); the concept checklist is [MUST_KNOW_CONCEPTS.md](./MUST_KNOW_CONCEPTS.md).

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
    GD["Gradient descent: θ -= η g"] --> SGD["Mini-batch SGD"]
    SGD --> MOM["Momentum: velocity term"]
    MOM --> NAG["Nesterov: look-ahead gradient"]
    SGD --> ADAG["AdaGrad: per-parameter LR from sum of g²"]
    ADAG --> RMS["RMSProp: moving average of g²"]
    MOM --> ADAM["Adam: momentum + RMSProp + bias correction"]
    RMS --> ADAM
    ADAM --> ADAMW["AdamW: decoupled weight decay"]
    ADAM --> NADAM["NAdam: Adam + Nesterov"]
    ADAMW --> TIP["Default for Transformers; SGD+momentum still strong for CNNs"]
```

## 25. Bias-variance decision flow

What to change after reading the train and validation curves.

```mermaid
flowchart TD
    S["Train and evaluate"] --> T{"Training error high?"}
    T -- yes --> HB["High bias / underfitting"]
    HB --> B1["Bigger model, train longer, raise LR or tune optimizer, fewer regularizers"]
    B1 --> S
    T -- no --> V{"Validation error much higher than training?"}
    V -- yes --> HV["High variance / overfitting"]
    HV --> V1["More data or augmentation, dropout, weight decay, early stopping, smaller model"]
    V1 --> S
    V -- no --> TE{"Test error close to validation?"}
    TE -- no --> SH["Validation overfit or distribution shift: re-split, check leakage"]
    TE -- yes --> DONE["Ship it and monitor"]
```

## 26. BatchNorm vs LayerNorm axes

Which values share one mean and variance, for activations of shape (batch B, features C). Formulas in [DL_MATH §8](./DL_MATH.md#8-normalization-batchnorm-and-layernorm).

```mermaid
flowchart LR
    subgraph BN["BatchNorm: per feature, across the batch"]
        direction TB
        b1["sample 1: feature c"] --- b2["sample 2: feature c"] --- b3["sample B: feature c"]
        b3 --> bs["μ_c, σ_c from B values; running stats at eval"]
    end
    subgraph LN["LayerNorm: per sample, across features"]
        direction TB
        l1["sample b: feature 1"] --- l2["sample b: feature 2"] --- l3["sample b: feature C"]
        l3 --> ls["μ_b, σ_b from C values; same at train and eval"]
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
    E --> E1["Bidirectional attention, masked-LM pretraining"]
    E1 --> E2["BERT, RoBERTa: classification, NER, embeddings"]
    D --> D1["Causal mask, next-token prediction"]
    D1 --> D2["GPT, Llama, Mistral: chat, code, generation"]
    ED --> ED1["Encoder reads input; decoder uses cross-attention"]
    ED1 --> ED2["T5, BART, original Transformer: translation, summarization"]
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
    Y --> MERGE["After training: merge W' = W + (α/r) B A, no extra latency"]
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
        RR --> PR["Prompt = instructions + retrieved chunks + question"]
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
    EVAL -- yes --> REG["Model registry: weights + preprocessing + metrics"]
    REG --> PKG["Package: state_dict / TorchScript / ONNX in a container"]
    PKG --> SERVE["Serve: FastAPI, Streamlit, batch job"]
    SERVE --> MON["Monitor latency, errors, input drift, live accuracy"]
    MON -- "drift or decay" --> DATA
```

## 33. Debugging a model that is not learning

```mermaid
flowchart TD
    S["Loss not going down"] --> N{"NaN or inf?"}
    N -- yes --> N1["Lower LR, clip gradients, check log(0) and division, check input NaNs"]
    N -- no --> O{"Can it overfit 1 small batch?"}
    O -- no --> O1["Bug: check labels, loss input (logits vs probs), zero_grad, model.train(), shapes"]
    O -- yes --> L{"Train loss flat from the start?"}
    L -- yes --> L1["LR too low or too high, bad init, dead ReLUs, data not normalized"]
    L -- no --> V{"Validation much worse than train?"}
    V -- yes --> V1["Overfitting or leakage: see diagram 25"]
    V -- no --> G["Training works: tune for more accuracy"]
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

*Part 3 added: 2026-12-14*


---

**Part 4: from *Fundamentals of Deep Learning* (Buduma, Buduma, Papa; O'Reilly, 2nd ed.).** Study notes per chapter: [pdf_notes/fundamentals_of_dl/](./pdf_notes/fundamentals_of_dl/README.md).

## 35. Why training is hard and what fixes it

Chapter 6: the real obstacles are saddles, flat regions and ill-conditioning, not bad local minima.

```mermaid
flowchart TD
    P["Training is slow or stuck"] --> Q{"What does the loss surface look like locally?"}
    Q --> LM["Local minimum"]
    Q --> SD["Saddle point or flat region (gradient near 0)"]
    Q --> IC["Ill-conditioned: narrow elliptical valley, zig-zag"]
    Q --> LR["Step size unsuitable"]
    LM --> LM1["Mostly harmless: permutation and ReLU-scaling copies are equivalent; many minima generalize like the global one"]
    SD --> SD1["Minibatch noise, momentum, adaptive optimizers; avoid pure Newton"]
    IC --> IC1["Momentum, RMSProp/Adam, normalization layers, better parametrization"]
    LR --> LR1["Tune LR, warmup and decay, adaptive LR (AdaGrad, RMSProp, Adam)"]
    SD1 --> A["Also: architectures that are easier to optimize (ResNet, BatchNorm, attention)"]
    IC1 --> A
    LR1 --> A
```

## 36. Neural style transfer: Gram-matrix losses

Chapter 7: optimize the pixels of a new image so that content comes from one picture and style from another. Formulas in [DL_MATH §18](./DL_MATH.md#18-gram-matrices-and-neural-style-transfer).

```mermaid
flowchart LR
    C["Content photo p"] --> V1["Pretrained CNN (VGG): deep layer"]
    S["Style artwork a"] --> V2["Pretrained CNN: several layers, Gram matrices"]
    X["Generated image x (start: noise or the photo)"] --> V3["Same CNN"]
    V1 --> EC["Content loss: squared difference of feature maps"]
    V3 --> EC
    V2 --> ES["Style loss: squared difference of Gram matrices"]
    V3 --> ES
    EC --> T["Total loss = alpha * content + beta * style"]
    ES --> T
    T --> G["Backpropagate to the pixels of x, update x"]
    G --> X
```

## 37. PCA vs autoencoder vs denoising and sparse autoencoders

Chapter 8: from linear to nonlinear to robust and interpretable representations.

```mermaid
flowchart TD
    D["High-dimensional data"] --> PCA["PCA: top eigenvectors of the covariance, linear projection"]
    D --> AE["Autoencoder: encoder, bottleneck code, decoder, reconstruction loss"]
    PCA --> L["Fails on nonlinear structure (concentric circles)"]
    L --> AE
    AE --> DAE["Denoising AE: corrupt the input, reconstruct the clean one, robust codes"]
    AE --> SAE["Sparse AE: penalty makes few code units active, more interpretable"]
    AE --> VAE["VAE: probabilistic code with KL regularizer, can generate samples"]
    DAE --> SM["Link to score matching: denoiser approximates the score"]
```

## 38. Word2Vec: skip-gram with noise-contrastive training

```mermaid
flowchart LR
    T["Target word index"] --> E["Embedding lookup table V x d"]
    E --> U["Target vector"]
    CW["True context word"] --> E2["Same table"]
    NW["k random non-context words"] --> E2
    E2 --> V["Context vectors"]
    U --> LG["Binary logistic scores: is this word in the context?"]
    V --> LG
    LG --> LOSS["Loss: context word should score high, noise words low"]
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
    A1 --> K["Prune to the best b = 2: keep B + y1 (0.32) and A + x1 (0.30)"]
    B1 --> K
    A2 --> D["Dropped"]
    B2 --> D
    K --> N["Next step: expand each kept hypothesis again"]
```

A greedy decoder would have kept only hypothesis A and could never recover B + y1, which is better than every continuation of A except A + x1 (the book's garden-path example).

## 40. Three families of generative models

Chapter 10.

```mermaid
flowchart TD
    G["Goal: sample from p(x)"] --> GAN["GAN: implicit model"]
    G --> VAE["VAE: explicit latent-variable model"]
    G --> SB["Score-based: model the gradient of log p"]
    GAN --> G1["Generator G(z) vs discriminator D; minimax game"]
    G1 --> G2["Sample: one forward pass. Risk: mode collapse"]
    VAE --> V1["Encoder q(z|x), decoder p(x|z), maximize the ELBO, reparameterization"]
    V1 --> V2["Sample: z from the prior, then decode. Risk: blurry"]
    SB --> S1["Learn the score by (denoising) score matching"]
    S1 --> S2["Sample: Langevin dynamics, many small steps. Risk: slow"]
```

## 41. Choosing an interpretability method

Chapter 11 (the part contained in the supplied PDF).

```mermaid
flowchart TD
    Q["Need to explain a model"] --> W{"Scope?"}
    W -- "Global: what matters overall" --> G{"Model type"}
    W -- "One prediction" --> E["Extractive rationalization, saliency, LIME or SHAP (see notes)"]
    G -- "Tree or forest" --> T["Built-in importance from information gain"]
    G -- "Linear" --> L["Read the coefficients (scale features first)"]
    G -- "Black box" --> B{"Features correlated?"}
    B -- yes --> B1["Group features: permute them together, or drop one; be careful with PDP"]
    B -- no --> B2["Permutation importance and partial dependence plots"]
```

*Part 4 added: 2026-12-14*
