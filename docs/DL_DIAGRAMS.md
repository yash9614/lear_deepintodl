# Deep Learning Diagrams

All diagrams are [Mermaid](https://mermaid.js.org/), which GitHub renders natively. Shapes and sizes are taken from the notebooks in this repository where noted. For the formulas behind each picture see the [Concepts Cheat Sheet](./DL_CONCEPTS_CHEATSHEET.md).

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
```

*Last updated: 2026-12-14*
