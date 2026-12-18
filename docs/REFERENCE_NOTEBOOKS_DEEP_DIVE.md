# Reference Notebooks Deep Dive (Nrish_Karik_SataDience/DL)

<!-- nav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · ← Prev: [Reference course worked examples](./REFERENCE_COURSE_WORKED_EXAMPLES.md)
<!-- /nav -->

An engineering companion to the seven Keras notebooks and three Streamlit apps in [yash9614/Nrish_Karik_SataDience/tree/main/DL](https://github.com/yash9614/Nrish_Karik_SataDience/tree/main/DL). While [REFERENCE_REPO_MAP.md](./REFERENCE_REPO_MAP.md) indexes the files and [REFERENCE_COURSE_WORKED_EXAMPLES.md](./REFERENCE_COURSE_WORKED_EXAMPLES.md) redoes the slide math, this page breaks down **exact tensor shapes, trainable parameter counts, memory & leakage traps, decoding strategies, Streamlit deployment fixes, and clean PyTorch equivalents**. Every number is verified by [concepts_code/18_book_and_ref_notebooks_verified.py](../concepts_code/18_book_and_ref_notebooks_verified.py).

> **Where this fits:** code-level anatomy of the reference projects. File index: [Reference repo map](./REFERENCE_REPO_MAP.md) · slide math: [Reference course worked examples](./REFERENCE_COURSE_WORKED_EXAMPLES.md) · formulas: [DL_MATH](./DL_MATH.md).

## Contents

1. [Exact architecture and parameter-count breakdowns](#1-exact-architecture-and-parameter-count-breakdowns)
2. [Preprocessing, leakage and memory traps](#2-preprocessing-leakage-and-memory-traps)
3. [IMDB index offset and the OOV/vocab-overflow bug](#3-imdb-index-offset-and-the-oovvocab-overflow-bug)
4. [Next-word decoding: greedy argmax vs temperature and top-k](#4-next-word-decoding-greedy-argmax-vs-temperature-and-top-k)
5. [Streamlit deployment patterns and fixes](#5-streamlit-deployment-patterns-and-fixes)
6. [Clean PyTorch equivalents for all three projects](#6-clean-pytorch-equivalents-for-all-three-projects)

---

## 1. Exact architecture and parameter-count breakdowns

Counting parameters before calling `model.fit()` catches wrong input shapes, unexpected embedding blow-ups, and framework bias conventions.

### 1.1 Tabular ANN: Churn classifier and Salary regressor

**Notebooks:** `DL/annclassification/experiments.ipynb` (binary classification) and `salaryregression.ipynb` (regression).  
**Input features ($d=12$):** after dropping `RowNumber`, `CustomerId`, `Surname`, label-encoding `Gender` (1 col), and one-hot encoding `Geography` (3 cols: France, Germany, Spain), `X_train` has shape `(8000, 12)`.

| Layer | Output shape | Parameter math | Params |
|---|---|---|---|
| `Dense(64, activation='relu')` | `(B, 64)` | $12 \times 64 + 64$ | 832 |
| `Dense(32, activation='relu')` | `(B, 32)` | $64 \times 32 + 32$ | 2,080 |
| `Dense(1, sigmoid / linear)` | `(B, 1)` | $32 \times 1 + 1$ | 33 |
| **Total** | | | **2,945** |

- **Churn classifier (`experiments.ipynb`):** Adam ($\eta=0.01$), `binary_crossentropy`, `EarlyStopping(patience=10)` stops around epoch 17 with ~86.0% validation accuracy.
- **Hyperparameter tuning (`hyperparametertuningann.ipynb`):** `GridSearchCV(cv=3)` over 16 configs (48 fits) picks `{'neurons': 16, 'layers': 1, 'epochs': 100}` with 3-fold CV accuracy **0.8584** — a simpler 1-layer network matches the 2-layer 64-32 model on this small tabular dataset.
- **Salary regressor (`salaryregression.ipynb`):** identical **2,945** parameters, linear output head (no activation), `mean_absolute_error` loss. Test MAE is **50,167.86** on `EstimatedSalary` values spread nearly uniformly across `[0, 200,000]` — a textbook baseline check, because predicting the median (`100,000`) of a $\text{Uniform}(0, 200{,}000)$ variable already gives MAE $= 50{,}000$, showing that `EstimatedSalary` in `Churn_Modelling.csv` is nearly independent of the other columns.

### 1.2 IMDB Sentiment Analysis: SimpleRNN

**Notebook:** `DL/simple_rnn_imdb/simplernn.ipynb` (`num_words=10000`, `max_len=500`, 25,000 train / 25,000 test reviews).

| Layer | Output shape | Parameter math | Params | Share |
|---|---|---|---|---|
| `Embedding(10000, 128)` | `(B, 500, 128)` | $10{,}000 \times 128$ | 1,280,000 | **97.5%** |
| `SimpleRNN(128, relu)` | `(B, 128)` | $128 \times (128 + 128 + 1)$ | 32,896 | 2.5% |
| `Dense(1, sigmoid)` | `(B, 1)` | $128 \times 1 + 1$ | 129 | <0.1% |
| **Total** | | | **1,313,025** | 100% |

- **Key observation:** 97.5% of the model's 1.31M parameters live in the embedding lookup table, not the recurrent layer. By epoch 10, training accuracy reaches 94.1% while validation accuracy plateaus around 80–81% (`val_loss` climbs from 0.458 to 0.508) — classic overfitting of a large embedding table without dropout or weight decay.
- **Toy embedding notebook (`embedding.ipynb`):** `Embedding(10000, 10, input_length=8)` has $10{,}000 \times 10 = 100{,}000$ parameters and outputs `(B, 8, 10)`.

### 1.3 Hamlet Next-Word Prediction: Stacked LSTM vs Stacked GRU

**Notebook:** `DL/LSTM RNN/experiemnts.ipynb`. Lowercased *Hamlet* yields `total_words = 4,818` (`len(word_index) + 1`), `max_sequence_len = 14` (so input length is `13`), and **25,732** n-gram prefix sequences (20,585 train / 5,147 test; 644 batches of 32).

| Layer | Output shape | LSTM math | LSTM params | GRU math (Keras `reset_after=True`) | GRU params |
|---|---|---|---|---|---|
| `Embedding(4818, 100)` | `(B, 13, 100)` | $4818 \times 100$ | 481,800 | $4818 \times 100$ | 481,800 |
| Layer 1 (`h=150`, `return_sequences=True`) | `(B, 13, 150)` | $4 \times 150 \times (100+150+1)$ | 150,600 | $3 \times 150 \times (100+150+2)$ | 113,400 |
| `Dropout(0.2)` | `(B, 13, 150)` | — | 0 | — | 0 |
| Layer 2 (`h=100`) | `(B, 100)` | $4 \times 100 \times (150+100+1)$ | 100,400 | $3 \times 100 \times (150+100+2)$ | 75,600 |
| `Dense(4818, softmax)` | `(B, 4818)` | $100 \times 4818 + 4818$ | 486,618 | $100 \times 4818 + 4818$ | 486,618 |
| **Total** | | | **1,219,418** | | **1,157,418** |

- **Framework bias subtlety:** Keras `LSTM` uses one bias vector per gate ($4h(d+h+1)$), while PyTorch `nn.LSTM` uses two ($b_{ih}$ and $b_{hh}$, giving $4h(d+h+2)$). For `GRU`, both Keras (cuDNN default `reset_after=True`) and PyTorch `nn.GRU` use two bias vectors per gate ($3h(d+h+2)$).
- **Variable-overwrite trap:** `experiemnts.ipynb` defines `model` as the LSTM (1,219,418 params), then immediately redefines `model` as the GRU (1,157,418 params) before `model.fit(...)`, and saves it as `next_word_lstm.h5`.

---

## 2. Preprocessing, leakage and memory traps

### 2.1 Train/validation/test leakage in the ANN notebooks

1. **Early stopping on the test set (`experiments.ipynb`, `salaryregression.ipynb`):** passing `validation_data=(X_test, y_test)` to `model.fit` lets `EarlyStopping(restore_best_weights=True)` pick the epoch that looks best on the test split. Always carve a separate validation split (e.g. `validation_split=0.2` on `X_train`, or a 70/15/15 split) and touch `X_test` only once at the end.
2. **Pre-scaled `GridSearchCV` (`hyperparametertuningann.ipynb`):** `StandardScaler` is fit on all of `X_train` *before* 3-fold CV, so each CV validation fold's mean and variance leaked into the scaler. Put the scaler inside `sklearn.pipeline.Pipeline([('scaler', StandardScaler()), ('clf', KerasClassifier(...))])`.
3. **Artifact overwrite (`hyperparametertuningann.ipynb`):** the tuning notebook re-saves `label_encoder_gender.pkl`, `onehot_encoder_geo.pkl`, and `scaler.pkl` in the same folder, potentially clobbering the artifacts produced by `experiments.ipynb`.

### 2.2 The `to_categorical` memory explosion in Hamlet

In `LSTM RNN/experiemnts.ipynb`, the target vector `y` of shape `(25732,)` is converted to dense one-hot floats:

$$25{,}732 \times 4{,}818 \times 4\text{ bytes} \approx 472.9\text{ MB}$$

Keeping integer class IDs (`int64`) uses only $25{,}732 \times 8\text{ bytes} \approx 0.20\text{ MB}$ — a **2,409× memory reduction** with **mathematically identical** loss and gradients:
- In Keras: drop `to_categorical` and compile with `loss="sparse_categorical_crossentropy"`.
- In PyTorch: `nn.CrossEntropyLoss()` already expects integer class IDs of shape `(B,)` and raw logits of shape `(B, V)` (no `Softmax` layer in the model).

---

## 3. IMDB index offset and the OOV/vocab-overflow bug

Keras reserves the first three token IDs in `imdb.load_data(num_words=10000)`:

| ID | Meaning |
|---|---|
| `0` | Padding (`<PAD>`) |
| `1` | Start of sequence (`<START>`) |
| `2` | Out-of-vocabulary (`<OOV>` / `<UNK>`) |
| `3 .. 9999` | Vocabulary words (`word_index[word] + 3`) |

In `DL/simple_rnn_imdb/prediction.ipynb` and `main.py`:

```python
# Buggy reference code:
encoded_review = [word_index.get(word, 2) + 3 for word in words]
```

Two bugs happen at once:
1. An unknown word returns default `2`, then `+ 3` turns it into **`5`** (a real common word!) instead of `2` (`<OOV>`).
2. A rare known word with `word_index[word] = 45000` becomes `45003`, which is **out of range** for `Embedding(10000, 128)` (valid IDs are `0..9999`), crashing on CPU or reading garbage on GPU.

**Fix (3 lines):**

```python
def encode_imdb(text, word_index, num_words=10000):
    out = [1]  # <START>
    for w in text.lower().split():
        idx = word_index.get(w)
        out.append(idx + 3 if (idx is not None and idx + 3 < num_words) else 2)
    return out
```

---

## 4. Next-word decoding: greedy argmax vs temperature and top-k

Both `LSTM RNN/experiemnts.ipynb` and `app.py` pick the next word with `np.argmax(predicted, axis=1)`. On a small corpus like *Hamlet*, greedy decoding quickly gets stuck in high-frequency loops (`"the king of the king of..."`).

Two simple improvements at inference time (no retraining needed):
- **Temperature scaling:** divide logits $z$ by $T > 0$ before softmax, $p_i = \operatorname{softmax}(z / T)_i$.
  - $T \to 0^+$ approaches greedy `argmax` (low entropy, repetitive).
  - $T = 1$ keeps the model's learned distribution.
  - $T > 1$ flattens the distribution (higher entropy, more creative, more risk of nonsense).
- **Top-$k$ sampling:** zero out all probabilities outside the top $k$ tokens (e.g. $k=20$), renormalize, and sample. This prevents sampling from the long tail of 4,800+ improbable words while keeping variety.

Also note a small lookup bug in `LSTM RNN/app.py`: `predicted_word_index = np.argmax(predicted, axis=1)` is a 1-element NumPy array, and looping over `tokenizer.word_index.items()` is $O(V)$ per token; building `index_to_word = {i: w for w, i in tokenizer.word_index.items()}` once makes lookup $O(1)$.

---

## 5. Streamlit deployment patterns and fixes

The three reference apps (`annclassification/app.py`, `simple_rnn_imdb/main.py`, `LSTM RNN/app.py`) execute top-to-bottom on **every** widget interaction in Streamlit, reloading `.h5` models and `.pkl` files from disk on every slider move or button click.

```mermaid
flowchart LR
    subgraph Train["Training (once)"]
        T1["Split train / val / test"] --> T2["Fit encoders & scaler<br/>on train only"]
        T2 --> T3["Train + EarlyStopping<br/>on val split"]
        T3 --> T4["Save model + preprocessors<br/>+ feature column order"]
    end
    subgraph Serve["Streamlit inference (cached)"]
        S1["@st.cache_resource<br/>load model & artifacts once"] --> S2["Align columns to<br/>scaler.feature_names_in_"]
        S2 --> S3["Apply saved transforms<br/>(never refit!)"]
        S3 --> S4["Predict + threshold /<br/>top-k decode"]
    end
    T4 -.-> S1
```

**Production checklist for these apps:**
1. Wrap `load_model(...)` and `pickle.load(...)` in `@st.cache_resource` so heavy weights load once per server process.
2. Enforce column order with `input_df = input_df[scaler.feature_names_in_]` before `scaler.transform(...)` — silent column swaps produce plausible-looking but wrong probabilities.
3. Pass DataFrames (not raw 2D lists like `[[geography]]`) to `OneHotEncoder.transform` to avoid scikit-learn feature-name warnings, and fit with `handle_unknown='ignore'`.
4. Guard against empty text input in the IMDB and Hamlet apps before calling `pad_sequences` and `model.predict`.

---

## 6. Clean PyTorch equivalents for all three projects

Because `lear_deepintodl`'s exercise notebooks use PyTorch while `Nrish_Karik_SataDience/DL` uses Keras, here are the exact PyTorch counterparts:

```python
import torch
import torch.nn as nn

# 1. Tabular ANN (2,945 params) — use BCEWithLogitsLoss (churn) or L1Loss (salary)
class TabularANN(nn.Module):
    def __init__(self, in_features=12):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1),  # raw logit for BCEWithLogitsLoss, or scalar for L1Loss
        )
    def forward(self, x):
        return self.net(x)

# 2. IMDB Sentiment RNN — batch_first=True matches Keras (B, T, d)
class IMDBSimpleRNN(nn.Module):
    def __init__(self, vocab_size=10000, embed_dim=128, hidden_dim=128):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = nn.RNN(embed_dim, hidden_dim, nonlinearity="tanh", batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)
    def forward(self, x):
        _, h_n = self.rnn(self.emb(x))  # h_n: (1, B, hidden_dim)
        return self.fc(h_n[-1])         # raw logit -> BCEWithLogitsLoss

# 3. Hamlet Next-Word Predictor — raw logits -> CrossEntropyLoss (no to_categorical!)
class HamletNextWord(nn.Module):
    def __init__(self, vocab_size=4818, embed_dim=100, use_gru=False):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        rnn_cls = nn.GRU if use_gru else nn.LSTM
        self.rnn1 = rnn_cls(embed_dim, 150, batch_first=True)
        self.drop = nn.Dropout(0.2)
        self.rnn2 = rnn_cls(150, 100, batch_first=True)
        self.fc = nn.Linear(100, vocab_size)
    def forward(self, x):
        out, _ = self.rnn1(self.emb(x))
        out, _ = self.rnn2(self.drop(out))
        return self.fc(out[:, -1, :])   # last time step -> (B, vocab_size)
```

**Verify everything:** run [concepts_code/18_book_and_ref_notebooks_verified.py](../concepts_code/18_book_and_ref_notebooks_verified.py).

---

<!-- footnav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · ← Prev: [Reference course worked examples](./REFERENCE_COURSE_WORKED_EXAMPLES.md)
<!-- /footnav -->
