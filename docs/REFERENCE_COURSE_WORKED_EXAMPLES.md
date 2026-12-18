# Reference Course Worked Examples (Nrish_Karik_SataDience)

<!-- nav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · ← Prev: [Reference repo map](./REFERENCE_REPO_MAP.md) · Next: [Reference notebooks deep dive](./REFERENCE_NOTEBOOKS_DEEP_DIVE.md) →
<!-- /nav -->

The handwritten slide decks in the reference repo's [`DL/` folder](https://github.com/yash9614/Nrish_Karik_SataDience/tree/main/DL) (and the two deep-learning decks kept in its `Stats/` folder) walk through forward propagation, backpropagation, RNNs, LSTM gates and self-attention **with numbers**. The other docs state the formulas; this page redoes those numerical walk-throughs step by step, in this repo's notation, and points out where the handwritten arithmetic slips. Every number below is recomputed by [concepts_code/17_reference_course_worked_examples.py](../concepts_code/17_reference_course_worked_examples.py).

> **Where this fits:** worked numbers for the reference course. Formulas: [cheat sheet §1–11](./DL_CONCEPTS_CHEATSHEET.md) · derivations: [DL_MATH](./DL_MATH.md) · pictures: [Diagrams](./DL_DIAGRAMS.md) · what lives in the reference repo: [Reference repo map](./REFERENCE_REPO_MAP.md).

## Contents

1. [Forward propagation through a 2-hidden-layer network](#1-forward-propagation-through-a-2-hidden-layer-network)
2. [Loss functions and the sign of the gradient](#2-loss-functions-and-the-sign-of-the-gradient)
3. [Backpropagation: chain rule and summing over paths](#3-backpropagation-chain-rule-and-summing-over-paths)
4. [Why sigmoid causes vanishing gradients](#4-why-sigmoid-causes-vanishing-gradients)
5. [Sequential data, and why an ANN struggles with it](#5-sequential-data-and-why-an-ann-struggles-with-it)
6. [Backpropagation through time and vanishing gradients in RNNs](#6-backpropagation-through-time-and-vanishing-gradients-in-rnns)
7. [RNN input/output patterns and bidirectional RNNs](#7-rnn-inputoutput-patterns-and-bidirectional-rnns)
8. [LSTM gates with numbers, variants, and the GRU](#8-lstm-gates-with-numbers-variants-and-the-gru)
9. [Encoder-decoder models and attention](#9-encoder-decoder-models-and-attention)
10. [Self-attention worked example: "The cat sat"](#10-self-attention-worked-example-the-cat-sat)
11. [Why attention scores are scaled by the square root of d_k](#11-why-attention-scores-are-scaled-by-the-square-root-of-d_k)
12. [Sinusoidal positional encoding with numbers](#12-sinusoidal-positional-encoding-with-numbers)
13. [Layer normalization with numbers](#13-layer-normalization-with-numbers)
14. [Padding and look-ahead masks](#14-padding-and-look-ahead-masks)
15. [Notebook patterns from the reference projects](#15-notebook-patterns-from-the-reference-projects)
16. [Corrections to the handwritten slides](#16-corrections-to-the-handwritten-slides)
17. [Interview questions](#17-interview-questions)

---

## 1. Forward propagation through a 2-hidden-layer network

**Source:** `Stats/5-8+Deep+LEarning.pdf`, forward-propagation pages. **Toy data:** a student's IQ, study hours and play hours, with a pass/fail label (for example IQ 95, 4 study hours, 4 play hours).

Network: 3 inputs $\to$ hidden layer 1 (1 sigmoid neuron) $\to$ hidden layer 2 (1 sigmoid neuron) $\to$ output. Weights $w_1=0.01$, $w_2=0.02$, $w_3=0.03$, $b_1=0.01$; $w_4=0.02$, $b_2=0.03$.

**Hidden layer 1**

$$z_1 = x_1 w_1 + x_2 w_2 + x_3 w_3 + b_1 = 95(0.01) + 4(0.02) + 4(0.03) + 0.01 = 1.16$$

$$o_1 = \sigma(z_1) = \frac{1}{1+e^{-1.16}} \approx 0.761$$

**Hidden layer 2** (its input is $o_1$)

$$z_2 = o_1 w_4 + b_2 = 0.761(0.02) + 0.03 \approx 0.0452, \qquad o_2 = \sigma(z_2) \approx 0.5113 \;\Rightarrow\; \hat y$$

**Takeaways**
- Every layer does the same two steps: a weighted sum $z=\sum_i w_i x_i + b$, then an activation $o=\phi(z)$. The output of one layer is the input of the next.
- The slide writes $z_1 = 1.151$; the exact sum is $1.16$. This barely changes the activation ($0.759$ vs $0.761$).
- Without an activation, stacking linear layers collapses into one linear layer, so the nonlinearity is what lets a multilayer network model curved decision boundaries (see [cheat sheet §2](./DL_CONCEPTS_CHEATSHEET.md#2-activation-functions)).

```mermaid
flowchart LR
    X["x = (95, 4, 4)"] --> H1["HL1: z1 = 1.16<br/>o1 = sigmoid = 0.761"]
    H1 --> H2["HL2: z2 = 0.0452<br/>o2 = sigmoid = 0.5113"]
    H2 --> Y["prediction ŷ"]
    Y -.-> B["backprop:<br/>update w4, w1..w3, biases"]
```

---

## 2. Loss functions and the sign of the gradient

**Source:** `Stats/5-8+Deep+LEarning.pdf`, loss-function and optimizer pages.

The slides list the loss by task: **regression** uses MSE $(y-\hat y)^2$, MAE or Huber loss; **classification** uses binary cross-entropy (two classes) or categorical cross-entropy (more than two). See [cheat sheet §3](./DL_CONCEPTS_CHEATSHEET.md#3-loss-functions).

The weight update is

$$w_{\text{new}} = w_{\text{old}} - \eta\,\frac{\partial L}{\partial w_{\text{old}}}$$

and the sign of the slope decides the direction:

| Position on the loss curve | Slope $\partial L/\partial w$ | Update | Result |
|---|---|---|---|
| Left of the minimum | negative | $w_{\text{new}} = w_{\text{old}} + \eta\,|\text{slope}|$ | $w$ increases, moves right |
| Right of the minimum | positive | $w_{\text{new}} = w_{\text{old}} - \eta\,\text{slope}$ | $w$ decreases, moves left |
| At the minimum | 0 | $w_{\text{new}} = w_{\text{old}}$ | no change |

**Learning rate.** The slides use $\eta = 0.001$ as a typical small value. Too large an $\eta$ overshoots the minimum and can make the loss bounce or diverge; too small an $\eta$ converges very slowly (compare the schedules in [cheat sheet §16](./DL_CONCEPTS_CHEATSHEET.md#16-learning-rate-schedules)).

---

## 3. Backpropagation: chain rule and summing over paths

**Source:** `Stats/5-8+Deep+LEarning.pdf`, chain-rule pages; `DL/3-4 backwardpropogation.pdf`.

For a weight $w_4$ between the last hidden neuron and the output, one path connects the loss to the weight:

$$\frac{\partial L}{\partial w_4} = \frac{\partial L}{\partial o_2}\cdot\frac{\partial o_2}{\partial w_4}$$

For an earlier weight $w_1$ the chain is longer:

$$\frac{\partial L}{\partial w_1} = \frac{\partial L}{\partial o_2}\cdot\frac{\partial o_2}{\partial o_1}\cdot\frac{\partial o_1}{\partial w_1}$$

**Several paths: add them.** The slides draw a network where a hidden neuron $o_{11}$ feeds two neurons $o_{21}$ and $o_{22}$ of the next layer, and both feed the output $o_{31}$. The gradient with respect to $w_1$ (the weight into $o_{11}$) then has one term per path:

$$\frac{\partial L}{\partial w_1} = \left[\frac{\partial L}{\partial o_{31}}\cdot\frac{\partial o_{31}}{\partial o_{21}}\cdot\frac{\partial o_{21}}{\partial o_{11}}\cdot\frac{\partial o_{11}}{\partial w_1}\right] + \left[\frac{\partial L}{\partial o_{31}}\cdot\frac{\partial o_{31}}{\partial o_{22}}\cdot\frac{\partial o_{22}}{\partial o_{11}}\cdot\frac{\partial o_{11}}{\partial w_1}\right]$$

This is why the vector form uses $W^{(l+1)\top}\delta^{(l+1)}$: the transpose sums the contributions arriving through every neuron that the unit feeds ([cheat sheet §4](./DL_CONCEPTS_CHEATSHEET.md#4-forward-pass-backpropagation-gradient-descent), [DL_MATH §6](./DL_MATH.md#6-backpropagation-for-a-2-layer-network)).

**Parameter counting** (from `DL/3-4 backwardpropogation.pdf`, a recurrent layer with a 3-element input and 3 hidden units): $3\times3 = 9$ recurrent/input weights plus biases. Counting parameters before training is a good sanity check on `model.summary()` ([DL_MATH §10](./DL_MATH.md#10-rnn-and-lstm-equations)).

---

## 4. Why sigmoid causes vanishing gradients

**Source:** `Stats/5-8+Deep+LEarning.pdf`, "Vanishing gradient problem and activation functions".

The sigmoid derivative is $\sigma'(z) = \sigma(z)\,(1-\sigma(z))$, and it is **at most 0.25** (at $z=0$), falling toward 0 for large $|z|$. Each layer that backprop passes through multiplies the gradient by $\sigma'(z)\cdot w$. The slides' illustration chains factors such as $0.25$, $0.25$ and $0.25$:

$$0.25 \times 0.25 \times 0.25 \approx 0.0156, \qquad 0.25^{10} \approx 9.5\times10^{-7}$$

so the early layers get almost no gradient and $w_{\text{new}} \approx w_{\text{old}}$. The slides' fixes: **tanh, ReLU, PReLU (parametric ReLU), Swish**, plus careful initialization and normalization ([cheat sheet §15](./DL_CONCEPTS_CHEATSHEET.md#15-weight-initialization-and-gradient-flow)).

---

## 5. Sequential data, and why an ANN struggles with it

**Source:** `DL/1-2 Simple RNN.pdf`.

| Data type | Typical model |
|---|---|
| Tabular rows | ANN |
| Images, video | CNN |
| Sequences: text, time series | RNN, LSTM, GRU, encoder-decoder, Transformers |

Sequence tasks named in the slides: chatbots and Q&A, language translation, text generation and sentence completion, auto-suggestion (search engines, Gmail), sales forecasting from dated records.

**Why not an ANN?** Take three sentences: "The food is good", "The food is bad", "The food is not good". The slides give two reasons:
1. **Word order carries meaning.** Feeding all word vectors at once (or summing them) loses the order, so "not good" can look like "good".
2. **Variable length.** Sentences have different numbers of words, while an ANN expects a fixed-size input.

An RNN reads one word per **time step** ($t=1,2,3,\dots$) and carries a hidden state forward, so order and length are handled naturally.

---

## 6. Backpropagation through time and vanishing gradients in RNNs

**Source:** `DL/3-4 backwardpropogation.pdf`, `DL/5-Problems With RNN.pdf`.

The same weights $w_i$ (input), $w_h$ (recurrent) and $w_o$ (output) are reused at every time step. Unrolled over time, the loss depends on $w_h$ through **every** time step, so the gradient is a **sum over time steps**:

$$\frac{\partial L}{\partial w_h} = \sum_{t} \frac{\partial L_t}{\partial w_h}$$

and each term is itself a chain that runs back through earlier hidden states. For a loss at $t=3$, the contribution that reaches the state at $t=1$ is

$$\frac{\partial L_3}{\partial h_3}\cdot\frac{\partial h_3}{\partial h_2}\cdot\frac{\partial h_2}{\partial h_1}\cdot\frac{\partial h_1}{\partial w_h}$$

Each factor $\partial h_k/\partial h_{k-1}$ contains the activation derivative times $w_h$. The slides multiply small values such as $0.25 \times 0.02 \times 0.01 \times 0.015 = 7.5\times10^{-7}$: over a long sentence (the slides use 50 words) the early words contribute essentially nothing to the update, so the RNN cannot learn **long-term dependencies**. Remedies listed: ReLU/Leaky ReLU, **LSTM**, **GRU**. See [DL_MATH §10](./DL_MATH.md#10-rnn-and-lstm-equations) and the measured gradient flow in [06_rnn_lstm_gru_pytorch.py](../concepts_code/06_rnn_lstm_gru_pytorch.py).

---

## 7. RNN input/output patterns and bidirectional RNNs

**Source:** `DL/Bidirection+RNN.pdf`.

| Pattern | Inputs → outputs | Example |
|---|---|---|
| One to one | 1 → 1 | a plain network on one input |
| One to many | 1 → many | image captioning (one image, a sentence) |
| Many to one | many → 1 | sentiment analysis of a review |
| Many to many | many → many | translation, sequence labelling (e.g. named-entity tags) |

**Bidirectional RNN.** A forward RNN reads left to right and a backward RNN reads right to left; their hidden states are combined (usually concatenated) at each position. The slides motivate it with a word whose meaning depends on later words, for example a place name or verb that is only clear from the rest of the sentence. Use it when the whole sequence is available (classification, tagging), not for generation, where future tokens are unknown.

---

## 8. LSTM gates with numbers, variants, and the GRU

**Source:** `DL/Complete+LSTM+And+GRU.pdf`.

The slides call the cell state $c_t$ the **long-term memory** and the hidden state $h_t$ the **short-term memory**. Equations are in [DL_MATH §10](./DL_MATH.md#10-rnn-and-lstm-equations); the slides add a numerical feel for the **forget gate**.

**Forget gate.** With previous memory $c_{t-1} = [6, 8, 9]$:

| Forget gate $f_t$ | $f_t \odot c_{t-1}$ | Meaning |
|---|---|---|
| $[0, 0, 0]$ | $[0, 0, 0]$ | all previous context removed |
| $[1, 1, 1]$ | $[6, 8, 9]$ | all previous context kept |
| $[0.5, 1, 0.5]$ | $[3, 8, 4.5]$ | partial forgetting, per element |

The gate values come from a sigmoid, so they lie in $(0,1)$, and the element-wise product lets the cell forget some features while keeping others.

**Input gate and candidate.** $i_t = \sigma(\cdot)$ decides how much of the candidate $\tilde c_t = \tanh(\cdot)$ is written; the new memory is $c_t = f_t\odot c_{t-1} + i_t\odot\tilde c_t$. **Output gate:** $h_t = o_t\odot\tanh(c_t)$.

**Running example in the slides:** a restaurant review that starts positive ("ordered a burger… looked tasty") and turns negative or back to positive later ("but this burger was made with whey protein…"). The gates must drop the old sentiment when the context changes, which a plain RNN struggles to do over many words.

**Variants**
- **Peephole connections** (Gers and Schmidhuber): the gates also look at the cell state, e.g. $f_t = \sigma(W_f[c_{t-1}, h_{t-1}, x_t] + b_f)$.
- **Coupled forget and input gates:** $c_t = f_t\odot c_{t-1} + (1-f_t)\odot\tilde c_t$. New information is written only where something was forgotten.

**GRU** (Cho et al.). Two gates, no separate cell state:

$$z_t = \sigma(W_z[h_{t-1}, x_t]),\quad r_t = \sigma(W_r[h_{t-1}, x_t]),\quad \tilde h_t = \tanh(W[r_t\odot h_{t-1}, x_t]),\quad h_t = (1-z_t)\odot h_{t-1} + z_t\odot\tilde h_t$$

$z_t$ is the **update gate** (how much of the new candidate to take) and $r_t$ the **reset gate** (how much of the past to ignore when forming the candidate). Fewer parameters than an LSTM ($3$ vs $4$ gate matrices), often similar accuracy.

---

## 9. Encoder-decoder models and attention

**Source:** `DL/EncoderDecoderSeq2SEq.pdf`, `DL/Attention+Mechanism.pdf`.

- **Encoder** reads the input sentence (e.g. English "Thank you") token by token and compresses it into one **context vector**, its final hidden state.
- **Decoder** starts from a start token `<SOS>`, receives the context vector, and generates the output (e.g. French "Merci") word by word, feeding each generated word back in, until `<EOS>`.
- Training uses **teacher forcing**: the decoder is fed the true previous target word rather than its own prediction. A dense layer with softmax over the target vocabulary gives each next-word distribution.
- **Problem:** one fixed-size context vector is a bottleneck for long sentences; translation quality (measured with **BLEU**) drops as sentences get longer.
- **Attention** (Bahdanau et al., "Neural Machine Translation by Jointly Learning to Align and Translate") gives every decoder step its **own** context vector $c_i = \sum_j \alpha_{ij} h_j$, a weighted sum of all encoder states. The alignment scores $e_{ij} = a(s_{i-1}, h_j)$ pass through a small feed-forward network and a softmax to become the weights $\alpha_{ij}$. See [cheat sheet §10](./DL_CONCEPTS_CHEATSHEET.md#10-seq2seq-and-attention) and [07_seq2seq_attention.py](../concepts_code/07_seq2seq_attention.py).

---

## 10. Self-attention worked example: "The cat sat"

**Source:** `DL/best+final+transformers.pdf`, self-attention pages.

Tokens "The", "cat", "sat" with 4-dimensional embeddings, and $W_Q = W_K = W_V = I$ for illustration, so $Q = K = V$ equals the embedding:

| Token | Embedding = Q = K = V |
|---|---|
| The | $[1, 0, 1, 0]$ |
| cat | $[0, 1, 0, 1]$ |
| sat | $[1, 1, 1, 1]$ |

**Step 1: scores** $q\cdot k$

| Query | vs The | vs cat | vs sat |
|---|---|---|---|
| The | 2 | 0 | 2 |
| cat | 0 | 2 | 2 |
| sat | 2 | 2 | 4 |

**Step 2: scale** by $\sqrt{d_k} = \sqrt{4} = 2$

| Query | scaled scores |
|---|---|
| The | $[1, 0, 1]$ |
| cat | $[0, 1, 1]$ |
| sat | $[1, 1, 2]$ |

**Step 3: softmax → attention weights**

| Query | The | cat | sat |
|---|---|---|---|
| The | 0.4223 | 0.1554 | 0.4223 |
| cat | 0.1554 | 0.4223 | 0.4223 |
| sat | 0.2119 | 0.2119 | 0.5761 |

**Step 4: weighted sum of values** → contextual vectors

| Token | Contextual vector |
|---|---|
| The | $[0.8446,\ 0.5777,\ 0.8446,\ 0.5777]$ |
| cat | $[0.5777,\ 0.8446,\ 0.5777,\ 0.8446]$ |
| sat | $[0.7881,\ 0.7881,\ 0.7881,\ 0.7881]$ |

For "The": $0.4223[1,0,1,0] + 0.1554[0,1,0,1] + 0.4223[1,1,1,1] = [0.8446, 0.5777, 0.8446, 0.5777]$. The slide's final vector $[1.2669, 0.9995, 1.2669, 0.9995]$ adds the "sat" term one extra time; see [§16](#16-corrections-to-the-handwritten-slides).

The slides summarize the steps as: make $Q, K, V$ → scores → scale → softmax → weighted sum of values. In matrix form, $\operatorname{softmax}(QK^\top/\sqrt{d_k})\,V$ ([DL_MATH §11](./DL_MATH.md#11-scaled-dot-product-attention)).

---

## 11. Why attention scores are scaled by the square root of d_k

**Source:** `DL/best+final+transformers.pdf`, scaling pages.

Toy query and keys: $q = [2, 3, 4, 1]$, $k_1 = [1, 0, 1, 0]$, $k_2 = [0, 1, 0, 1]$.

$$q\cdot k_1 = 2 + 4 = 6, \qquad q\cdot k_2 = 3 + 1 = 4$$

| | Scores | Softmax weights |
|---|---|---|
| Without scaling | $[6, 4]$ | $[0.8808, 0.1192]$ |
| Scaled by $\sqrt{d_k}=\sqrt{4}=2$ | $[3, 2]$ | $[0.7311, 0.2689]$ |

Softmax is shift-invariant, $\operatorname{softmax}([6,4]) = \operatorname{softmax}([2,0])$, so only the **gap** between scores matters, and dividing by 2 halves that gap. If $q$ and $k$ have independent components with variance 1, the dot product has variance $d_k$; dividing by $\sqrt{d_k}$ brings it back to about 1. Large scores push softmax into its flat tails, where gradients vanish, and put almost all weight on one token. Scaling keeps the weights balanced and training stable.

---

## 12. Sinusoidal positional encoding with numbers

**Source:** `DL/best+final+transformers.pdf`, positional-encoding pages.

Self-attention has no sense of order: "dog bites man" and "man bites dog" contain the same tokens. The slides therefore **add** a positional vector to each token embedding. With $d_{\text{model}} = 4$:

$$PE_{(pos,2i)} = \sin\!\Big(\frac{pos}{10000^{2i/d}}\Big),\qquad PE_{(pos,2i+1)} = \cos\!\Big(\frac{pos}{10000^{2i/d}}\Big)$$

| pos | PE |
|---|---|
| 0 | $[0,\ 1,\ 0,\ 1]$ |
| 1 | $[0.8415,\ 0.5403,\ 0.01,\ 0.99995]$ |
| 2 | $[0.9093,\ -0.4161,\ 0.02,\ 0.9998]$ |

Low dimensions oscillate quickly with position; high dimensions change slowly. The slides also mention **learned** positional embeddings, trained like word embeddings. See [DL_MATH §12](./DL_MATH.md#12-positional-encoding).

---

## 13. Layer normalization with numbers

**Source:** `DL/best+final+transformers.pdf`, normalization pages.

Each Transformer sub-layer is followed by **Add & Norm**: add the residual (skip) connection, then apply **layer normalization**. For one token vector $[2, 4, 6, 8]$:

$$\mu = \frac{2+4+6+8}{4} = 5,\qquad \sigma^2 = \frac{(-3)^2+(-1)^2+1^2+3^2}{4} = 5,\qquad \sigma \approx 2.236$$

$$\hat x = \frac{x-\mu}{\sqrt{\sigma^2+\epsilon}} \approx [-1.342,\ -0.447,\ 0.447,\ 1.342]$$

then $y = \gamma \odot \hat x + \beta$ with learned scale and shift. With $\gamma = [1,1,1,1]$ and $\beta = [0,0,0,0]$, $y = \hat x$. LayerNorm normalizes across the features of **one** token, unlike BatchNorm, which normalizes each feature across the batch ([cheat sheet §17](./DL_CONCEPTS_CHEATSHEET.md#17-normalization-layers-batchnorm-vs-layernorm)).

---

## 14. Padding and look-ahead masks

**Source:** `DL/best+final+transformers.pdf`, masking pages.

- **Padding mask:** sequences in a batch are padded to equal length. Padding positions get a large negative score ($-\infty$) before softmax, so their attention weight becomes 0 and they do not bias the result.
- **Look-ahead (causal) mask:** in the decoder, position $t$ may attend only to positions $\le t$, so generation stays autoregressive. Future positions are set to $-\infty$.
- **Combined mask:** keep a position only if both masks allow it (element-wise combination).

Example with the slide's 4 positions (the last is padding) and a look-ahead mask:

$$S = \begin{bmatrix} 0.3 & 1.1 & 2.1 & 0 \\ 0.4 & 1.9 & 3.1 & 0 \\ 1.1 & 3.1 & 5.0 & 0 \\ 0 & 0 & 0 & 0 \end{bmatrix} \;\xrightarrow{\text{mask}}\; \begin{bmatrix} 0.3 & -\infty & -\infty & -\infty \\ 0.4 & 1.9 & -\infty & -\infty \\ 1.1 & 3.1 & 5.0 & -\infty \\ \dots \end{bmatrix}$$

Row 1 keeps only its first score, row 2 the first two, row 3 the first three; the padding column is always blocked. After softmax, row 2 becomes $[0.182,\ 0.818,\ 0,\ 0]$.

---

## 15. Notebook patterns from the reference projects

**ANN churn classification** (`DL/annclassification/experiments.ipynb`)
1. Drop ID columns (`RowNumber`, `CustomerId`, `Surname`).
2. `LabelEncoder` for `Gender` (2 values), `OneHotEncoder` for `Geography` (3 values).
3. Split 80/20 with `random_state=42`; `StandardScaler` fitted on train only.
4. `Dense(64, relu) → Dense(32, relu) → Dense(1, sigmoid)`, `Adam(learning_rate=0.01)`, binary cross-entropy.
5. `EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)` and `TensorBoard` logging.
6. Save `model.h5` plus the encoders and scaler as pickles, so inference applies exactly the same transforms.

**Salary regression** (`salaryregression.ipynb`): same preprocessing, target `EstimatedSalary`, output `Dense(1)` with **no activation**, loss `mean_absolute_error`, metric `mae`.

**Hyperparameter tuning** (`hyperparametertuningann.ipynb`): `scikeras.wrappers.KerasClassifier` wraps a `create_model(neurons, layers)` function; `GridSearchCV` with `cv=3` over `neurons ∈ {16, 32, 64, 128}`, `layers ∈ {1, 2}`, `epochs ∈ {50, 100}`: 16 candidates × 3 folds = **48 fits**. Guidelines from the notebook: start simple, use grid or random search with cross-validation, keep hidden neurons roughly between the input and output sizes, start with 1–2 hidden layers. In current scikeras the argument is `model=`, not `build_fn=` (the notebook output warns about this).

**One-hot vs embedding** (`DL/simple_rnn_imdb/embedding.ipynb`): `one_hot(sentence, voc_size=10000)` hashes words to indices, `pad_sequences(..., maxlen=8, padding='pre')`, then `Embedding(10000, 10)` turns each index into a 10-dimensional vector. Hashing can collide (two words to one index), unlike a fitted tokenizer.

**IMDB sentiment** (`simplernn.ipynb`): `imdb.load_data(num_words=10000)`, `pad_sequences(maxlen=500)`, `Embedding(10000, 128) → SimpleRNN(128, relu) → Dense(1, sigmoid)`, `validation_split=0.2`, early stopping with patience 5. Inference adds 3 to word indices and maps unknown words to 2.

**Next-word prediction** (`DL/LSTM RNN/experiemnts.ipynb`): lowercase *Hamlet*; build n-gram prefixes **per line**; pre-pad to the longest prefix; $x$ = all but last token, $y$ = last token one-hot over the vocabulary; `Embedding(vocab, 100) → LSTM(150, return_sequences=True) → Dropout(0.2) → LSTM(100) → Dense(vocab, softmax)`, categorical cross-entropy. At prediction time, keep only the last `max_sequence_len - 1` tokens of a long prompt.

---

## 16. Corrections to the handwritten slides

| Where | Slide says | Correct value | Effect |
|---|---|---|---|
| Forward pass, HL1 | $z_1 = 1.151$ | $1.16$ | $o_1$ is $0.761$ instead of $0.759$ |
| Self-attention, "cat" weights | $\operatorname{softmax}([0,1,1]) = [0.1544, 0.4223, 0.4223]$ | $[0.1554, 0.4223, 0.4223]$ | rounding only |
| Self-attention, "sat" weights | writes $\operatorname{softmax}([2,2,4]) = [0.2115, 0.2115, 0.5762]$ | $[2,2,4]$ are the unscaled scores; the scaled scores are $[1,1,2]$, whose softmax is $[0.2119, 0.2119, 0.5761]$. Softmax of the unscaled $[2,2,4]$ is $[0.1065, 0.1065, 0.7870]$ | the printed weights are the scaled ones, only the input written next to softmax is unscaled |
| Self-attention, output for "The" | $[1.2669, 0.9995, 1.2669, 0.9995]$ | $[0.8446, 0.5777, 0.8446, 0.5777]$ | the slide adds the "sat" value term $0.4223[1,1,1,1]$ twice |

None of these change the conclusions of the slides; they are arithmetic slips. Script 17 prints both the slide values and the corrected values.

---

## 17. Interview questions

1. **Walk through one forward pass.** Weighted sum, activation, pass the output on; repeat per layer ([§1](#1-forward-propagation-through-a-2-hidden-layer-network)).
2. **Why does the gradient update subtract the slope?** A negative slope means the minimum is to the right, and subtracting a negative number increases $w$ ([§2](#2-loss-functions-and-the-sign-of-the-gradient)).
3. **Why are path contributions added in backprop?** A unit influences the loss through every neuron it feeds, and the multivariable chain rule sums over all paths ([§3](#3-backpropagation-chain-rule-and-summing-over-paths)).
4. **Why does sigmoid vanish?** Its derivative is at most 0.25, and the product over layers shrinks exponentially ([§4](#4-why-sigmoid-causes-vanishing-gradients)).
5. **Why can't an ANN handle text well?** It loses word order and needs fixed-size input ([§5](#5-sequential-data-and-why-an-ann-struggles-with-it)).
6. **What is BPTT?** Backprop on the unrolled RNN; the gradient for a shared weight sums contributions from all time steps, and long chains of small factors vanish ([§6](#6-backpropagation-through-time-and-vanishing-gradients-in-rnns)).
7. **When is a bidirectional RNN appropriate?** When the full sequence is known, such as tagging or classification; not for autoregressive generation ([§7](#7-rnn-inputoutput-patterns-and-bidirectional-rnns)).
8. **What do the LSTM gates do, numerically?** The forget gate scales the old memory element-wise (0 removes, 1 keeps); the input gate writes new candidate information; the output gate exposes part of the memory ([§8](#8-lstm-gates-with-numbers-variants-and-the-gru)).
9. **GRU vs LSTM?** GRU has update and reset gates and no separate cell state, so fewer parameters ([§8](#8-lstm-gates-with-numbers-variants-and-the-gru)).
10. **Why attention in seq2seq?** It removes the single-context-vector bottleneck by computing a new weighted context for each decoder step ([§9](#9-encoder-decoder-models-and-attention)).
11. **Compute self-attention by hand.** Scores, divide by $\sqrt{d_k}$, softmax, weighted sum of values ([§10](#10-self-attention-worked-example-the-cat-sat)).
12. **Why divide by $\sqrt{d_k}$?** Dot products grow in variance with $d_k$; without scaling softmax saturates and gradients shrink ([§11](#11-why-attention-scores-are-scaled-by-the-square-root-of-d_k)).
13. **Why add positional encodings?** Attention is permutation-invariant without them ([§12](#12-sinusoidal-positional-encoding-with-numbers)).
14. **Padding vs look-ahead mask?** Padding ignores filler tokens; look-ahead stops the decoder seeing future tokens ([§14](#14-padding-and-look-ahead-masks)).

---

<!-- footnav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · ← Prev: [Reference repo map](./REFERENCE_REPO_MAP.md) · Next: [Reference notebooks deep dive](./REFERENCE_NOTEBOOKS_DEEP_DIVE.md) →
<!-- /footnav -->
