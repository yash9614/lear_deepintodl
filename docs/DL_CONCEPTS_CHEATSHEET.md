# Deep Learning Concepts Cheat Sheet

A compact, formula-first reference for the ideas this repository actually practices. Each section ends with a **Where to practice** pointer to a notebook or app already in the repo, and with the **gotchas** that cause most real bugs.

> Companion docs: [Diagrams](./DL_DIAGRAMS.md) · [Reference-repo map](./REFERENCE_REPO_MAP.md) · [Most Important Concepts](../Krish_Naik_Bootcamp_DL/MOST_IMPORTANT_CONCEPTS.md) · [Interview Questions](../Krish_Naik_Bootcamp_DL/INTERVIEW_QUESTIONS.md)

## Contents

1. [Neuron, layer, network](#1-neuron-layer-network)
2. [Activation functions](#2-activation-functions)
3. [Loss functions](#3-loss-functions)
4. [Forward pass, backprop, gradient descent](#4-forward-pass-backpropagation-gradient-descent)
5. [Optimizers](#5-optimizers)
6. [Regularization and normalization](#6-regularization-and-normalization)
7. [Hyperparameter tuning](#7-hyperparameter-tuning)
8. [Convolutional networks and transfer learning](#8-convolutional-networks-and-transfer-learning)
9. [Embeddings and sequence models (RNN, LSTM, GRU)](#9-embeddings-and-sequence-models-rnn-lstm-gru)
10. [Seq2Seq and attention](#10-seq2seq-and-attention)
11. [Transformers and fine-tuning](#11-transformers-and-fine-tuning)
12. [Data preparation for neural nets](#12-data-preparation-for-neural-nets)
13. [Reading training curves](#13-reading-training-curves)
14. [Concept to notebook map](#14-concept-to-notebook-map)

---

## 1. Neuron, layer, network

A neuron computes a weighted sum of its inputs, adds a bias, and passes the result through a non-linear activation $\phi$:

$$z = \mathbf{w}^\top \mathbf{x} + b, \qquad a = \phi(z)$$

A layer stacks many neurons: $\mathbf{a}^{(l)} = \phi\left(W^{(l)} \mathbf{a}^{(l-1)} + \mathbf{b}^{(l)}\right)$. A network is a chain of layers. Without a non-linearity, any stack of linear layers collapses into one linear layer, so depth would add nothing.

**Parameter count** of a dense layer with $n_{in}$ inputs and $n_{out}$ outputs: $n_{in}\cdot n_{out} + n_{out}$. For example `nn.Linear(4, 8)` has $4\cdot 8 + 8 = 40$ parameters.

**Where to practice:** [Neural_Networks_PyTorch_Solutions_Clean.ipynb](../NeuralNetworks_PyTorch_Exercise/Neural_Networks_PyTorch_Solutions_Clean.ipynb) builds a small `nn.Sequential` network (Linear, ReLU, Linear, Sigmoid) for a binary "threat" classifier.

**Gotchas**
- Hidden width and depth are hyperparameters, not laws. Start small and grow only if the model underfits.
- Output size is set by the task: 1 for binary or regression, $K$ for $K$ classes.

---

## 2. Activation functions

| Activation | Formula | Typical use | Watch out for |
|---|---|---|---|
| Sigmoid | $\sigma(z)=\dfrac{1}{1+e^{-z}}$ | Binary output probability | Saturates for large $\lvert z\rvert$, so gradients vanish. Avoid in deep hidden stacks. |
| Tanh | $\tanh(z)$ | Inside RNN/LSTM cells | Also saturates, but is zero-centered. |
| ReLU | $\max(0,z)$ | Default hidden activation | "Dead" units when $z<0$ always. |
| Softmax | $\dfrac{e^{z_i}}{\sum_j e^{z_j}}$ | Multi-class output | Use it inside the loss, not in the model (see below). |

**Where to practice:** every notebook in the table in the [README](../README.md#practice-notebooks). ReLU appears in the hidden layers of all the PyTorch models.

**Gotchas**
- Softmax outputs sum to 1 across classes. Sigmoid outputs are independent per unit.
- A regression output layer has **no** activation (the reference repo's salary-regression network ends in a plain `Dense(1)`).

---

## 3. Loss functions

| Task | Loss | Formula | PyTorch | Keras (reference repo) |
|---|---|---|---|---|
| Binary classification | Binary cross-entropy | $-\big[y\log\hat y+(1-y)\log(1-\hat y)\big]$ | `BCELoss` (after Sigmoid) or `BCEWithLogitsLoss` (on logits) | `binary_crossentropy` |
| Multi-class | Categorical cross-entropy | $-\sum_k y_k\log\hat y_k$ | `CrossEntropyLoss` (on logits) | `categorical_crossentropy` |
| Regression | MSE / MAE | $\tfrac1n\sum(y-\hat y)^2$ / $\tfrac1n\sum\lvert y-\hat y\rvert$ | `MSELoss`, `L1Loss` | `mean_squared_error`, `mean_absolute_error` |

Cross-entropy is the negative log-likelihood of the correct class, so it punishes confident wrong answers heavily.

**Where to practice:** the habitat notebook uses `BCELoss`; the CNN notebook uses `LogSoftmax` + `NLLLoss`; transfer learning and BERT use `CrossEntropyLoss`.

**Gotchas**
- `CrossEntropyLoss` = `LogSoftmax` + `NLLLoss`. Feeding it softmax probabilities applies softmax twice and hurts training. The [colab_solutions README](../colab_solutions/README.md) calls this out too.
- `BCEWithLogitsLoss` is more numerically stable than `Sigmoid` + `BCELoss`.
- Class labels for `CrossEntropyLoss` are integer indices (`torch.long`), not one-hot vectors.

---

## 4. Forward pass, backpropagation, gradient descent

**Forward pass:** compute predictions layer by layer, then the loss $L$.

**Backpropagation** applies the chain rule from the loss back to every weight. With error signal $\delta^{(l)} = \partial L/\partial z^{(l)}$:

$$\delta^{(L)} = \nabla_{\mathbf{a}} L \odot \phi'(z^{(L)}), \qquad \delta^{(l)} = \big(W^{(l+1)\top}\delta^{(l+1)}\big)\odot\phi'(z^{(l)})$$

$$\frac{\partial L}{\partial W^{(l)}} = \delta^{(l)}\,\mathbf{a}^{(l-1)\top}, \qquad \frac{\partial L}{\partial \mathbf{b}^{(l)}} = \delta^{(l)}$$

**Gradient descent** moves each parameter against its gradient with learning rate $\eta$:

$$\theta \leftarrow \theta - \eta\,\nabla_\theta L$$

**Mini-batch** training estimates the gradient on a small batch, which is cheaper and noisier than full-batch descent. The noise often helps escape poor regions.

The canonical PyTorch loop:

```python
model.train()
for X, y in loader:
    optimizer.zero_grad()      # 1. clear old gradients
    loss = loss_fn(model(X), y) # 2. forward + loss
    loss.backward()            # 3. backprop
    optimizer.step()           # 4. update weights
```

**Where to practice:** this exact loop is in the habitat, CNN, transfer-learning and BERT notebooks. See also [FOUNDATIONS_SUPPLEMENT.md](../Krish_Naik_Bootcamp_DL/FOUNDATIONS_SUPPLEMENT.md) for backprop intuition and mini-batch theory.

**Gotchas**
- Gradients **accumulate** in PyTorch. Forgetting `zero_grad()` silently corrupts training.
- Vanishing gradients: a product of many small $\phi'$ terms shrinks toward zero. ReLU, careful initialization, normalization and residual or gated connections all exist to fight this.
- Exploding gradients: use gradient clipping, especially for RNNs.

---

## 5. Optimizers

| Optimizer | Update idea | When to use |
|---|---|---|
| SGD | $\theta\leftarrow\theta-\eta g$ | Simple baseline; strong with tuning on vision tasks |
| SGD + Momentum | $v\leftarrow\beta v+g,\ \theta\leftarrow\theta-\eta v$ | Smooths noisy gradients and speeds up along consistent directions |
| RMSProp | Divide the step by a running RMS of gradients | Adapts per-parameter step sizes |
| Adam | Momentum on $g$ plus RMS scaling, with bias correction | Default starting point |
| AdamW | Adam with **decoupled** weight decay | Transformers and fine-tuning |

Adam in short, with $g_t=\nabla L$, moments $m_t=\beta_1 m_{t-1}+(1-\beta_1)g_t$ and $v_t=\beta_2 v_{t-1}+(1-\beta_2)g_t^2$:

$$\theta_{t}=\theta_{t-1}-\eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}$$

**Where to practice:** [Training_Algorithms_Solutions_Clean.ipynb](../Model_Optimization_Training_Exercises/Training_Algorithms_Solutions_Clean.ipynb) compares SGD, SGD+Momentum and RMSProp on FashionMNIST, each from a fresh model. The CNN notebook uses Adam and the BERT notebook uses AdamW. Deeper notes: [BOOK_CONCEPTS_EXPANDED.md](../Krish_Naik_Bootcamp_DL/BOOK_CONCEPTS_EXPANDED.md).

**Gotchas**
- The learning rate is the most sensitive hyperparameter. Sweep it on a log scale first.
- Compare optimizers on a **fresh** model each time, with the same seed and data split.
- Typical starting points: Adam $\approx 10^{-3}$ for training from scratch, $\approx 10^{-5}$ to $10^{-4}$ for fine-tuning pretrained models.

---

## 6. Regularization and normalization

Overfitting means low training loss with rising validation loss. Remedies, roughly by return on effort:

| Technique | Idea | Notes |
|---|---|---|
| More or augmented data | Show the model more variety | Highest return for images |
| Early stopping | Stop when validation loss stops improving | Keep the best weights (`restore_best_weights=True` in Keras) |
| Dropout | Randomly zero activations with probability $p$ | Typical $p\in[0.2,0.5]$. Off in `eval()` mode |
| L2 / weight decay | Penalize large weights: $L+\tfrac{\lambda}{2}\lVert W\rVert_2^2$ | Shrinks weights toward 0 |
| L1 | Penalize $\lambda\lVert W\rVert_1$ | Encourages sparse weights |
| Batch normalization | Normalize activations per mini-batch, then scale and shift | Stabilizes and speeds training |

Batch norm for a feature over a batch with mean $\mu_B$ and variance $\sigma_B^2$, with learned $\gamma,\beta$:

$$\hat x=\frac{x-\mu_B}{\sqrt{\sigma_B^2+\epsilon}},\qquad y=\gamma\hat x+\beta$$

Dropout in PyTorch is "inverted": surviving activations are scaled by $1/(1-p)$ during training, so nothing changes at inference.

**Where to practice:** [Regularization_Solutions_Clean.ipynb](../Model_Optimization_Regularization_Exercise/Regularization_Solutions_Clean.ipynb) compares a base model, Dropout ($p=0.4$) and L2 weight decay ($10^{-4}$) on the churn data, and revisits L1 and manual batch norm.

**Gotchas**
- Call `model.eval()` and `torch.no_grad()` for validation and inference. Otherwise Dropout stays active and BatchNorm uses batch statistics.
- For plain SGD, L2 penalty and weight decay are equivalent. For Adam they are **not**, which is why AdamW exists.
- Too much weight decay can stop the model from learning at all.

---

## 7. Hyperparameter tuning

| Method | How | Trade-off |
|---|---|---|
| Grid search | Try every combination | Simple but cost explodes with more hyperparameters |
| Random search | Sample combinations at random | Usually finds good regions faster than a grid |
| Bayesian / Optuna | Use past trials to pick the next one | Most sample-efficient; supports log-scale ranges and pruning |

Tune, in order: **learning rate**, then batch size, then width and depth, then regularization strength.

**Where to practice:** [Hyperparameter_Tuning_Solutions_Clean.ipynb](../Model_Optimization_HyperparameterTuning_Exercise/Hyperparameter_Tuning_Solutions_Clean.ipynb) runs grid search, random search and Optuna on FashionMNIST. The reference repo's `hyperparametertuningann.ipynb` does a grid search over neurons, layers and epochs with scikit-learn's `GridSearchCV` and a Keras wrapper.

**Gotchas**
- Tune against a **validation** set, never the test set.
- Search the learning rate on a log scale (`suggest_float(..., log=True)`).

---

## 8. Convolutional networks and transfer learning

A convolution slides a small kernel over the input, sharing weights across positions. Output size along one dimension, for input $n$, kernel $k$, padding $p$, stride $s$:

$$n_{out}=\left\lfloor\frac{n+2p-k}{s}+1\right\rfloor$$

Pooling downsamples (max pooling keeps the strongest response). Early layers learn edges and textures, later layers learn parts and objects.

**Shapes in this repo's FashionMNIST CNN** (kernel 3, padding 1, pool 2): $28\times28\to$ conv $\to 28\times28\to$ pool $\to14\times14\to$ conv $\to$ pool $\to7\times7$, so the classifier input is $64\cdot7\cdot7=3136$.

**Transfer learning:** start from a network pretrained on a large dataset, replace the final layer, and train only that head (feature extraction) or also unfreeze deeper layers at a low learning rate (fine-tuning). The transfer-learning notebook loads ResNet18 with ImageNet weights, sets `requires_grad=False` on the backbone, swaps `model.fc` for a 102-class linear layer, and gives the optimizer only `model.fc.parameters()`.

**Where to practice:** [CNNs_Solutions_Clean.ipynb](../CNN_Exercise/CNNs_Solutions_Clean.ipynb), [Transfer_Learning_Solutions_Clean.ipynb](../CNN_Exercise/Transfer_Learning_Solutions_Clean.ipynb), and the worked study in [SelfStudy_IndustryCV_VisualSort](../SelfStudy_IndustryCV_VisualSort/README.md).

**Gotchas**
- Use the **same input size and normalization** the backbone was trained with (ImageNet mean and std, about 224 px).
- Unfreezing everything with a large learning rate can wipe out useful pretrained features.
- Augmentation (flips, crops, small rotations) goes on the training set only.

---

## 9. Embeddings and sequence models (RNN, LSTM, GRU)

**Embedding:** a trainable lookup table mapping each token id to a dense vector (shape $V\times d$). It replaces sparse one-hot vectors and lets similar words learn nearby vectors.

**Simple RNN** reuses the same weights at each time step and carries a hidden state:

$$h_t=\tanh(W_{xh}x_t+W_{hh}h_{t-1}+b)$$

Backpropagation through time multiplies many $W_{hh}$ and $\phi'$ terms, so long-range gradients vanish (or explode).

**LSTM** adds a cell state $c_t$ and three gates that decide what to forget, write and expose:

$$f_t=\sigma(W_f[h_{t-1},x_t]+b_f),\quad i_t=\sigma(W_i[h_{t-1},x_t]+b_i),\quad o_t=\sigma(W_o[h_{t-1},x_t]+b_o)$$

$$\tilde c_t=\tanh(W_c[h_{t-1},x_t]+b_c),\quad c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t,\quad h_t=o_t\odot\tanh(c_t)$$

**GRU** merges these into two gates (update and reset) and has no separate cell state, so it is lighter and often performs similarly. **Bidirectional** RNNs read the sequence forwards and backwards and concatenate the states.

Common text pipeline: tokenize, map to ids, **pad** to a fixed length, embed, recurrent layer, dense output.

**Where to practice:** the Streamlit apps in [Krish_Naik_Bootcamp_DL](../Krish_Naik_Bootcamp_DL/README.md#practical-dl-projects-streamlit-apps-included) (`simple_rnn_imdb`, `lstm_next_word`). The notebooks that train their models live in the reference repo; see the [reference-repo map](./REFERENCE_REPO_MAP.md). Course material: [DL_Takeaways_CH12.pdf](../DL_Takeaways_CH12.pdf).

**Gotchas**
- Keras `pad_sequences` pads at the **front** by default (`padding='pre'`), which suits RNNs because the last time steps are real tokens.
- The Keras IMDB dataset reserves the first indices for special tokens, so decoding uses an offset of 3 (`index - 3`).
- Clip gradients for recurrent nets, and prefer LSTM or GRU over a plain RNN beyond short sequences.
- LSTMs and GRUs still earn their place on small time-series and streaming problems, but for large text tasks Transformers dominate.

---

## 10. Seq2Seq and attention

An **encoder-decoder** model compresses the input sequence into a context vector and decodes the output from it. A single fixed vector is a bottleneck for long inputs.

**Attention** lets the decoder look back at all encoder states and weight them:

$$\alpha_{t,i}=\operatorname{softmax}_i\big(\operatorname{score}(s_t,h_i)\big),\qquad c_t=\sum_i\alpha_{t,i}h_i$$

Bahdanau (additive) and Luong (multiplicative) attention differ only in the score function. Scaled dot-product attention, below, is the Transformer's version.

---

## 11. Transformers and fine-tuning

**Scaled dot-product self-attention** over queries $Q$, keys $K$ and values $V$ (each a linear projection of the input):

$$\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

The $\sqrt{d_k}$ scaling keeps dot products from growing with dimension and saturating the softmax. **Multi-head** attention runs several attention heads in parallel on lower-dimensional projections and concatenates them. Since attention ignores order, **positional encodings** are added to the token embeddings.

A Transformer block is: multi-head attention, add and norm (residual), feed-forward network, add and norm. Variants:

| Family | Example | Typical task |
|---|---|---|
| Encoder-only | BERT | Classification, tagging, embeddings |
| Decoder-only | GPT-2 | Text generation, next-token prediction |
| Encoder-decoder | T5, original Transformer | Translation, summarization |

**Fine-tuning recipe:** load pretrained weights, add or reuse a task head, use a **small learning rate** (about $10^{-5}$) with AdamW for a few epochs, and use the tokenizer's `attention_mask` so padding is ignored.

**Where to practice:** [Transformers_Solutions_Clean.ipynb](../Transformers_Exercise/Transformers_Solutions_Clean.ipynb) fine-tunes `bert-base-cased` with AdamW at $10^{-5}$ for COVID-tweet classification; [bert_spam_classification.ipynb](../Download%20files/bert_spam_classification.ipynb) freezes BERT and trains a small head for SMS spam; [gpt2_next_word_prediction.ipynb](../gpt2_next_word_prediction.ipynb) shows next-token prediction with GPT-2. Deep dive: [TRANSFORMERS_IN_DEPTH.md](../Krish_Naik_Bootcamp_DL/TRANSFORMERS_IN_DEPTH.md).

**Gotchas**
- Attention cost grows as $O(n^2)$ in sequence length.
- Truncate or pad to a fixed `max_length` and pass the attention mask.
- Freezing the encoder (as in the spam notebook) is cheap and a good baseline. Unfreeze later with a lower learning rate if you need more accuracy.

---

## 12. Data preparation for neural nets

- **Scale numeric features** (standardization or min-max). Fit the scaler on the **training split only**, then apply it to validation and test.
- **Encode categoricals:** label-encode binary columns, one-hot encode multi-category columns.
- **Persist preprocessors** (scaler, encoders, tokenizer) next to the model. Inference must apply the exact same transforms as training. This is why the churn app needs `scaler.pkl` and the encoder pickles, and the next-word app needs `tokenizer.pickle`.
- **Split before any tuning**; keep a final test set untouched.
- Check **class imbalance**: accuracy can look high while recall on the rare class is poor. Look at the confusion matrix, precision and recall.

---

## 13. Reading training curves

| What you see | Likely cause | Try |
|---|---|---|
| Train and validation loss both high and flat | Underfitting or learning rate too low | Larger model, higher learning rate, train longer |
| Train loss falls, validation loss rises | Overfitting | Dropout, weight decay, augmentation, early stopping, more data |
| Loss jumps or becomes NaN | Learning rate too high, exploding gradients, bad inputs | Lower the learning rate, clip gradients, check scaling |
| Loss barely moves from the first epoch | Dead activations, bad init, forgot to update | Check `zero_grad` / `step`, activations, learning rate |
| Validation noisier than train | Small validation set | More validation data, smooth the curve |

Always plot **train and validation loss together**.

---

## 14. Concept to notebook map

| Concept | Notebook or file in this repo |
|---|---|
| Neurons, loss, training loop | [Neural_Networks_PyTorch_Solutions_Clean.ipynb](../NeuralNetworks_PyTorch_Exercise/Neural_Networks_PyTorch_Solutions_Clean.ipynb) |
| Optimizers | [Training_Algorithms_Solutions_Clean.ipynb](../Model_Optimization_Training_Exercises/Training_Algorithms_Solutions_Clean.ipynb) |
| Dropout, L2, BatchNorm | [Regularization_Solutions_Clean.ipynb](../Model_Optimization_Regularization_Exercise/Regularization_Solutions_Clean.ipynb) |
| Hyperparameter search | [Hyperparameter_Tuning_Solutions_Clean.ipynb](../Model_Optimization_HyperparameterTuning_Exercise/Hyperparameter_Tuning_Solutions_Clean.ipynb) |
| CNN, augmentation | [CNNs_Solutions_Clean.ipynb](../CNN_Exercise/CNNs_Solutions_Clean.ipynb) |
| Transfer learning | [Transfer_Learning_Solutions_Clean.ipynb](../CNN_Exercise/Transfer_Learning_Solutions_Clean.ipynb) |
| Transformers, BERT | [Transformers_Solutions_Clean.ipynb](../Transformers_Exercise/Transformers_Solutions_Clean.ipynb) |
| Tabular ANN app | [ann_churn/](../Krish_Naik_Bootcamp_DL/ann_churn) |
| RNN sentiment app | [simple_rnn_imdb/](../Krish_Naik_Bootcamp_DL/simple_rnn_imdb) |
| LSTM text app | [lstm_next_word/](../Krish_Naik_Bootcamp_DL/lstm_next_word) |

*Last updated: 2026-12-14*
