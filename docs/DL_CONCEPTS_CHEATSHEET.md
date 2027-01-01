# Deep Learning Concepts Cheat Sheet

<!-- nav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · ← Prev: [Must-know concepts](./MUST_KNOW_CONCEPTS.md) · Next: [Math for DL](./DL_MATH.md) →
<!-- /nav -->

A compact, formula-first reference for the ideas this repository actually practices. Each section ends with a **Where to practice** pointer to a notebook or app already in the repo, and with the **gotchas** that cause most real bugs.

> **Where this fits:** the quick reference (idea → formula → gotcha). *Why* a formula holds: [DL_MATH](./DL_MATH.md) · self-test: [Must-know checklist](./MUST_KNOW_CONCEPTS.md) · chapter depth: [book notes](./pdf_notes/fundamentals_of_dl/README.md) · pictures: [Diagrams](./DL_DIAGRAMS.md) · practice: [Interview Q&A](./DL_INTERVIEW_QUESTIONS.md). Original course notes: [Most Important Concepts](../Krish_Naik_Bootcamp_DL/MOST_IMPORTANT_CONCEPTS.md) · [Reference-repo map](./REFERENCE_REPO_MAP.md).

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

**Part 2: concepts with runnable code** ([concepts_code/](../concepts_code/README.md))

15. [Weight initialization and gradient flow](#15-weight-initialization-and-gradient-flow)
16. [Learning-rate schedules](#16-learning-rate-schedules)
17. [Normalization layers: BatchNorm vs LayerNorm](#17-normalization-layers-batchnorm-vs-layernorm)
18. [Classic CNN architectures](#18-classic-cnn-architectures)
19. [Autoencoders and VAEs](#19-autoencoders-and-vaes)
20. [GANs](#20-gans)
21. [Evaluation metrics and class imbalance](#21-evaluation-metrics-and-class-imbalance)
22. [Word embeddings](#22-word-embeddings)
23. [Saving, loading and deployment basics](#23-saving-loading-and-deployment-basics)
24. [Practical training tricks (reference)](#24-practical-training-tricks-reference)

**Part 3: from *Fundamentals of Deep Learning*** ([notes](./pdf_notes/fundamentals_of_dl/README.md))

25. [The optimization landscape: saddles, conditioning and optimizers](#25-the-optimization-landscape-saddles-conditioning-and-optimizers)
26. [Interpretability methods](#26-interpretability-methods)
27. [Score-based generative models and Langevin dynamics](#27-score-based-generative-models-and-langevin-dynamics)
28. [Linear algebra, probability and information refresher](#28-linear-algebra-probability-and-information-refresher)

---

# Part 1: Core concepts (sections 1–14)

These map to the notebooks in this repo.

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

**Where to practice:** every notebook in the table in the [README](README_DETAILED.md#practice-notebooks). ReLU appears in the hidden layers of all the PyTorch models.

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

**Minibatch** training estimates the gradient on a small batch, which is cheaper and noisier than full-batch descent. The noise often helps escape poor regions.

The canonical PyTorch loop:

```python
model.train()
for X, y in loader:
    optimizer.zero_grad()      # 1. clear old gradients
    loss = loss_fn(model(X), y) # 2. forward + loss
    loss.backward()            # 3. backprop
    optimizer.step()           # 4. update weights
```

**Where to practice:** this exact loop is in the habitat, CNN, transfer-learning and BERT notebooks. See also [FOUNDATIONS_SUPPLEMENT.md](../Krish_Naik_Bootcamp_DL/FOUNDATIONS_SUPPLEMENT.md) for backprop intuition and minibatch theory. Backprop written by hand in NumPy, with gradient checking: [01_mlp_from_scratch_numpy.py](../concepts_code/01_mlp_from_scratch_numpy.py).

**Gotchas**
- Gradients **accumulate** in PyTorch. Forgetting `zero_grad()` silently corrupts training.
- Vanishing gradients: a product of many small $\phi'$ terms shrinks toward zero, so early layers (or early time steps) learn very slowly. ReLU, careful initialization, normalization and residual or gated connections (such as LSTM) all exist to fight this. Before these became standard, deep networks were often pretrained one layer at a time with stacked autoencoders or restricted Boltzmann machines. Faster hardware shortens training but does not fix the underlying problem.
- Exploding gradients: use gradient clipping, especially for RNNs.

**See also:** the reference course's forward-pass numbers (1.16 → 0.761 → 0.5113), the sign of the gradient, multi-path chain rule and sigmoid vanishing products: [Reference course worked examples §1–4](./REFERENCE_COURSE_WORKED_EXAMPLES.md#1-forward-propagation-through-a-2-hidden-layer-network).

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

**Where to practice:** [Training_Algorithms_Solutions_Clean.ipynb](../Model_Optimization_Training_Exercises/Training_Algorithms_Solutions_Clean.ipynb) compares SGD, SGD+Momentum and RMSProp on FashionMNIST, each from a fresh model. The CNN notebook uses Adam and the BERT notebook uses AdamW. Deeper notes: [BOOK_CONCEPTS_EXPANDED.md](../Krish_Naik_Bootcamp_DL/BOOK_CONCEPTS_EXPANDED.md). All five optimizers plus LR schedules side by side: [03_optimizers_and_lr_schedules.py](../concepts_code/03_optimizers_and_lr_schedules.py).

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
| Batch normalization | Normalize activations per minibatch, then scale and shift | Stabilizes and speeds training |

Batch norm for a feature over a batch with mean $\mu_B$ and variance $\sigma_B^2$, with learned $\gamma,\beta$:

$$\hat x=\frac{x-\mu_B}{\sqrt{\sigma_B^2+\epsilon}},\qquad y=\gamma\hat x+\beta$$

Dropout in PyTorch is "inverted": surviving activations are scaled by $1/(1-p)$ during training, so nothing changes at inference.

**Where to practice:** [Regularization_Solutions_Clean.ipynb](../Model_Optimization_Regularization_Exercise/Regularization_Solutions_Clean.ipynb) compares a base model, Dropout ($p=0.4$) and L2 weight decay ($10^{-4}$) on the churn data, and revisits L1 and manual batch norm. BatchNorm vs LayerNorm and train/eval behaviour: [04_batchnorm_layernorm_dropout.py](../concepts_code/04_batchnorm_layernorm_dropout.py).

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

$$n_{out}=\left\lfloor\frac{n+2p-k}{s}\right\rfloor+1$$

Pooling downsamples (max pooling keeps the strongest response). Early layers learn edges and textures, later layers learn parts and objects.

**Shapes in this repo's FashionMNIST CNN** (kernel 3, padding 1, pool 2): $28\times28\to$ conv $\to 28\times28\to$ pool $\to14\times14\to$ conv $\to$ pool $\to7\times7$, so the classifier input is $64\cdot7\cdot7=3136$.

**Transfer learning:** start from a network pretrained on a large dataset, replace the final layer, and train only that head (feature extraction) or also unfreeze deeper layers at a low learning rate (fine-tuning). The transfer-learning notebook loads ResNet18 with ImageNet weights, sets `requires_grad=False` on the backbone, swaps `model.fc` for a 102-class linear layer, and gives the optimizer only `model.fc.parameters()`.

**Where to practice:** [CNNs_Solutions_Clean.ipynb](../CNN_Exercise/CNNs_Solutions_Clean.ipynb), [Transfer_Learning_Solutions_Clean.ipynb](../CNN_Exercise/Transfer_Learning_Solutions_Clean.ipynb), and the worked study in [SelfStudy_IndustryCV_VisualSort](../SelfStudy_IndustryCV_VisualSort/README.md). Shape math and a residual block: [05_cnn_shapes_and_resnet_block.py](../concepts_code/05_cnn_shapes_and_resnet_block.py).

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

**Sequence learning tasks**

| Task | Goal | Example and typical neural approach |
|---|---|---|
| Recognition or labelling | Identify a sequence or label its elements | Speech recognition, named-entity recognition with a bidirectional RNN or Transformer encoder |
| Prediction (forecasting) | Predict the next or future elements from earlier ones | Next-word prediction, demand forecasting with an LSTM or Transformer |
| Generation | Produce a new sequence | Music or text generation with an autoregressive decoder |
| Sequential decision making | Choose actions over time, where each action can affect later inputs | Robot control or game playing with reinforcement or imitation learning |

A **sliding window** turns a sequence into ordinary supervised examples by using a fixed number of recent steps as input. A **recurrent** model instead carries information from earlier steps in its hidden state. Older sequence labellers such as hidden Markov models and conditional random fields (CRFs) model whole label sequences; a CRF can still sit on top of an LSTM or Transformer to score dependencies between neighbouring labels. The historical **graph transformer networks** used for handwriting recognition combined neural networks and graph transducers; they are different from today's attention-based Transformers.

**Where to practice:** the Streamlit apps in [Krish_Naik_Bootcamp_DL](../Krish_Naik_Bootcamp_DL/README.md#practical-dl-projects-streamlit-apps-included) (`simple_rnn_imdb`, `lstm_next_word`). The notebooks that train their models live in the reference repo; see the [reference-repo map](./REFERENCE_REPO_MAP.md). Course material: [DL_Takeaways_CH12.pdf](https://github.com/yash9614/lear_deepintodl/releases/download/assets-v1/DL_Takeaways_CH12.pdf). PyTorch RNN/LSTM/GRU with gradient-flow measurement: [06_rnn_lstm_gru_pytorch.py](../concepts_code/06_rnn_lstm_gru_pytorch.py); embeddings: [12_word_embeddings_skipgram.py](../concepts_code/12_word_embeddings_skipgram.py).

**Gotchas**
- Keras `pad_sequences` pads at the **front** by default (`padding='pre'`), which suits RNNs because the last time steps are real tokens.
- The Keras IMDB dataset reserves the first indices for special tokens, so decoding uses an offset of 3 (`index - 3`).
- Clip gradients for recurrent nets, and prefer LSTM or GRU over a plain RNN beyond short sequences.
- LSTMs and GRUs still earn their place on small time-series and streaming problems, but for large text tasks Transformers dominate.

**See also:** BPTT summed over time steps, RNN input/output patterns, the LSTM forget gate with numbers, LSTM variants and GRU gates: [Reference course worked examples §5–8](./REFERENCE_COURSE_WORKED_EXAMPLES.md#5-sequential-data-and-why-an-ann-struggles-with-it).

---

## 10. Seq2Seq and attention

An **encoder-decoder** model compresses the input sequence into a context vector and decodes the output from it. A single fixed vector is a bottleneck for long inputs.

**Attention** lets the decoder look back at all encoder states and weight them:

$$\alpha_{t,i}=\operatorname{softmax}_i\big(\operatorname{score}(s_t,h_i)\big),\qquad c_t=\sum_i\alpha_{t,i}h_i$$

Bahdanau (additive) and Luong (multiplicative) attention differ only in the score function. Scaled dot-product attention, below, is the Transformer's version.

**Code:** [07_seq2seq_attention.py](../concepts_code/07_seq2seq_attention.py) trains a GRU encoder-decoder with additive attention and prints the attention map.

**See also:** encoder-decoder with start/end tokens, the "The cat sat" self-attention walk-through, scaling by $\sqrt{d_k}$, positional encoding, LayerNorm and masks with numbers: [Reference course worked examples §9–14](./REFERENCE_COURSE_WORKED_EXAMPLES.md#9-encoder-decoder-models-and-attention).

---

## 11. Transformers and fine-tuning

**Scaled dot-product self-attention** over queries $Q$, keys $K$ and values $V$ (each a linear projection of the input):

$$\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

The $\sqrt{d_k}$ scaling keeps dot products from growing with dimension and saturating the softmax. **Multi-head** attention runs several attention heads in parallel on lower-dimensional projections and concatenates them. Since attention ignores order, **positional encodings** are added to the token embeddings.

A Transformer block is: multi-head attention, add and norm (residual), feed-forward network, add and norm. (This is the original *post-norm* layout; most modern models, and [script 08](../concepts_code/08_transformer_from_scratch.py), normalize *before* each sub-layer, see [§17](#17-normalization-layers-batchnorm-vs-layernorm).) Variants:

| Family | Example | Typical task |
|---|---|---|
| Encoder-only | BERT | Classification, tagging, embeddings |
| Decoder-only | GPT-2 | Text generation, next-token prediction |
| Encoder-decoder | T5, original Transformer | Translation, summarization |

**Fine-tuning recipe:** load pretrained weights, add or reuse a task head, use a **small learning rate** (about $10^{-5}$) with AdamW for a few epochs, and use the tokenizer's `attention_mask` so padding is ignored.

**Where to practice:** [Transformers_Solutions_Clean.ipynb](../Transformers_Exercise/Transformers_Solutions_Clean.ipynb) fine-tunes `bert-base-cased` with AdamW at $10^{-5}$ for COVID-tweet classification; [bert_spam_classification.ipynb](../Download%20files/bert_spam_classification.ipynb) freezes BERT and trains a small head for SMS spam; [gpt2_next_word_prediction.ipynb](../gpt2_next_word_prediction.ipynb) shows next-token prediction with GPT-2. Deep dive: [TRANSFORMERS_IN_DEPTH.md](../Krish_Naik_Bootcamp_DL/TRANSFORMERS_IN_DEPTH.md). From scratch (attention, masks, multi-head, positional encoding, encoder block): [08_transformer_from_scratch.py](../concepts_code/08_transformer_from_scratch.py).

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
| Backprop by hand, init, clipping | [01](../concepts_code/01_mlp_from_scratch_numpy.py), [02](../concepts_code/02_weight_init_and_gradient_flow.py) |
| Optimizers and LR schedules | [03_optimizers_and_lr_schedules.py](../concepts_code/03_optimizers_and_lr_schedules.py) |
| BatchNorm vs LayerNorm | [04_batchnorm_layernorm_dropout.py](../concepts_code/04_batchnorm_layernorm_dropout.py) |
| Conv math, ResNet block | [05_cnn_shapes_and_resnet_block.py](../concepts_code/05_cnn_shapes_and_resnet_block.py) |
| RNN/LSTM/GRU in PyTorch | [06_rnn_lstm_gru_pytorch.py](../concepts_code/06_rnn_lstm_gru_pytorch.py) |
| Seq2seq + attention | [07_seq2seq_attention.py](../concepts_code/07_seq2seq_attention.py) |
| Transformer from scratch | [08_transformer_from_scratch.py](../concepts_code/08_transformer_from_scratch.py) |
| Autoencoder, VAE | [09_autoencoder_and_vae.py](../concepts_code/09_autoencoder_and_vae.py) |
| GAN | [10_gan_1d.py](../concepts_code/10_gan_1d.py) |
| Metrics, early stopping | [11_metrics_and_overfitting.py](../concepts_code/11_metrics_and_overfitting.py) |
| Word embeddings | [12_word_embeddings_skipgram.py](../concepts_code/12_word_embeddings_skipgram.py) |
| Save, load, export | [13_save_load_and_deploy_basics.py](../concepts_code/13_save_load_and_deploy_basics.py) |


---

# Part 2: Concepts with runnable code

Each section below has a small CPU-friendly script in [concepts_code/](../concepts_code/README.md).

## 15. Weight initialization and gradient flow

The scale of the initial weights decides whether signals (forward) and gradients (backward) keep a stable size through depth. With $n_{in}$ inputs per unit:

| Scheme | Weight variance | Pairs with |
|---|---|---|
| Xavier / Glorot | $\mathrm{Var}(w)=\dfrac{2}{n_{in}+n_{out}}$ | tanh, sigmoid, linear |
| Kaiming / He | $\mathrm{Var}(w)=\dfrac{2}{n_{in}}$ | ReLU family (ReLU zeroes half the inputs, hence the factor 2) |

- **All-zero init** makes every unit in a layer identical (symmetry is never broken). Biases can be zero; weights cannot.
- **Too small:** activations and gradients shrink layer by layer (vanishing). **Too large:** they blow up, or saturating activations pin at $\pm1$.
- **Gradient clipping** rescales the gradient when its global norm exceeds a threshold: $g \leftarrow g\cdot\min\left(1,\dfrac{c}{\lVert g\rVert}\right)$. Call `clip_grad_norm_` between `backward()` and `step()`.
- PyTorch's `nn.Linear` default (Kaiming-uniform with $a=\sqrt5$) is fine for shallow nets; set init explicitly for deep custom stacks.

**Code:** [01_mlp_from_scratch_numpy.py](../concepts_code/01_mlp_from_scratch_numpy.py) (manual backprop and gradient checking), [02_weight_init_and_gradient_flow.py](../concepts_code/02_weight_init_and_gradient_flow.py) (per-layer gradient norms for each init and activation, clipping).

## 16. Learning-rate schedules

| Schedule | Shape | Typical use |
|---|---|---|
| StepLR | Multiply by $\gamma$ every $k$ epochs | Classic CNN training |
| Cosine annealing | $\eta_t=\eta_{min}+\tfrac12(\eta_{max}-\eta_{min})(1+\cos\frac{\pi t}{T})$ | Default modern choice |
| Linear warmup + cosine | Ramp up for the first few % of steps, then cosine | Transformers, large batches, fine-tuning |
| OneCycle | Up to a max LR, then down below the start | Fast training of CNNs/MLPs |
| ReduceLROnPlateau | Cut the LR when a monitored metric stalls | When you don't know the schedule in advance |

**Gotchas:** epoch-based schedulers step once per epoch, per-batch ones (OneCycle, warmup) step after every `optimizer.step()`. `ReduceLROnPlateau.step()` needs the validation metric. Warmup matters for Adam-family optimizers because their early variance estimates are noisy.

**Code:** [03_optimizers_and_lr_schedules.py](../concepts_code/03_optimizers_and_lr_schedules.py).

## 17. Normalization layers: BatchNorm vs LayerNorm

| | BatchNorm | LayerNorm |
|---|---|---|
| Normalizes over | The batch, per feature/channel | The features, per sample |
| Train vs eval | Different: batch stats in training, running averages in eval | Identical |
| Small batches | Noisy, breaks down at batch size 1-2 | Unaffected |
| Typical home | CNNs | Transformers, RNNs |

GroupNorm (channels split into groups, per sample) is the usual CNN choice when batches are tiny. In Transformers, **pre-norm** blocks ($x + f(\mathrm{LN}(x))$) train more stably than the original post-norm layout.

**Code:** [04_batchnorm_layernorm_dropout.py](../concepts_code/04_batchnorm_layernorm_dropout.py).

## 18. Classic CNN architectures

| Model | Year | Key idea |
|---|---|---|
| LeNet-5 | 1998 | Conv, pool, conv, pool, FC: the template |
| AlexNet | 2012 | Deeper, ReLU, Dropout, GPU training; started the deep learning wave on ImageNet |
| VGG-16/19 | 2014 | Only 3x3 convs stacked deep (two 3x3 = one 5x5 receptive field with fewer parameters) |
| GoogLeNet / Inception | 2014 | Parallel 1x1, 3x3, 5x5 branches; 1x1 convs to cut channels |
| ResNet | 2015 | Residual connections $y=F(x)+x$ make 50-150+ layers trainable |
| MobileNet | 2017 | Depthwise-separable convs for phones |
| EfficientNet | 2019 | Scale depth, width and resolution together |
| Vision Transformer (ViT) | 2020 | Split images into patches and use a Transformer encoder |

Useful building blocks: **1x1 convolution** (mixes channels, changes channel count cheaply), **global average pooling** (replaces large FC layers and accepts any input size), and the **receptive field**, which grows by $(k-1)\times$(product of earlier strides) per layer.

**Code:** [05_cnn_shapes_and_resnet_block.py](../concepts_code/05_cnn_shapes_and_resnet_block.py) (shape formula checked against `nn.Conv2d`, parameter counts, receptive field, a ResNet BasicBlock with a 1x1 projection shortcut).

## 19. Autoencoders and VAEs

- **Autoencoder:** encoder $\to$ low-dimensional bottleneck $z$ $\to$ decoder, trained to reconstruct the input. Uses: compression, denoising, anomaly detection (high reconstruction error = unusual), pretraining.
- **Denoising AE:** corrupt the input, reconstruct the clean version, so the model learns structure rather than identity.
- **VAE:** the encoder outputs a distribution $q(z\mid x)=\mathcal N(\mu,\sigma^2)$. Sample with the **reparameterization trick** $z=\mu+\sigma\odot\epsilon,\ \epsilon\sim\mathcal N(0,I)$ so gradients reach $\mu,\sigma$. Minimize the negative ELBO:

$$\mathcal L = \underbrace{\mathbb E_{q}\big[-\log p(x\mid z)\big]}_{\text{reconstruction}} + \underbrace{\mathrm{KL}\big(q(z\mid x)\,\|\,\mathcal N(0,I)\big)}_{=\,-\frac12\sum(1+\log\sigma^2-\mu^2-\sigma^2)}$$

The KL term keeps the latent space smooth, so decoding random $z\sim\mathcal N(0,I)$ produces realistic samples. A plain AE has no such guarantee.

**Code:** [09_autoencoder_and_vae.py](../concepts_code/09_autoencoder_and_vae.py). Theory: [GENERATIVE_AND_INTERPRETABILITY.md](../Krish_Naik_Bootcamp_DL/GENERATIVE_AND_INTERPRETABILITY.md).

## 20. GANs

A generator $G(z)$ tries to fool a discriminator $D(x)$ that separates real from fake:

$$\min_G\max_D\ \mathbb E_{x}\big[\log D(x)\big]+\mathbb E_{z}\big[\log(1-D(G(z)))\big]$$

- Train alternately: a D step on real (label 1) and **detached** fakes (label 0), then a G step.
- Use the **non-saturating** generator loss (maximize $\log D(G(z))$, i.e. label fakes as real); the original $\log(1-D(G(z)))$ gives tiny gradients early on.
- Failure modes: **mode collapse** (G produces only a few kinds of output), oscillation, D winning too fast. Common fixes: Adam with $\beta_1=0.5$, label smoothing, spectral norm, WGAN-GP.
- Diffusion models have overtaken GANs for most image generation, but GANs remain fast at sampling.

**Code:** [10_gan_1d.py](../concepts_code/10_gan_1d.py).

## 21. Evaluation metrics and class imbalance

| Metric | Formula | Use when |
|---|---|---|
| Precision | $\dfrac{TP}{TP+FP}$ | False alarms are costly (spam filter) |
| Recall | $\dfrac{TP}{TP+FN}$ | Misses are costly (fraud, disease, churn) |
| F1 | $\dfrac{2PR}{P+R}$ | You need one number balancing both |
| ROC-AUC | P(score of a random positive > random negative) | Ranking quality, threshold-free |
| PR-AUC / average precision | Area under precision-recall curve | Rare positives (more informative than ROC-AUC there) |
| MAE / RMSE / $R^2$ | | Regression; RMSE punishes large errors more |

- On imbalanced data accuracy misleads: predicting "negative" always can score 95%.
- Fixes: class weights (`BCEWithLogitsLoss(pos_weight=neg/pos)`, `CrossEntropyLoss(weight=...)`), resampling, focal loss, and **tuning the decision threshold on the validation set** (never the test set).

**Code:** [11_metrics_and_overfitting.py](../concepts_code/11_metrics_and_overfitting.py) (metrics from scratch, threshold tuning, `pos_weight`, learning curves, an `EarlyStopping` class that restores the best weights).

## 22. Word embeddings

- **One-hot** vectors are huge and orthogonal: every pair of words has similarity 0.
- **word2vec** (skip-gram or CBOW) learns dense vectors by predicting context words; negative sampling replaces the full softmax with a few "noise" words. **GloVe** factorizes co-occurrence counts. Both give one static vector per word.
- **Contextual embeddings** (ELMo, BERT) give a different vector for each occurrence ("bank" of a river vs a bank account).
- In PyTorch, `nn.Embedding(V, d)` is a trainable lookup table; `nn.Embedding.from_pretrained(weights, freeze=True)` loads GloVe/word2vec. Similarity is measured with cosine similarity.

**Code:** [12_word_embeddings_skipgram.py](../concepts_code/12_word_embeddings_skipgram.py).

## 23. Saving, loading and deployment basics

- Save the **state_dict** (`torch.save(model.state_dict(), path)`), not the pickled model object, which breaks when code moves.
- For resuming, checkpoint **model + optimizer + scheduler + epoch**.
- Load with `map_location="cpu"` when the model was trained on GPU.
- Serve with `model.eval()` and `torch.inference_mode()`; apply exactly the training preprocessing (scaler, encoders, tokenizer), stored next to the weights.
- Export for Python-free serving with `torch.export` (current), TorchScript (older), or ONNX (`torch.onnx.export`) for ONNX Runtime/TensorRT.
- Wrap `predict()` in FastAPI/Flask/Streamlit; validate inputs, pin versions, log predictions and monitor drift.

**Code:** [13_save_load_and_deploy_basics.py](../concepts_code/13_save_load_and_deploy_basics.py).

## 24. Practical training tricks (reference)

| Trick | What it does | PyTorch |
|---|---|---|
| Mixed precision | float16/bfloat16 math for speed and memory | `torch.autocast` + `torch.amp.GradScaler` |
| Gradient accumulation | Simulate a bigger batch: call `step()` every $k$ batches, divide loss by $k$ | manual loop |
| Label smoothing | Targets like 0.9/0.1 instead of 1/0; reduces over-confidence | `CrossEntropyLoss(label_smoothing=0.1)` |
| Overfit one batch first | If the model can't drive one batch to ~0 loss, the code has a bug | debugging habit |
| LR range test | Increase LR exponentially for a few hundred steps; pick a value just below where loss explodes | manual loop |
| Seeds and determinism | Reproducible experiments | `torch.manual_seed`, `cudnn.deterministic=True` |


---

# Part 3: From *Fundamentals of Deep Learning*

Sections 25–28, from Buduma, Buduma and Papa (O'Reilly, 2nd ed.). Chapter notes: [pdf_notes/fundamentals_of_dl/](./pdf_notes/fundamentals_of_dl/README.md).

## 25. The optimization landscape: saddles, conditioning and optimizers

- **Local minima are rarely the problem.** Many are equivalent copies (neuron permutations, ReLU rescaling) and most others generalize about as well as the global one. The straight line from a random init to a trained solution usually shows no loss barrier.
- **Saddle points and flat regions** dominate in high dimensions: a critical point is a minimum only if curvature is positive along every direction. They slow SGD but seldom trap it.
- **Ill-conditioning:** the Hessian has a huge $\lambda_{\max}/\lambda_{\min}$, so the gradient is a poor direction and steps zig-zag; the stable LR is below $2/\lambda_{\max}$.
- **Momentum** $v\leftarrow\beta v+g,\ \theta\leftarrow\theta-\eta v$ (PyTorch form; the book writes $v\leftarrow mv-\varepsilon g,\ \theta\leftarrow\theta+v$, see [DL_MATH notation](./DL_MATH.md#notation-used-in-this-repo)) averages out oscillation. **AdaGrad** sums squared gradients (LR can die early), **RMSProp** uses an EWMA, **Adam** = momentum + RMSProp + bias correction.
- **Second-order methods** (Newton, conjugate gradient, L-BFGS) are costly and saddle-prone; rarely used for deep nets.
- **Takeaway:** make the *architecture* easier to optimize (ResNet, BatchNorm, attention) rather than hunting for a magic optimizer.

**Gotchas:** with momentum use a smaller LR; Adam's default LR $10^{-3}$ still needs tuning. **Where to practice:** [14_loss_landscape_and_momentum.py](../concepts_code/14_loss_landscape_and_momentum.py), [03_optimizers_and_lr_schedules.py](../concepts_code/03_optimizers_and_lr_schedules.py). **Math:** [DL_MATH §16](./DL_MATH.md#16-curvature-the-hessian-and-why-plain-gradient-descent-struggles). **Diagram:** [35](./DL_DIAGRAMS.md#35-why-training-is-hard-and-what-fixes-it).

## 26. Interpretability methods

| Method | Scope | How | Caveat |
|---|---|---|---|
| Decision tree / forest importance | global | information gain (entropy drop) at splits | deep trees and big forests are only inspectable |
| Linear model coefficients | global | read the weights | scale features; correlated features share credit |
| Permutation importance | global | shuffle a feature, measure the accuracy drop | correlated features hide each other: permute them as a group |
| Partial dependence (PDP) | global, 1-2 features | fix the feature, average predictions over the rest | assumes independence; evaluates unrealistic "franken-samples" |
| Extractive rationalization | per example | model selects a short input span that justifies its prediction | needs a model designed for it |
| LIME, SHAP | per example | local surrogate; Shapley values (not detailed here) | see [GENERATIVE_AND_INTERPRETABILITY.md](../Krish_Naik_Bootcamp_DL/GENERATIVE_AND_INTERPRETABILITY.md) |

**Where to practice:** [15_interpretability_permutation_and_pdp.py](../concepts_code/15_interpretability_permutation_and_pdp.py). **Diagram:** [41](./DL_DIAGRAMS.md#41-choosing-an-interpretability-method).

## 27. Score-based generative models and Langevin dynamics

- Model the **score** $\nabla_x\log p(x)$ instead of $p(x)$: the intractable partition function disappears.
- **Langevin dynamics:** $x\leftarrow x+\eta\,s(x)+\sqrt{2\eta}\,\epsilon$ draws samples from $p$ using only the score; the noise term keeps it from collapsing to one mode.
- **Training:** score matching, in practice **denoising score matching**: add Gaussian noise $\sigma$ to data and regress $s_\theta(x')$ onto $-(x'-x)/\sigma^2$. This is the denoising autoencoder objective in disguise and the root of diffusion models.
- Compare with GANs (implicit, adversarial) and VAEs (explicit latent, ELBO): [diagram 40](./DL_DIAGRAMS.md#40-three-families-of-generative-models).

**Gotchas:** Langevin chains rarely cross low-density gaps between modes, so mode weights come out wrong; use several noise levels. **Where to practice:** [16_score_matching_and_langevin.py](../concepts_code/16_score_matching_and_langevin.py). **Math:** [DL_MATH §20](./DL_MATH.md#20-score-functions-langevin-dynamics-and-denoising-score-matching).

## 28. Linear algebra, probability and information refresher

- **Matrix product:** $(AB)_{ij}=\sum_kA_{ik}B_{kj}$; shapes $(m,k)(k,n)\to(m,n)$; not commutative; "division" = inverse (square, full rank only).
- **Spaces:** column space = reachable outputs; null space = discarded inputs; $\mathrm{rank}+\dim N=n_{in}$. **Eigenvectors:** $A\mathbf v=c\mathbf v$; symmetric matrices have real eigenvalues. **PCA** = top eigenvectors of the covariance.
- **Probability:** conditional $P(A|B)=P(A,B)/P(B)$; Bayes: posterior ∝ likelihood × prior; $\mathrm{Var}(X)=\mathbb E[X^2]-\mathbb E[X]^2$ and variances of independent variables add.
- **Information:** $H(p)=-\sum p\log p$; $H(p,q)=H(p)+\mathrm{KL}(p\Vert q)$; minimizing cross-entropy = minimizing KL = maximum likelihood.

**Where to practice:** numpy, [11_metrics_and_overfitting.py](../concepts_code/11_metrics_and_overfitting.py). **Math:** [DL_MATH §17, §19](./DL_MATH.md#17-information-theory-and-bayes-in-one-page).

---

<!-- footnav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · ← Prev: [Must-know concepts](./MUST_KNOW_CONCEPTS.md) · Next: [Math for DL](./DL_MATH.md) →
<!-- /footnav -->
