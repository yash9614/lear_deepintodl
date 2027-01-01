# Deep Learning Interview Questions: Answers

<!-- nav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · ← Prev: [Diagrams](./DL_DIAGRAMS.md) · Next: [Resources](./RESOURCES.md) →
<!-- /nav -->

This file has four parts:

- **Part A** answers every question in [Krish_Naik_Bootcamp_DL/INTERVIEW_QUESTIONS.md](../Krish_Naik_Bootcamp_DL/INTERVIEW_QUESTIONS.md). That file lists 73 questions across 9 sections, and none of them had written answers. Numbering matches the original file, so you can study the two side by side.
- **Part B** adds 60 new questions with answers for topics the original list didn't cover (initialization, LR schedules, normalization, architectures, generative models, metrics, deployment, debugging). They are grouped by topic and ordered basic → advanced.
- **Part C** adds 40 questions on math and derivations, coding (implement attention, LoRA, a KV-cache decoding loop), debugging scenarios, and recent topics (LoRA/PEFT, QLoRA, RAG, quantization, mixed precision, KV cache, FlashAttention, MoE). The derivations behind the math answers are in [DL_MATH.md](./DL_MATH.md).
- **Part D** adds 30 questions drawn from *Fundamentals of Deep Learning* (2nd ed.): linear algebra and probability basics, backprop and regularization, the optimization landscape (saddles, Hessian, momentum), CNN/normalization/residual ideas, autoencoders and word2vec, RNN gradients and beam search, GANs, score-based models and interpretability.
- **Section D6** adds questions 214–237 from a 2020 interview Q&A compilation (Deep Learning section and the deep-learning questions in Miscellaneous), with outdated 2020 claims corrected.

Answers are short on purpose: say them out loud in about 30 to 60 seconds, then go deeper if the interviewer asks. Code to back many answers is in [concepts_code/](../concepts_code/README.md).

## Contents

- [Part A: answers to the existing question bank](#part-a-answers-to-the-existing-question-bank)
  - [A1. Neural Networks and PyTorch Basics](#a1-neural-networks-and-pytorch-basics-ch7)
  - [A2. Optimizers](#a2-optimizers-ch8)
  - [A3. Regularization](#a3-regularization-ch9)
  - [A4. Hyperparameter Tuning](#a4-hyperparameter-tuning-ch10)
  - [A5. CNNs](#a5-convolutional-neural-networks-ch11)
  - [A6. Sequence Models](#a6-sequence-models-rnn-lstm-gru-ch12)
  - [A7. Transformers and Attention](#a7-transformers-and-attention-ch13)
  - [A8. Broader ML](#a8-broader-ml-concepts)
  - [A9. Fundamentals of Deep Learning extras](#a9-additional-concepts-from-fundamentals-of-deep-learning)
- [Part B: new questions for the gaps](#part-b-new-questions-for-the-gaps)
- [Part C: math, coding, scenarios and recent topics](#part-c-math-coding-scenarios-and-recent-topics)
  - [C1. Math and derivations](#c1-math-and-derivations)
  - [C2. Coding](#c2-coding)
  - [C3. Scenarios and debugging](#c3-scenarios-and-debugging)
  - [C4. Recent topics](#c4-recent-topics)
- [Part D: from Fundamentals of Deep Learning](#part-d-from-fundamentals-of-deep-learning)
  - [D1. Fundamentals and PyTorch practice](#d1-fundamentals-and-pytorch-practice)
  - [D2. Optimization landscape](#d2-optimization-landscape)
  - [D3. CNNs, representations and sequences](#d3-cnns-representations-and-sequences)
  - [D4. Generative models and interpretability](#d4-generative-models-and-interpretability)
  - [D5. Reference notebooks and book depth](#d5-reference-notebooks-and-book-depth)
  - [D6. From a 2020 interview Q&A compilation](#d6-from-a-2020-interview-qa-compilation)
  - [D7. Diffusion training, LoRA/PEFT and experiment tracking](#d7-diffusion-training-lorapeft-and-experiment-tracking)

---

# Part A: answers to the existing question bank

## A1. Neural Networks and PyTorch Basics (CH7)

**1. Why is Binary Cross Entropy preferred over MSE for binary classification?**
BCE is the negative log-likelihood of a Bernoulli output, so it matches the probabilistic model. With a sigmoid output, BCE's gradient with respect to the logit is simply $\hat y - y$, which stays large when the model is confidently wrong. MSE through a sigmoid multiplies by $\sigma'(z)$, which is close to 0 when saturated, so learning stalls exactly when the error is largest. MSE on probabilities is also non-convex in the weights for logistic models.

**2. What is the role of `nn.Module` and how does `forward` work?**
`nn.Module` is the base class for layers and models. It registers sub-modules and parameters (so `model.parameters()`, `.to(device)`, `state_dict()`, `train()/eval()` work recursively). You define the computation in `forward(x)` and call `model(x)`, which runs `__call__` (hooks plus `forward`). Autograd records the operations, so you never write the backward pass.

**3. Dataset vs DataLoader?**
A `Dataset` says how to get one sample: `__len__` and `__getitem__(i)`. A `DataLoader` wraps it to produce minibatches, with shuffling, collation, parallel workers (`num_workers`), pinned memory and sampling.

**4. Categorical vs Binary Cross Entropy?**
BCE handles one output per label with a sigmoid (binary or multi-label). Categorical CE handles one label out of $K$ mutually exclusive classes with a softmax: $-\log \hat p_{\text{true class}}$. In PyTorch: `BCEWithLogitsLoss` takes one logit per label and float targets; `CrossEntropyLoss` takes $K$ logits and an integer class index.

**5. Why shuffle every epoch?**
So minibatches are not correlated with file order (e.g. all of one class together), which would bias gradients and make training oscillate. Fresh shuffles give each epoch different batch compositions, so the stochastic gradient is closer to an unbiased estimate. Don't shuffle the validation or test loaders; it is unnecessary.

**6. Implement 128 → 64 → 64 → 1 with `nn.Sequential`.**
```python
model = nn.Sequential(
    nn.Linear(128, 64), nn.ReLU(),
    nn.Linear(64, 64), nn.ReLU(),
    nn.Linear(64, 1),            # logit; pair with BCEWithLogitsLoss
)
```
Add `nn.Sigmoid()` only if you use `BCELoss`. The repo's habitat notebook does that.

**7. Why `model.train()` and `model.eval()`?**
They switch layers whose behaviour differs between training and inference: Dropout (active vs identity) and BatchNorm (batch statistics and updating running stats vs fixed running stats). They don't turn off gradients; use `torch.no_grad()` or `torch.inference_mode()` for that.

## A2. Optimizers (CH8)

**1. SGD with Momentum vs RMSProp vs Adam?**
Momentum keeps a running average of past gradients ($v \leftarrow \beta v + g$) and steps along it, which smooths noise and speeds up consistent directions. RMSProp keeps a running average of squared gradients and divides the step by its square root, giving each parameter its own step size. Adam combines both (first and second moment estimates) and adds bias correction for the early steps.

**2. Why does Adam often converge faster than plain SGD?**
Per-parameter scaling means rarely updated or low-gradient parameters still move, and steep directions don't overshoot. Momentum smooths the path. So Adam needs less learning-rate tuning and makes quick early progress. Well-tuned SGD with momentum can still generalize as well or better on some vision tasks.

**3. Role of the momentum coefficient β?**
It sets how much history is kept; the effective window is about $1/(1-\beta)$ steps (β = 0.9 ≈ last 10 gradients). Higher β gives smoother, faster movement along consistent directions but more overshoot and slower reaction when the gradient changes direction.

**4. When prefer RMSProp over Adam?**
Historically for RNNs and some reinforcement-learning setups (e.g. the original DQN), or when momentum makes training unstable in non-stationary objectives. In practice, Adam/AdamW is the default and RMSProp is a reasonable alternative to try.

**5. How do adaptive optimizers help with sparse gradients?**
Parameters that rarely get gradient (e.g. embeddings of rare words) have a small accumulated squared gradient, so their effective learning rate stays large when a gradient does arrive. AdaGrad was designed for this; Adam inherits it.

**6. What is AdamW and why for Transformers?**
Adam with weight decay applied directly to the weights ($\theta \leftarrow \theta - \eta\lambda\theta$), decoupled from the gradient. In plain Adam, an L2 term is added to the gradient and then divided by the adaptive denominator, so parameters with large gradients get less regularization than intended. AdamW regularizes uniformly and gives better generalization, which is why BERT/GPT recipes use it.

**7. Batch vs Mini-batch vs Stochastic GD?**
Batch GD uses the whole dataset per step: exact gradient, slow, memory heavy. SGD uses one sample: very noisy, cheap steps. Minibatch (typically 32 to 512) is the practical middle: vectorized on GPUs, with noise that helps escape sharp minima.

**8. Challenges for plain gradient descent in deep networks?**
Flat regions and saddle points (tiny gradients), ill-conditioning (steep in some directions, flat in others, so one learning rate both oscillates and crawls), vanishing/exploding gradients through depth, and noisy gradient estimates. Momentum, adaptive methods, normalization, residual connections and good initialization address these.

**9. Why is the learning rate the most sensitive hyperparameter?**
It directly scales every update. Too high diverges or bounces around; too low barely moves or gets stuck. Its good range spans orders of magnitude and interacts with batch size, optimizer and schedule. Tune it first, on a log scale.

## A3. Regularization (CH9)

**1. How does Dropout prevent overfitting? Typical rate?**
During training it zeros each activation with probability $p$, so units can't rely on specific partners (no co-adaptation). It acts like training an ensemble of thinned networks that share weights. Typical $p$ = 0.1–0.3 for large models and Transformers, 0.2–0.5 for dense layers in small nets. It is off in `eval()` mode, and PyTorch scales survivors by $1/(1-p)$ during training.

**2. L1 vs L2; when is L1 preferred?**
L2 adds $\lambda\sum w^2$: shrinks all weights smoothly toward 0. L1 adds $\lambda\sum|w|$: its constant-size gradient pushes small weights exactly to 0, giving sparse models. Prefer L1 when you want feature selection or a compact model; L2 is the default for neural nets.

**3. What is BatchNorm and how does it help?**
It normalizes each feature over the minibatch to zero mean and unit variance, then applies a learned scale $\gamma$ and shift $\beta$. It keeps activation scales stable, permits higher learning rates, reduces sensitivity to initialization, and adds slight regularizing noise. At inference it uses running averages of the statistics.

**4. Early stopping and patience?**
Monitor validation loss each epoch, keep the best weights, and stop if it hasn't improved for `patience` epochs (e.g. 5–10). Patience tolerates noisy plateaus. Always restore the best checkpoint, not the last one.

**5. How do BatchNorm and Dropout complement each other?**
BatchNorm stabilizes optimization; Dropout fights overfitting. Used carelessly together they can conflict: dropout changes activation variance between train and eval, which shifts BatchNorm's statistics ("variance shift"). Common practice: BatchNorm in conv blocks, dropout only near the classifier head, or after the last BatchNorm.

**6. Compute the L1 term and its gradient manually in PyTorch?**
```python
l1 = sum(p.abs().sum() for p in model.parameters())
loss = criterion(out, y) + lam * l1
loss.backward()           # autograd adds lam * sign(w) to each grad
```
Manually, the subgradient is $\lambda\,\mathrm{sign}(w)$ (0 at $w=0$).

**7. Why `train()` vs `eval()` with Dropout/BatchNorm?**
Leaving `train()` on during evaluation makes predictions random (dropout) and dependent on the batch (BatchNorm), and it corrupts BatchNorm's running stats. Forgetting to switch back to `train()` disables regularization during training.

**8. Why is data augmentation especially important for CNNs?**
Convolutions are translation-equivariant but not invariant to rotation, scale, colour or viewpoint. Augmentation (flips, crops, colour jitter, small rotations) teaches those invariances and effectively enlarges a small dataset. It's often the single highest-return regularizer for vision.

## A4. Hyperparameter Tuning (CH10)

**1. GridSearchCV vs RandomizedSearchCV?**
Grid tries every combination of listed values: exhaustive, but cost grows exponentially and it wastes trials on unimportant parameters. Random samples combinations from distributions: for the same budget it tries more distinct values of the parameters that matter, and usually finds good regions faster.

**2. What is Optuna and how does it improve on grid/random?**
A hyperparameter optimization framework with define-by-run search spaces. Its default sampler (TPE) uses past trial results to propose promising values, and pruners stop bad trials early. Result: fewer full training runs for the same quality.

**3. Bayesian optimization for tuning?**
Fit a cheap surrogate model (Gaussian process or TPE) of "hyperparameters → validation score", then choose the next trial by maximizing an acquisition function that balances exploring uncertain regions and exploiting good ones. Update the surrogate and repeat.

**4. Pruning in Optuna?**
Trials report intermediate scores (e.g. per epoch) with `trial.report`; a pruner (e.g. median pruner) stops a trial whose curve is worse than others at the same step (`trial.should_prune()`). This saves the budget for promising configurations.

**5. Most sensitive hyperparameters?**
Learning rate first, then batch size (interacts with LR), optimizer and schedule, weight decay/dropout, then architecture width/depth. Number of epochs is best handled with early stopping.

**6. Use Optuna to tune a FashionMNIST classifier?**
```python
def objective(trial):
    lr = trial.suggest_float("lr", 1e-4, 1e-1, log=True)
    p = trial.suggest_float("dropout", 0.0, 0.5)
    n = trial.suggest_int("layers", 1, 3)
    model = build(n, p); acc = 0
    for epoch in range(5):
        acc = train_one_epoch_and_eval(model, lr)
        trial.report(acc, epoch)
        if trial.should_prune(): raise optuna.TrialPruned()
    return acc
study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=30)
```
Evaluate on a validation split, then retrain the best configuration and test once.

## A5. Convolutional Neural Networks (CH11)

**1. What is a kernel/filter and how does it extract features?**
A small learned weight tensor (e.g. 3×3×C) slid across the input. At each position it computes a dot product with the patch, producing a feature map that is high where the patch matches its pattern (edge, texture, part). The same weights are reused everywhere (weight sharing), giving few parameters and translation equivariance.

**2. Role of pooling; Max vs Average?**
Pooling downsamples feature maps, cutting compute and growing the receptive field, and adds a little translation invariance. Max pooling keeps the strongest activation (detects "is the feature present"); average pooling smooths. Global average pooling at the end replaces big fully-connected layers.

**3. Why do CNNs struggle with scale and rotation?**
Convolution is equivariant only to translation. A rotated or rescaled object produces different activation patterns, and pooling gives only small local invariance. Fixes: augmentation, multi-scale features (feature pyramids), or specialised equivariant architectures.

**4. Hierarchical feature learning?**
Early layers detect edges and colour blobs, middle layers combine them into textures and parts, deeper layers into objects. Each layer builds on the previous one with a larger receptive field. This is also why pretrained early layers transfer well across tasks.

**5. How does the receptive field grow with depth?**
Each layer adds $(k-1)$ times the product of the strides before it. Three stacked 3×3 stride-1 convs see 7×7; strides and pooling make it grow much faster. See [05_cnn_shapes_and_resnet_block.py](../concepts_code/05_cnn_shapes_and_resnet_block.py).

**6. Typical CNN block?**
Conv (often without bias) → BatchNorm → ReLU, repeated, then downsample with pooling or a stride-2 conv. Modern blocks add a residual connection.

**7. Transfer learning: when and why freeze the backbone?**
Start from a model pretrained on a large dataset (ImageNet) because its features are general. Freeze the backbone and train a new head when you have little data or a similar domain: fast, little overfitting. Unfreeze the top blocks (or all) at a lower LR when you have more data or the domain is different (e.g. medical images).

**8. Why do residual connections help very deep networks?**
A block learns $F(x)$ and outputs $F(x)+x$. The identity path lets gradients flow directly to earlier layers, avoiding vanishing gradients, and makes it easy for a block to approximate identity when extra depth isn't useful. This fixed the "deeper is worse" degradation problem.

**9. Why do fully-connected networks struggle with raw images?**
Flattening throws away spatial structure, there is no weight sharing (a 224×224×3 input into 1000 units is about 150M weights), and a pattern learned in one location doesn't transfer to another. This means huge parameter counts, heavy overfitting and poor sample efficiency.

**10. What is Group Normalization and when is it useful?**
It splits channels into groups and normalizes within each group per sample, independent of batch size. Useful when batches are tiny (detection, segmentation, 3-D medical, high-resolution images), where BatchNorm's statistics are too noisy.

## A6. Sequence Models: RNN, LSTM, GRU (CH12)

**1. Types of RNN architectures?**
One-to-one (plain classifier), one-to-many (image captioning, music generation), many-to-one (sentiment classification: the repo's IMDB model), many-to-many aligned (POS tagging, per-frame labels), and many-to-many unaligned / encoder-decoder (translation).

**2. Vanishing gradients and how LSTM solves it?**
Backprop through time multiplies by the recurrent Jacobian at every step; if its norm is below 1 the gradient shrinks exponentially, so early inputs can't influence learning. The LSTM's cell state is updated additively ($c_t = f_t\odot c_{t-1} + i_t\odot\tilde c_t$), so with the forget gate near 1 the gradient flows almost unchanged over many steps. [06_rnn_lstm_gru_pytorch.py](../concepts_code/06_rnn_lstm_gru_pytorch.py) measures this.

**3. The three LSTM gates?**
Forget gate $f_t$: how much of the old cell state to keep. Input gate $i_t$: how much of the new candidate $\tilde c_t$ to write. Output gate $o_t$: how much of $\tanh(c_t)$ to expose as the hidden state $h_t$. All are sigmoids of $[h_{t-1}, x_t]$.

**4. GRU vs LSTM; when GRU?**
GRU merges the forget and input gates into an update gate, adds a reset gate, and has no separate cell state: about 25% fewer parameters and faster. Accuracy is usually similar. Choose GRU for smaller data or tighter compute; LSTM when very long memory matters or as the safe default.

**5. Why have Transformers largely replaced LSTMs in NLP?**
Attention connects any two positions in one step (no long gradient path), processes all tokens in parallel (fast on GPUs, unlike sequential RNNs), and scales very well with data and parameters, enabling large pretraining. LSTMs remain useful for small streaming or time-series problems.

## A7. Transformers and Attention (CH13)

**1. Self-attention with Q, K, V?**
Each token is projected into a query (what it is looking for), a key (what it offers) and a value (its content). The attention weights are $\mathrm{softmax}(QK^\top/\sqrt{d_k})$, and each output is the weighted sum of values. Every token builds a context-aware representation from all others.

**2. Multi-head attention and why it helps?**
Run $h$ attention operations in parallel on lower-dimensional projections ($d_k = d/h$), concatenate and project. Different heads can specialise (syntax, coreference, position) at about the same cost as one full-width head.

**3. Encoder vs Decoder?**
The encoder uses bidirectional self-attention to build representations of the input. The decoder uses masked (causal) self-attention over what it has generated, plus, in encoder-decoder models, cross-attention to the encoder outputs. Encoder-only: BERT. Decoder-only: GPT. Both: T5, the original Transformer.

**4. Masked self-attention in the decoder?**
A causal mask sets the scores for future positions to $-\infty$ before the softmax, so position $t$ only sees tokens $\le t$. This prevents peeking at the target during training and matches step-by-step generation at inference.

**5. CLM vs MLM?**
Causal LM (GPT): predict the next token from the left context; natural for generation. Masked LM (BERT): mask about 15% of tokens and predict them from both sides; gives strong bidirectional representations for understanding tasks but isn't a direct generator.

**6. How do positional encodings work?**
Attention is order-agnostic, so position information is added to the token embeddings. The original Transformer uses fixed sinusoids at different frequencies ($\sin(pos/10000^{2i/d})$, $\cos(\cdot)$); BERT/GPT-2 learn a position embedding table; modern LLMs often use rotary (RoPE) or ALiBi, which encode relative positions inside attention.

**7. Why do Transformers capture long-range dependencies better than RNNs?**
The path between any two tokens has length 1 (one attention step) instead of $n$ recurrent steps, so information and gradients don't decay with distance. The cost is $O(n^2)$ attention in sequence length.

**8. Fine-tune BERT for classification in PyTorch?**
Tokenize with `AutoTokenizer` (padding, truncation, `max_length`), load `BertForSequenceClassification.from_pretrained(..., num_labels=K)`, train a few epochs with `AdamW` at LR 2e-5 to 5e-5 (the repo uses 1e-5), often with linear warmup and decay, and feed `input_ids` and `attention_mask`. Evaluate with `model.eval()` and `no_grad`. See [Transformers_Solutions_Clean.ipynb](../Transformers_Exercise/Transformers_Solutions_Clean.ipynb).

**9. Role of `input_ids` and `attention_mask`?**
`input_ids` are the token indices from the tokenizer's vocabulary (including special tokens like [CLS] and [SEP]). `attention_mask` is 1 for real tokens and 0 for padding, so attention ignores the pad positions and batching sequences of different lengths doesn't change results.

**10. Scaled dot-product vs Bahdanau attention?**
Bahdanau (additive) scores with a small feed-forward network, $v^\top\tanh(W_s s + W_h h)$, applied to RNN states. Scaled dot-product uses $q\cdot k/\sqrt{d_k}$: just matrix multiplies, much faster on GPUs. The $\sqrt{d_k}$ keeps the scores from growing with dimension and saturating the softmax.

**11. Why a very low learning rate when fine-tuning Transformers?**
The pretrained weights already encode useful knowledge; large updates destroy it (catastrophic forgetting) and can make training diverge, especially with a randomly initialised head. Small LRs (1e-5 to 5e-5), warmup, and few epochs adapt gently.

## A8. Broader ML Concepts

**1. Bias-variance tradeoff and overfitting?**
Expected error = bias² + variance + irreducible noise. High bias (too simple) underfits: both train and validation error are high. High variance (too flexible for the data) overfits: low train error, high validation error. Regularization, more data and ensembling reduce variance; larger models and better features reduce bias.

**2. Bagging vs Boosting?**
Bagging trains models independently on bootstrap samples and averages them (Random Forest): reduces variance and parallelizes. Boosting trains models sequentially, each correcting the previous errors (AdaBoost, gradient boosting, XGBoost): reduces bias and is usually more accurate, but more sensitive to noise and needs tuning.

**3. How does XGBoost handle missing values and regularization?**
At each split it learns a default direction for missing values (whichever side reduces the loss more). Regularization: L1/L2 penalties on leaf weights (`alpha`, `lambda`), minimum split gain (`gamma`), max depth, min child weight, shrinkage (learning rate) and row/column subsampling.

**4. Isolation Forest vs DBSCAN for anomalies?**
Isolation Forest isolates points with random splits; anomalies need fewer splits. It scales well, works in high dimensions and gives an anomaly score. DBSCAN is density clustering; points in no dense region are labelled noise. It's good for spatial data with arbitrary cluster shapes, but sensitive to `eps` and weaker in high dimensions or with varying densities.

**5. PCA: when useful vs when it hurts?**
Useful for compression, visualisation, denoising, and removing correlated features before linear models. It hurts when the useful signal is non-linear or lies in low-variance directions (PCA keeps high-variance directions, not predictive ones), when features aren't scaled, and when interpretability of original features matters.

## A9. Additional Concepts from Fundamentals of Deep Learning

**1. Discriminative vs generative model?**
Discriminative models learn $p(y\mid x)$ or a decision boundary directly (logistic regression, most classifiers). Generative models learn $p(x)$ or $p(x, y)$ and can sample new data (VAEs, GANs, diffusion models, LLMs, Naive Bayes).

**2. Basic idea of a GAN?**
A generator maps noise to samples; a discriminator classifies real vs generated. They train adversarially: D learns to tell them apart, G learns to fool D. At equilibrium G's samples match the data distribution. See [10_gan_1d.py](../concepts_code/10_gan_1d.py).

**3. VAE vs standard autoencoder?**
A standard AE maps each input to a single code and only minimizes reconstruction, so its latent space can have holes and isn't meant for sampling. A VAE encodes a distribution, samples with the reparameterization trick, and adds a KL term pulling codes toward $\mathcal N(0,I)$, giving a smooth latent space you can sample from to generate data.

**4. What is an autoencoder; when a denoising autoencoder?**
A network trained to reproduce its input through a narrow bottleneck, learning a compressed representation. A denoising AE gets corrupted input and must output the clean version. Use it to remove noise, learn robust features, or pretrain.

**5. Explore vs exploit in RL?**
Exploit: take the action currently believed best. Explore: try other actions to learn whether they are better. Too much exploitation gets stuck in suboptimal behaviour; too much exploration wastes reward. Common strategies: ε-greedy, softmax/Boltzmann, UCB, entropy bonuses.

**6. What is an MDP?**
A Markov Decision Process $(S, A, P, R, \gamma)$: states, actions, transition probabilities $P(s'\mid s,a)$, rewards, and discount factor. Markov means the next state depends only on the current state and action. The goal is a policy maximizing expected discounted return.

**7. What does experience replay solve in DQN?**
Consecutive transitions are highly correlated, which destabilizes gradient training. Storing transitions in a buffer and sampling random minibatches breaks the correlation and reuses each experience many times. DQN also uses a target network for stability.

**8. Saliency mapping?**
Compute the gradient of the class score with respect to the input pixels; large magnitudes show which pixels most affect the prediction. It helps check whether the model looks at the object or at spurious cues (watermarks, background). Variants: SmoothGrad, Integrated Gradients, Grad-CAM.

**9. Why is residual learning useful for very deep networks?**
Same as A5.8: learning a residual $F(x) = H(x) - x$ is easier than learning $H(x)$ directly, identity mappings are trivial to represent, and the skip connections give gradients a direct path, so 100+ layer networks train.

**10. Role of the bottleneck in an autoencoder?**
It forces compression: the network can't just copy the input, so it must keep the most informative factors of variation. Too wide a bottleneck learns near-identity; too narrow loses detail. Alternatives to a narrow layer are sparsity penalties or noise (denoising).

**11. AdaGrad vs RMSProp?**
AdaGrad divides by the square root of the **sum** of all past squared gradients, so its effective LR only decreases and can shrink to nearly zero in long training. RMSProp uses an **exponential moving average** of squared gradients, so it forgets old history and the LR stays useful.

**12. Why add positional encodings in Transformers?**
Self-attention is permutation-equivariant: shuffling the tokens just shuffles the outputs, so without positional information "dog bites man" and "man bites dog" look the same. Positional encodings inject order. See A7.6.

---

# Part B: new questions for the gaps

Levels: 🟢 basic · 🟡 intermediate · 🔴 advanced.

## B1. Foundations

**1. 🟢 What can a single perceptron not learn, and why?**
Anything not linearly separable, such as XOR. A perceptron draws one hyperplane. Adding a hidden layer with a non-linear activation lets the network combine several hyperplanes. [01_mlp_from_scratch_numpy.py](../concepts_code/01_mlp_from_scratch_numpy.py) shows a linear model stuck near 50% on XOR while a small MLP reaches about 99%. A classic perceptron is a supervised binary classifier with a step output: predict $\hat y=+1$ if $\mathbf w^\top\mathbf x+b>0$, otherwise $-1$. It reads one labelled example at a time and changes only after a mistake: $\mathbf w\leftarrow\mathbf w+\eta y\mathbf x$ and $b\leftarrow b+\eta y$. It converges if the training data are linearly separable. A multilayer perceptron stacks neurons with differentiable activations and is usually trained end to end by backpropagation; it does not apply the classic perceptron rule layer by layer.

**2. 🟢 What are logits, and why do PyTorch losses want them?**
Logits are the raw, unnormalised outputs before sigmoid/softmax. `CrossEntropyLoss` and `BCEWithLogitsLoss` apply log-softmax / log-sigmoid internally using the log-sum-exp trick, which is numerically stable and avoids $\log(0)$.

**3. 🟢 ReLU vs Leaky ReLU vs GELU?**
ReLU is $\max(0,x)$: cheap and non-saturating for positives, but units can "die" if they always receive negative input. Leaky ReLU keeps a small slope (e.g. 0.01) for negatives so gradients never vanish completely. GELU, $x\,\Phi(x)$, is a smooth version used in BERT/GPT.

**4. 🟡 What does the universal approximation theorem say, and what doesn't it say?**
A network with one hidden layer and enough units can approximate any continuous function on a compact set to any accuracy. It doesn't say how many units you need (possibly exponentially many), that gradient descent will find the weights, or that the result will generalize. Depth makes many functions far more parameter-efficient.

**5. 🟡 Why do we need a bias term?**
Without it, every neuron's decision boundary passes through the origin, and a ReLU unit's activation threshold is fixed at 0. The bias shifts the activation, adding a degree of freedom per unit. (It can be dropped right before BatchNorm, whose $\beta$ plays that role.)

**6. 🔴 How does autograd compute gradients?**
During the forward pass PyTorch records a dynamic graph of operations on tensors with `requires_grad=True`. `backward()` traverses that graph in reverse topological order, applying each operation's vector-Jacobian product (reverse-mode automatic differentiation), and accumulates the results into `.grad`. That is why you must `zero_grad()` each step.

## B2. Initialization and gradient flow

**7. 🟢 Why not initialize all weights to zero?**
All units in a layer would compute the same output and receive the same gradient, so they stay identical forever (symmetry is never broken). Random initialization is required; biases can start at zero.

**8. 🟡 Xavier vs Kaiming initialization?**
Both pick the weight variance so signal variance is preserved across layers. Xavier/Glorot uses $2/(n_{in}+n_{out})$ and suits tanh/sigmoid. Kaiming/He uses $2/n_{in}$ because ReLU zeroes about half the activations. [02_weight_init_and_gradient_flow.py](../concepts_code/02_weight_init_and_gradient_flow.py) prints the per-layer gradient norms for each.

**9. 🟡 How do you detect vanishing or exploding gradients?**
Log the gradient norm per layer (`p.grad.norm()`): vanishing shows near-zero norms in early layers and a loss that barely moves; exploding shows huge norms, loss spikes, or NaN. Activation statistics per layer (mean/std, fraction of dead ReLUs) also help.

**10. 🟡 What is gradient clipping, and clip-by-norm vs clip-by-value?**
It caps gradients before the update. Clip-by-norm rescales the whole gradient vector if its global norm exceeds $c$, which keeps its direction; clip-by-value clamps each element, which can change the direction. Norm clipping (e.g. 1.0) is standard for RNNs and Transformers.

**11. 🔴 Why does initializing the LSTM forget-gate bias to 1 help?**
With bias 0 the forget gate starts around 0.5, so the cell state halves every step and early information still vanishes. A bias of 1 makes the gate start near 0.73, so memory is kept by default and gradients flow over long ranges from the start of training.

## B3. Optimization and learning-rate schedules

**12. 🟢 What is an epoch, an iteration, and a batch?**
A batch is the subset used for one gradient step; an iteration is one such step; an epoch is one full pass over the training set, i.e. $\lceil N/\text{batch size}\rceil$ iterations.

**13. 🟢 Why use a learning-rate schedule?**
A high LR early makes fast progress and explores; a lower LR later lets the model settle into a good minimum instead of bouncing around it. Schedules (step, cosine, OneCycle, plateau) usually improve final accuracy for free.

**14. 🟡 What is learning-rate warmup and why do Transformers need it?**
Start with a tiny LR and increase it linearly over the first few hundred or thousand steps. Early on, Adam's second-moment estimates are unreliable and the randomly initialized model produces large gradients; warmup avoids early divergence, particularly with post-norm Transformers and large batches.

**15. 🟡 How should the learning rate change with batch size?**
Larger batches give less noisy gradients, so you can take bigger steps. A common heuristic is the linear scaling rule (double the batch, double the LR) with warmup, valid up to a point. Very large batches can generalize worse without extra tricks (e.g. LARS/LAMB).

**16. 🟡 What is the LR range test?**
Train briefly while increasing the LR exponentially from very small to large, and plot loss vs LR. Pick a value somewhat below where the loss decreases fastest and well before it explodes. It's a quick way to find a good maximum LR for OneCycle or cosine schedules.

**17. 🔴 What is the "generalization gap" between Adam and SGD?**
On some vision benchmarks, well-tuned SGD with momentum reached better test accuracy than Adam, even though Adam trained faster. One explanation was improper L2 regularization in Adam (fixed by AdamW); another is that SGD's noise favours flatter minima. With AdamW and good schedules the gap is often small, and AdamW dominates for Transformers.

## B4. Normalization and regularization

**18. 🟢 BatchNorm vs LayerNorm?**
BatchNorm normalizes each feature across the batch and needs running statistics for inference; LayerNorm normalizes across features within each sample and behaves the same in training and inference. BatchNorm suits CNNs with decent batch sizes; LayerNorm suits Transformers, RNNs and small batches. [04_batchnorm_layernorm_dropout.py](../concepts_code/04_batchnorm_layernorm_dropout.py) checks both against manual formulas.

**19. 🟡 What is label smoothing?**
Replace one-hot targets with $(1-\varepsilon)$ on the true class and $\varepsilon/(K-1)$ spread over the others (PyTorch: `CrossEntropyLoss(label_smoothing=0.1)`). It discourages over-confident logits and often improves calibration and accuracy.

**20. 🟡 Pre-norm vs post-norm Transformers?**
Post-norm (original): $\mathrm{LN}(x + f(x))$. Pre-norm: $x + f(\mathrm{LN}(x))$. Pre-norm keeps a clean residual path, so deep stacks train stably with less warmup; most modern LLMs use pre-norm (often RMSNorm).

**21. 🟡 Why can weight decay and BatchNorm interact strangely?**
A weight followed by BatchNorm is scale-invariant: scaling it doesn't change the output. Weight decay then mainly shrinks the weight norm, which increases the effective learning rate rather than regularizing the function. Many recipes exclude BatchNorm/LayerNorm parameters and biases from weight decay.

**22. 🔴 Mixup and CutMix?**
Data augmentation that mixes training examples: Mixup blends two images and their labels linearly; CutMix pastes a patch from one image into another and mixes labels by area. Both regularize strongly and improve calibration in image classification.

## B5. CNN architectures

**23. 🟢 What does a 1×1 convolution do?**
It mixes channels at each pixel without looking at neighbours: a per-pixel fully-connected layer across channels. Used to change channel count cheaply (bottlenecks in ResNet/Inception) and to add non-linearity.

**24. 🟢 Compute the output size of a conv layer.**
$\lfloor (n + 2p - d(k-1) - 1)/s \rfloor + 1$. Example: 32×32 input, $k=5$, $p=2$, $s=2$ gives 16×16. Parameters: $C_{out}(C_{in}k^2 + 1)$. Verified in [05_cnn_shapes_and_resnet_block.py](../concepts_code/05_cnn_shapes_and_resnet_block.py).

**25. 🟡 Why do VGG-style networks stack 3×3 convs instead of using 5×5 or 7×7?**
Two 3×3 layers cover a 5×5 receptive field and three cover 7×7, with fewer parameters ($2\cdot 9C^2 = 18C^2$ vs $25C^2$) and extra non-linearities in between.

**26. 🟡 What is global average pooling and why use it?**
It averages each final feature map to a single number, giving a $C$-length vector. It replaces large fully-connected layers (far fewer parameters, less overfitting) and lets the network accept different input sizes.

**27. 🟡 Depthwise-separable convolution?**
Split a standard conv into a depthwise conv (one $k\times k$ filter per channel) and a pointwise 1×1 conv that mixes channels. The cost drops by roughly a factor of $k^2$ for large channel counts. It is the core of MobileNet and EfficientNet.

**28. 🔴 How does a Vision Transformer (ViT) process an image?**
Split the image into fixed patches (e.g. 16×16), flatten and linearly embed each, add position embeddings and a [CLS] token, and run a standard Transformer encoder. It has weaker built-in inductive bias than CNNs, so it needs more data or pretraining, but scales very well.

## B6. Sequence models, seq2seq and decoding

**29. 🟢 What is teacher forcing?**
While training a decoder, feed the ground-truth previous token as input instead of the model's own prediction. It speeds up and stabilizes training. Used in [07_seq2seq_attention.py](../concepts_code/07_seq2seq_attention.py).

**30. 🟡 What is exposure bias?**
Because of teacher forcing, the model never sees its own mistakes during training, so at inference one wrong token can push it into unfamiliar states and errors compound. Mitigations: scheduled sampling, sequence-level training, or simply large-scale training.

**31. 🟡 Greedy decoding vs beam search vs sampling?**
Greedy picks the most likely token each step: fast but can miss better sequences. Beam search keeps the top-$k$ partial sequences: better for translation and summarization. Sampling (temperature, top-k, nucleus/top-p) adds diversity for open-ended generation.

**32. 🟡 When use a bidirectional RNN?**
When the whole sequence is available at prediction time and both past and future context help (tagging, classification, speech recognition offline). Not for real-time streaming or autoregressive generation, where the future isn't known.

**33. 🔴 Why pack padded sequences in PyTorch RNNs?**
Without packing, the RNN processes pad tokens and the final hidden state of short sequences is taken after the padding, which corrupts it. `pack_padded_sequence` skips padded steps, so `h_n` is each sequence's state at its real last step, and compute isn't wasted.

## B7. Transformers and LLMs (advanced)

**34. 🟡 What is the computational complexity of self-attention?**
$O(n^2 d)$ time and $O(n^2)$ memory for sequence length $n$ (the $n\times n$ score matrix). That's why long contexts are expensive; efficient variants (FlashAttention, sparse/linear attention, sliding windows) attack this.

**35. 🟡 How does subword tokenization (BPE/WordPiece) work, and why use it?**
Start from characters and repeatedly merge the most frequent adjacent pairs (BPE) or the merges that most increase likelihood (WordPiece), up to a fixed vocabulary size. Rare words split into known pieces, so there are no out-of-vocabulary tokens while common words stay single tokens.

**36. 🟡 What does the [CLS] token do in BERT?**
A special token prepended to every input. Its final hidden state serves as a summary representation of the sequence, which the classification head uses (the repo's spam notebook takes `last_hidden_state[:, 0, :]`). Mean pooling over tokens is a common alternative.

**37. 🔴 What is the KV cache in autoregressive generation?**
When generating token by token, the keys and values of earlier tokens don't change, so they're cached and only the new token's Q/K/V are computed each step. This turns per-token cost from re-processing the whole prefix into one step, at the cost of memory that grows with context length.

**38. 🔴 What is RoPE (rotary positional embedding)?**
It rotates the query and key vectors by an angle proportional to position, in pairs of dimensions. Their dot product then depends only on the relative distance between tokens. Used in LLaMA and many modern LLMs; it extrapolates to longer contexts better than learned absolute positions.

**39. 🔴 What are LoRA and parameter-efficient fine-tuning (PEFT)?**
Freeze the pretrained weights and learn a low-rank update $\Delta W = BA$ ($r \ll d$) for selected matrices (often attention projections). Typically under 1% of parameters are trained, memory drops sharply, and one base model can host many small task adapters. QLoRA adds 4-bit quantization of the frozen base.

**40. 🔴 Feature extraction vs full fine-tuning vs prompting for an NLP task?**
Feature extraction (frozen encoder + small head): cheapest, good baseline, little data. Full fine-tuning: best accuracy with enough labelled data, but costly per task. PEFT (LoRA): close to full fine-tuning at a fraction of the cost. Prompting/in-context learning with a large LLM: no training, quick to iterate, but higher inference cost and less control.

## B8. Generative models

**41. 🟢 What is the reparameterization trick?**
Sampling $z\sim\mathcal N(\mu,\sigma^2)$ isn't differentiable with respect to $\mu,\sigma$. Rewrite it as $z=\mu+\sigma\epsilon$ with $\epsilon\sim\mathcal N(0,I)$, so randomness sits in $\epsilon$ and gradients flow through $\mu$ and $\sigma$. See [09_autoencoder_and_vae.py](../concepts_code/09_autoencoder_and_vae.py).

**42. 🟡 What do the two terms of the VAE loss do?**
The reconstruction term makes decoded samples match the input. The KL term pulls each encoded distribution toward $\mathcal N(0,I)$, keeping the latent space smooth and filled, so random samples decode to realistic data. Too much KL weight gives blurry reconstructions; too little gives an AE that can't generate (β-VAE tunes this trade-off).

**43. 🟡 What is mode collapse in GANs, and how do you spot it?**
The generator produces only a few kinds of samples that fool the discriminator, ignoring other modes of the data. Spot it by checking sample diversity (e.g. the share of each mode in [10_gan_1d.py](../concepts_code/10_gan_1d.py), or FID and visual inspection). Remedies: minibatch discrimination, WGAN-GP, spectral normalization, unrolled GANs.

**44. 🟡 Why use the non-saturating generator loss?**
Early on the discriminator easily rejects fakes, so $\log(1-D(G(z)))$ is flat and gives the generator almost no gradient. Maximizing $\log D(G(z))$ instead (labelling fakes as real in BCE) gives strong gradients exactly when the generator is bad.

**45. 🔴 How do diffusion models differ from GANs and VAEs?**
They learn to reverse a gradual noising process: a network is trained to predict the noise added at each step, and generation starts from pure noise and denoises step by step. Training is stable (a simple regression loss, no adversary) and sample quality and diversity are excellent, but sampling needs many steps (reduced by DDIM and distillation). They power Stable Diffusion, DALL·E 2/3 and Imagen.

## B9. Evaluation and imbalanced data

**46. 🟢 Precision vs recall, and which matters more for churn or fraud?**
Precision is $TP/(TP+FP)$: how many flagged cases are real. Recall is $TP/(TP+FN)$: how many real cases you caught. For fraud and churn, missing a positive is usually costlier, so recall matters more, subject to an acceptable precision (alert fatigue). The business cost of each error decides.

**47. 🟢 Why can 95% accuracy be useless?**
With 5% positives, predicting "negative" always scores 95% accuracy and 0% recall. Use precision, recall, F1, PR-AUC and the confusion matrix. [11_metrics_and_overfitting.py](../concepts_code/11_metrics_and_overfitting.py) shows this.

**48. 🟡 ROC-AUC vs PR-AUC?**
ROC-AUC measures ranking quality: the probability a random positive scores above a random negative. It can look optimistic when negatives dominate, because the false-positive rate stays small. PR-AUC focuses on the positive class and is more informative for rare positives.

**49. 🟡 How should you choose a classification threshold?**
Not by default 0.5. Pick it on the validation set to optimize the metric or cost that matters (F1, recall at a minimum precision, expected cost), then report test performance at that fixed threshold. Class weighting shifts the best threshold, so retune it after changing the loss.

**50. 🔴 What is calibration and how do you fix a miscalibrated network?**
A model is calibrated if, among predictions with confidence 0.8, about 80% are correct. Modern deep nets are often over-confident. Measure with reliability diagrams or ECE; fix with temperature scaling (learn one scalar $T$ dividing the logits on validation data), label smoothing, or isotonic regression.

## B10. Debugging and practical training

**51. 🟢 Your loss is NaN. What do you check?**
Learning rate too high; exploding gradients (add clipping); $\log(0)$ or division by zero (use logits-based losses, add epsilon); bad input values (NaN/inf, unscaled features); mixed-precision overflow (use GradScaler or bfloat16). Check the first batch where it happens.

**52. 🟢 Training accuracy is high but validation accuracy is low. What do you do?**
That's overfitting (or a train/validation distribution mismatch or leakage). Add data or augmentation, regularize (dropout, weight decay, early stopping), simplify the model, use transfer learning, and check that preprocessing is identical in both splits.

**53. 🟡 Why "overfit a single batch" first?**
A correct model and training loop should drive the loss on one small batch to near zero. If it can't, there's a bug (wrong labels, loss/activation mismatch, frozen parameters, missing `optimizer.step()`, data not matching targets) and there's no point tuning hyperparameters yet.

**54. 🟡 What is data leakage? Give a deep-learning example.**
Information from the validation/test set influencing training. Examples: fitting the scaler on all data before splitting; augmenting before splitting so near-duplicates land in both sets; near-duplicate images across splits; early stopping and threshold tuning on the test set. (Several notebooks in this repo have small examples; see [GAP_ANALYSIS.md](./GAP_ANALYSIS.md#bugs-and-quirks-found-in-existing-code).)

**55. 🔴 What is gradient accumulation and when do you need it?**
When the desired batch doesn't fit in GPU memory: run $k$ smaller batches, call `backward()` on each (with the loss divided by $k$), and call `optimizer.step()` and `zero_grad()` only every $k$ batches. The gradients equal one big batch, except for BatchNorm statistics, which still see the small batches.

## B11. Deployment and MLOps

**56. 🟢 `torch.save(model)` vs `torch.save(model.state_dict())`?**
Saving the whole model pickles the class by reference to its source file path, so it breaks when code is moved or refactored. Saving the state_dict stores only tensors; you rebuild the class and call `load_state_dict`. The state_dict is the recommended way.

**57. 🟢 What must be saved alongside the model weights?**
Everything needed to reproduce the inference pipeline: preprocessing (scaler, encoders, tokenizer), label mapping, decision threshold, input schema, library versions, and ideally the training config and commit. The repo's churn app loads the scaler and encoder pickles for this reason.

**58. 🟡 What's the difference between `torch.no_grad()` and `torch.inference_mode()`?**
Both disable gradient tracking. `inference_mode` also skips view and version-counter bookkeeping, so it's a little faster; tensors created inside it can't be used later in autograd. Use `inference_mode` for pure serving and `no_grad` inside training loops (validation).

**59. 🟡 How do you make inference faster or smaller?**
Batch requests; use a GPU or an optimized runtime (ONNX Runtime, TensorRT, `torch.compile`); use half precision; apply quantization (int8), pruning, or knowledge distillation into a smaller student model; cache repeated results.

**60. 🔴 What is data drift and how do you monitor a deployed model?**
Data drift: the input distribution changes from training (new customer segments, seasonality). Concept drift: the input-to-label relationship changes. Monitor input feature statistics (PSI, KS test), prediction distributions and, when labels arrive, live accuracy. Trigger alerts and retraining, and log inputs and outputs for audits.

---

# Part C: math, coding, scenarios and recent topics

Levels: 🟢 basic · 🟡 intermediate · 🔴 advanced. Derivations are worked out in [DL_MATH.md](./DL_MATH.md); the concept checklist is [MUST_KNOW_CONCEPTS.md](./MUST_KNOW_CONCEPTS.md).

## C1. Math and derivations

**1. 🟢 Derive the derivative of the sigmoid.**
$\sigma(x)=(1+e^{-x})^{-1}$, so $\sigma'(x)=e^{-x}/(1+e^{-x})^2=\sigma(x)(1-\sigma(x))$. The maximum is 0.25 at $x=0$, so each sigmoid layer shrinks the gradient by at least 4×: one reason deep sigmoid nets suffer vanishing gradients. [DL_MATH §2](./DL_MATH.md#2-derivatives-and-the-chain-rule)

**2. 🟡 Show that the gradient of softmax + cross-entropy w.r.t. the logits is $\hat{\mathbf p}-\mathbf y$.**
Softmax Jacobian: $\partial\hat p_k/\partial z_j=\hat p_k(\delta_{kj}-\hat p_j)$. With $L=-\sum_k y_k\log\hat p_k$: $\partial L/\partial z_j=-\sum_k y_k(\delta_{kj}-\hat p_j)=\hat p_j-y_j$ because $\sum_k y_k=1$. [DL_MATH §5](./DL_MATH.md#5-softmax--cross-entropy-gradient)

**3. 🟡 Why is BCE preferred over MSE for a sigmoid output?**
With BCE the gradient w.r.t. the logit is $\hat y-y$. With MSE it is $(\hat y-y)\,\hat y(1-\hat y)$, which is near zero when the sigmoid saturates, even if the prediction is completely wrong. BCE is also the correct likelihood for a Bernoulli target.

**4. 🟡 Write the backprop equations for a 2-layer ReLU network.**
$\boldsymbol\delta_2=\hat{\mathbf p}-\mathbf y$; $\partial L/\partial W_2=\boldsymbol\delta_2\mathbf a_1^\top$; $\boldsymbol\delta_1=(W_2^\top\boldsymbol\delta_2)\odot\mathbb 1[\mathbf z_1>0]$; $\partial L/\partial W_1=\boldsymbol\delta_1\mathbf x^\top$. Biases get the $\boldsymbol\delta$s. Each gradient has the shape of its parameter. [DL_MATH §6](./DL_MATH.md#6-backpropagation-for-a-2-layer-network)

**5. 🟡 Why divide attention scores by $\sqrt{d_k}$?**
For independent unit-variance components, $\mathrm{Var}(\mathbf q\cdot\mathbf k)=d_k$. Large scores saturate the softmax into a near one-hot distribution with tiny gradients. Dividing by $\sqrt{d_k}$ brings the variance back to 1. [DL_MATH §11](./DL_MATH.md#11-scaled-dot-product-attention)

**6. 🟡 Why does Adam need bias correction?**
$\mathbf m$ and $\mathbf v$ start at zero, so early estimates are biased toward 0 (by a factor $1-\beta^t$). Without correction, $\mathbf v$ is tiny in the first steps, and the effective step is too large and erratic. Dividing by $1-\beta_1^t$ and $1-\beta_2^t$ removes the bias. [DL_MATH §7](./DL_MATH.md#7-gradient-descent-momentum-and-adam)

**7. 🟢 Compute the output size and parameters of `Conv2d(3, 16, kernel_size=5, stride=2, padding=2)` on a 32×32 image.**
$\lfloor(32+4-5)/2\rfloor+1=16$, so the output is $16\times16\times16$. Parameters: $16\cdot(3\cdot25+1)=1216$. [DL_MATH §9](./DL_MATH.md#9-convolution-arithmetic)

**8. 🔴 Derive Kaiming initialization.**
For $z=\sum_i w_ix_i$ with independent zero-mean weights, $\mathrm{Var}(z)=n_{in}\mathrm{Var}(w)\,\mathbb E[x^2]$. After ReLU, $\mathbb E[x^2]=\tfrac12\mathrm{Var}(z_{prev})$. Requiring equal variance across layers gives $\mathrm{Var}(w)=2/n_{in}$. [DL_MATH §13](./DL_MATH.md#13-initialization-and-regularization-math)

**9. 🔴 What is the ELBO and why does a VAE maximize it?**
$\log p(x)=\mathrm{ELBO}+\mathrm{KL}(q(z|x)\Vert p(z|x))$ and the KL is non-negative, so $\mathrm{ELBO}=\mathbb E_q[\log p(x|z)]-\mathrm{KL}(q(z|x)\Vert p(z))\le\log p(x)$. The true posterior is intractable; maximizing the ELBO both raises the likelihood and pulls $q$ toward the posterior. [DL_MATH §14](./DL_MATH.md#14-kl-divergence-and-the-vae-elbo)

**10. 🔴 What is the optimal GAN discriminator, and what does the generator minimize then?**
$D^*(x)=p_{data}/(p_{data}+p_g)$. Plugging it in gives $V=-\log4+2\,\mathrm{JS}(p_{data}\Vert p_g)$, so the generator minimizes the Jensen-Shannon divergence, which is minimal when $p_g=p_{data}$. [DL_MATH §15](./DL_MATH.md#15-gan-minimax-objective)

## C2. Coding

**11. 🟡 Implement scaled dot-product attention in PyTorch.**

```python
import math, torch

def attention(q, k, v, mask=None):
    # q: (..., n, d_k), k: (..., m, d_k), v: (..., m, d_v)
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    if mask is not None:                       # mask: True where attention is NOT allowed
        scores = scores.masked_fill(mask, float("-inf"))
    weights = scores.softmax(dim=-1)
    return weights @ v, weights
```

A causal mask is `torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)`. Full Transformer in [08_transformer_from_scratch.py](../concepts_code/08_transformer_from_scratch.py).

**12. 🟢 Write a minimal PyTorch training loop with validation.**

```python
for epoch in range(epochs):
    model.train()
    for xb, yb in train_loader:
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)   # model returns logits
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        val_loss = sum(loss_fn(model(xb), yb).item() for xb, yb in val_loader) / len(val_loader)
```

**13. 🟡 Implement a numerically stable softmax and log-softmax in NumPy.**

```python
def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

def log_softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
```

**14. 🟡 How do you check a hand-written gradient?**
Central finite differences: $(L(\theta+h)-L(\theta-h))/2h$ with $h\approx10^{-5}$ in float64, compared via relative error $\lvert a-b\rvert/\max(\lvert a\rvert,\lvert b\rvert)$; below $10^{-6}$ is good. `torch.autograd.gradcheck` does this for custom ops. Done in [01_mlp_from_scratch_numpy.py](../concepts_code/01_mlp_from_scratch_numpy.py).

**15. 🟡 Implement a LoRA linear layer.**

```python
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16):
        super().__init__()
        self.base = base.requires_grad_(False)          # frozen pretrained weight
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))  # starts as a no-op
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale
```

**16. 🟡 Count the parameters of a model and freeze a backbone.**
`sum(p.numel() for p in model.parameters() if p.requires_grad)`. To freeze: `for p in model.backbone.parameters(): p.requires_grad = False`, then pass only trainable parameters to the optimizer. Done in the transfer-learning notebook.

**17. 🔴 Implement greedy decoding with a KV cache (pseudo-code).**

```python
past = None
ids = prompt_ids
for _ in range(max_new_tokens):
    inp = ids if past is None else ids[:, -1:]       # only the newest token after prefill
    logits, past = model(inp, past_key_values=past)  # past holds K, V for each layer
    next_id = logits[:, -1].argmax(-1, keepdim=True)
    ids = torch.cat([ids, next_id], dim=1)
    if next_id.item() == eos_id:
        break
```

**18. 🟢 Fix this model: `nn.Sequential(nn.Linear(784, 10), nn.Softmax(dim=1))` trained with `nn.CrossEntropyLoss()`.**
Remove the Softmax. `CrossEntropyLoss` applies log-softmax internally, so the model would be softmaxing twice, squashing gradients and slowing training. Use `torch.softmax(logits, 1)` only when you need probabilities at inference. This exact bug was fixed in two notebooks in this repo ([GAP_ANALYSIS changelog](./GAP_ANALYSIS.md#changelog)).

## C3. Scenarios and debugging

**19. 🟢 Training loss becomes NaN after a few hundred steps. What do you check?**
Lower the learning rate; add gradient clipping; look for `log(0)` or division by zero in custom losses (use logits-based losses); check inputs for NaN/inf; with fp16, make sure loss scaling is on or switch to bf16.

**20. 🟢 Loss doesn't move at all from the first epoch.**
Try to overfit one small batch. If that fails: labels are wrong or misaligned, `zero_grad`/`step` missing, parameters not passed to the optimizer, frozen layers, wrong loss input (probabilities vs logits), or an LR that is far off. See [diagram 33](./DL_DIAGRAMS.md#33-debugging-a-model-that-is-not-learning).

**21. 🟡 Validation accuracy is suspiciously higher than expected (e.g. 99% on a hard task).**
Suspect leakage: preprocessing fit on all data before the split, duplicates across splits, future information in time series, a feature that encodes the label, or patient/user overlap between train and test. Use group or time-based splits.

**22. 🟡 Your model scores 95% accuracy on a fraud dataset. Is that good?**
Not necessarily. If 95% of transactions are legitimate, predicting "not fraud" always gives 95%. Report precision, recall, F1 and PR-AUC for the positive class, use class weights or resampling, and pick a threshold from the business cost of false positives vs false negatives.

**23. 🟡 The model works in the notebook but gives garbage in the deployed app.**
Training/serving skew: different preprocessing (scaler not saved, different tokenizer or vocabulary indices, wrong image normalization or channel order), the model left in train mode (dropout and BatchNorm active), or a different label mapping. Save the whole pipeline and test the app on known inputs. (The IMDB app in this repo had a vocabulary-offset bug of exactly this type.)

**24. 🟡 GPU runs out of memory. Options, cheapest first?**
Smaller batch + gradient accumulation; mixed precision (bf16/fp16); gradient checkpointing; shorter sequences or smaller images; freeze layers or use LoRA; `torch.no_grad()` for evaluation; delete references to large tensors you no longer need.

**25. 🟡 Fine-tuning a pretrained model makes it worse than the frozen baseline.**
LR too high is destroying pretrained features (catastrophic forgetting). Use a 10–100× smaller LR for the backbone, warm up, unfreeze gradually, and use the same input normalization the backbone was pretrained with.

**26. 🟡 Training accuracy is 99%, validation 70%. Your next three steps?**
Classic overfitting: (1) more data or stronger augmentation, (2) regularization: dropout, weight decay, early stopping, (3) a smaller model or a pretrained backbone. Also check that validation data really comes from the same distribution. See [diagram 25](./DL_DIAGRAMS.md#25-bias-variance-decision-flow).

**27. 🔴 Loss curve has periodic spikes every epoch.**
Usually data ordering: data not shuffled, so each epoch walks through sorted or grouped data; or a final small, weird batch (use `drop_last=True`); or an LR schedule restart. Occasional big spikes in large models also come from bad samples or Adam instability; clipping and lower β2 help.

**28. 🔴 Your LLM-based RAG system answers confidently but wrongly.**
Check each stage separately: is the right chunk retrieved (measure recall@k on labeled questions)? Is the chunk size sensible? Does the prompt tell the model to answer only from the context and say "I don't know" otherwise? Add a re-ranker, hybrid (BM25 + vector) search, and show citations so answers can be verified.

## C4. Recent topics

**29. 🟢 What is transfer learning in the LLM era (pretraining, fine-tuning, instruction tuning)?**
Pretraining learns language from huge unlabeled text via next-token prediction. Supervised fine-tuning (SFT) on instruction–response pairs teaches the model to follow instructions. Preference tuning (RLHF, DPO) aligns outputs with human preferences.

**30. 🟡 What is LoRA and why is it popular?**
Freeze $W$ and learn $\Delta W=BA$ with rank $r\ll d$ (often 4–64). Trainable parameters drop by 100–1000×, optimizer memory shrinks accordingly, adapters are small files you can swap per task, and after training $BA$ can be merged into $W$ for zero extra latency. [Diagram 30](./DL_DIAGRAMS.md#30-lora-adapter)

**31. 🟡 What is QLoRA?**
Load the frozen base model in 4-bit (NF4) quantization and train LoRA adapters in higher precision on top. Combined with double quantization and paged optimizers, it lets you fine-tune large models on a single consumer or free-tier GPU.

**32. 🟡 Name other PEFT methods.**
Prompt tuning and prefix tuning (learn virtual tokens), adapters (small bottleneck MLPs inserted in each block), IA³ (learned scaling vectors), and BitFit (train only biases). LoRA is the most widely used.

**33. 🟡 Explain quantization. What is the difference between PTQ and QAT?**
Store weights (and possibly activations) in int8/int4 instead of fp16/fp32: $x\approx s\,(q-z)$ with scale $s$ and zero-point $z$. Post-training quantization (PTQ) quantizes a trained model using a small calibration set; quantization-aware training (QAT) simulates quantization during training and keeps accuracy better at low bit widths. LLM methods such as GPTQ and AWQ are PTQ.

**34. 🟡 How does mixed-precision training work?**
Compute forward and backward in fp16 or bf16 while keeping an fp32 master copy of the weights for updates. fp16 needs **loss scaling** to stop small gradients underflowing; bf16 has fp32's exponent range, so it usually doesn't. In PyTorch: `torch.autocast` plus `torch.amp.GradScaler` for fp16.

**35. 🟡 What is the KV cache and what does it cost?**
During autoregressive decoding, keys and values of earlier tokens don't change, so they are stored and reused; each step computes only the new token's q, k, v. This turns per-step attention from recomputing the whole prefix into $O(n)$ work. The price is memory: $2\cdot L\cdot n\cdot d_{model}$ values per sequence (for $L$ layers and $n$ tokens), which is why grouped-query attention, paged attention and KV quantization exist. [Diagram 34](./DL_DIAGRAMS.md#34-kv-cache-in-autoregressive-decoding)

**36. 🟡 What is RAG and when would you choose it over fine-tuning?**
Retrieval-augmented generation retrieves relevant document chunks and puts them in the prompt. Choose RAG for knowledge that changes or must be cited (docs, policies); choose fine-tuning to change style, format or behavior. They combine well. [Diagram 31](./DL_DIAGRAMS.md#31-rag-pipeline)

**37. 🟡 What is FlashAttention?**
An exact attention algorithm that computes attention in tiles kept in fast on-chip SRAM, using an online softmax, so the $n\times n$ score matrix is never written to GPU memory. Same result, much less memory traffic: faster and $O(n)$ memory. Available via `F.scaled_dot_product_attention` in PyTorch.

**38. 🟡 What are RoPE and grouped-query attention (GQA)?**
RoPE rotates query and key vectors by position-dependent angles so their dot product depends only on relative position; it extrapolates better than learned absolute positions. GQA shares each key/value head among a group of query heads, shrinking the KV cache with little quality loss. Both are standard in Llama-style models. [DL_MATH §12](./DL_MATH.md#12-positional-encoding)

**39. 🔴 What is a Mixture of Experts (MoE) layer?**
The MLP in each block is replaced by many expert MLPs plus a router that sends each token to the top-$k$ (often 2) experts. Total parameters grow a lot while compute per token stays small. Challenges: load balancing (auxiliary loss), communication cost and memory for all experts.

**40. 🔴 What are knowledge distillation and speculative decoding?**
Distillation trains a small student to match a large teacher's softened output distribution (temperature $T$, KL loss), giving a cheaper model. Speculative decoding uses a small draft model to propose several tokens, which the large model verifies in one forward pass; accepted tokens are kept, so outputs match the large model while generation is faster.


---

# Part D: from *Fundamentals of Deep Learning*

Thirty questions drawn from the chapters of *Fundamentals of Deep Learning* (Buduma, Buduma, Papa; O'Reilly, 2nd ed., 2022), answered in my own words. Chapter notes: [pdf_notes/fundamentals_of_dl/](./pdf_notes/fundamentals_of_dl/README.md). Levels: 🟢 basic · 🟡 intermediate · 🔴 advanced.

## D1. Fundamentals and PyTorch practice

**1. 🟢 When can two matrices be multiplied, what is the result's shape, and is the product commutative?**
$A$ ($m\times k$) times $B$ ($k\times n$) needs matching inner dimensions and gives $m\times n$; entry $(i,j)$ is row $i$ of $A$ dotted with column $j$ of $B$. It is associative and distributive but **not** commutative ($B A$ may not even exist, and when both are square the products generally differ). There is no division; the substitute is the inverse of a square, full-rank matrix. [Notes ch. 1](./pdf_notes/fundamentals_of_dl/01_linear_algebra.md)

**2. 🟡 What are the column space and null space of a weight matrix, and why do they matter for a layer?**
The column space is the set of all outputs $A\mathbf v$ (what the layer can produce); the null space is the set of inputs mapped to $\mathbf 0$ (information the layer discards). $\mathrm{rank}(A)+\dim N(A)=n_{in}$, so a layer that shrinks the dimension must have a non-trivial null space. Rank-deficient weights collapse input directions; LoRA deliberately uses low-rank updates. [DL_MATH §19](./DL_MATH.md#19-eigenvectors-pca-and-the-svd)

**3. 🟢 Define entropy, cross-entropy and KL divergence and relate them.**
$H(p)=-\sum p\log p$ is the expected optimal code length under the true distribution; $H(p,q)=-\sum p\log q$ is the expected length when coding with $q$; $\mathrm{KL}(p\Vert q)=H(p,q)-H(p)\ge0$ is the wasted length. Since $H(p)$ is constant for a fixed dataset, minimizing cross-entropy minimizes KL, which equals maximum likelihood. [DL_MATH §17](./DL_MATH.md#17-information-theory-and-bayes-in-one-page)

**4. 🟡 Derive the delta rule for a linear neuron.**
With $E=\tfrac12\sum_i(t^i-y^i)^2$ and $y^i=\sum_kw_kx_k^i$: $\partial E/\partial w_k=-\sum_ix_k^i(t^i-y^i)$, so $\Delta w_k=\epsilon\sum_ix_k^i(t^i-y^i)$. Each weight moves in proportion to the error times its input.

**5. 🟡 What changes in the update rule for a sigmoid neuron and what does it imply?**
Using $dy/dz=y(1-y)$ the update gains a factor: $\Delta w_k=\epsilon\sum_ix_k^iy^i(1-y^i)(t^i-y^i)$. The factor is at most 0.25 and approaches 0 when the neuron saturates, so a saturated neuron learns very slowly even when it is wrong: the origin of the vanishing-gradient problem and a reason to prefer ReLU hidden units and cross-entropy outputs.

**6. 🟡 Explain backpropagation as dynamic programming.**
Compute $\partial E/\partial y$ at the output layer (the base case). For each lower layer, $\partial E/\partial y_i=\sum_jw_{ij}\,y_j(1-y_j)\,\partial E/\partial y_j$ reuses the upper layer's results (the inductive step), and then $\partial E/\partial w_{ij}=y_i\,y_j(1-y_j)\,\partial E/\partial y_j$. Each intermediate derivative is computed once and shared, so the backward pass costs about the same as the forward pass instead of growing exponentially with depth. [DL_MATH §6](./DL_MATH.md#6-backpropagation-for-a-2-layer-network)

**7. 🟡 Why does "inverted" dropout exist?**
With keep-probability $p$, a unit's expected output during training is $p\,x$, so naive dropout must scale outputs by $p$ at test time, adding work to inference. Inverted dropout divides by $p$ during training so $\mathbb E[\text{output}]=x$ and inference uses the network unchanged. Note: in the book $p$ is the keep probability; in PyTorch `nn.Dropout(p)` $p$ is the drop probability.

**8. 🟢 Compare L2, L1 and max-norm constraints.**
L2 adds $\tfrac\lambda2w^2$ and decays each weight linearly (weight decay): diffuse, small weights, generally better accuracy. L1 adds $\lambda\lvert w\rvert$ and yields sparse weights (feature selection). Max-norm caps $\lVert\mathbf w\rVert_2\le c$ per unit by projecting after each step, so weights cannot explode even with a high learning rate.

**9. 🟢 What must a PyTorch `Dataset` implement and what does `DataLoader` add?**
`__len__` (number of samples) and `__getitem__` (return one sample and its label). `DataLoader` batches, shuffles each epoch (use it for training, not validation) and loads in parallel worker processes. Also remember that broadcasting can silently turn a $(B,1)-(B,)$ subtraction into a $(B,B)$ tensor.

## D2. Optimization landscape

**10. 🟡 Are local minima the main problem when training deep networks?**
No. Many minima are equivalent copies of one function, empirical studies show that most local minima have loss and generalization close to the global minimum, and the straight path from a random init to a trained solution usually has no barrier. The real obstacles are saddle points and flat regions, and ill-conditioned curvature that makes the gradient point in a poor direction. [Notes ch. 6](./pdf_notes/fundamentals_of_dl/06_beyond_gradient_descent.md)

**11. 🟡 What is model identifiability and how many equivalent parameter settings does a layer have?**
Permuting the $n$ units of a hidden layer (and the matching columns of the next weight matrix) leaves the function unchanged, so a layer has $n!$ equivalent settings and an $l$-layer net $(n!)^l$. For ReLU, scaling a unit's incoming weights and bias by $k>0$ and its outgoing weights by $1/k$ also preserves the function. These minima behave identically on all data, so they are harmless; only *spurious* minima (higher error than the global one) matter. Verified in [14_loss_landscape_and_momentum.py](../concepts_code/14_loss_landscape_and_momentum.py).

**12. 🟡 Describe the linear-interpolation experiment between initial and final weights.**
Evaluate the loss at $\theta_\alpha=\alpha\theta_f+(1-\alpha)\theta_i$ for $\alpha$ from 0 to 1 (and beyond). For many practical networks the loss decreases smoothly without hills, indicating that gradient descent is not blocked by bad local minima on that path. In PyTorch use two `state_dict`s (`copy.deepcopy` to avoid aliasing) and `load_state_dict` for each $\alpha$.

**13. 🔴 Why are saddle points far more common than local minima in high dimensions?**
A critical point is a minimum only if the curvature is positive along all $d$ eigen-directions of the Hessian. If each direction is roughly equally likely to be positive or negative, the probability of a minimum falls exponentially in $d$ (about $2^{-d}$; the book's coarse argument uses $3^{-d}$), while mixed-sign points (saddles) dominate. SGD noise and momentum usually escape them; pure Newton-type methods are attracted to them. [DL_MATH §16](./DL_MATH.md#16-curvature-the-hessian-and-why-plain-gradient-descent-struggles)

**14. 🔴 Use the Hessian to explain why a gradient step can fail.**
Expanding $E(\theta-\epsilon\mathbf g)\approx E-\epsilon\mathbf g^\top\mathbf g+\tfrac12\epsilon^2\mathbf g^\top H\mathbf g$: the last term (curvature along the gradient) can outweigh the first, so a step that looks downhill overshoots. The best step is $\epsilon^*=\mathbf g^\top\mathbf g/\mathbf g^\top H\mathbf g$. With a large ratio $\lambda_{\max}/\lambda_{\min}$ (ill-conditioning), the stable learning rate is capped at $2/\lambda_{\max}$ while progress along the flat direction is slow, which produces the characteristic zig-zag.

**15. 🟡 Write the momentum update and explain its effect.**
$\mathbf v_i=m\mathbf v_{i-1}-\epsilon\mathbf g_i$, $\theta_i=\theta_{i-1}+\mathbf v_i$. Velocity is an exponentially weighted memory of gradients: components that keep their sign add up, components that oscillate cancel. This damps the zig-zag and speeds up traversal of flat regions. Because the effective step grows (up to $1/(1-m)$), a smaller learning rate is often needed.

**16. 🟡 Why are second-order methods rarely used in deep learning?**
The Hessian has $d^2$ entries ($d$ = millions of parameters), inverting it costs $O(d^3)$, it is noisy under minibatching, and Newton steps are attracted to saddle points because they divide by negative curvature. Approximations (conjugate gradient, L-BFGS) exist and L-BFGS is in `torch.optim`, but first-order methods with momentum or adaptive rates dominate.

**17. 🟡 What is the book's view on choosing an optimizer?**
There is no consensus on a universal best; popular choices are minibatch SGD with momentum, RMSProp, Adam and AdaDelta, and you should try a few. More importantly, most advances came from architectures that are easier to optimize (convolutions, skip connections, normalization, attention) rather than from fancier optimizers.

## D3. CNNs, representations and sequences

**18. 🟢 Why do plain fully connected networks not scale to images?**
Parameter count explodes (a $256\times256\times3$ image into 1,000 hidden units is about 200 million weights), the layer ignores spatial locality and has no translation equivariance, so it needs vastly more data. Convolutions use small local filters with shared weights.

**19. 🟡 How does weight sharing work in training and why does it help?**
Every position of a filter uses the same weights, so the gradient for a shared weight is the sum of the gradients over all positions where it is used. Fewer parameters, built-in translation equivariance, and a feature detector that works anywhere in the image.

**20. 🟡 When would you choose group normalization over batch normalization?**
When batches are tiny or memory-limited (high-resolution images, detection, video): BN statistics become noisy and BN's cost grows with batch size. Group norm normalizes groups of channels within each sample, independent of the batch, and LayerNorm is the one-group special case. BN, however, gave the book's MNIST CNN about a 6x speed-up (over 80,000 minibatches without BN versus just over 14,000 with it to reach 90%).

**21. 🟡 What is the degradation problem and how do skip connections address it?**
Stacking more plain layers gave *higher training error* in very deep nets, which is an optimization failure, not overfitting (extra identity layers could match the shallow net). A skip connection computes $F(x)+x$, so the identity is easy to represent, adds no parameters, and gives gradients a direct path; each block learns a residual. Dimensions must match to add.

**22. 🔴 Explain the losses in neural style transfer.**
Optimize the pixels of the generated image. Content loss: squared difference between feature maps of the photo and the generated image at a deep layer. Style loss: squared difference between **Gram matrices** $G=FF^\top$ (correlations between feature maps, summed over positions) of the artwork and the generated image over several layers, weighted and added to the content loss. Gram matrices discard spatial layout, keeping texture statistics. [DL_MATH §18](./DL_MATH.md#18-gram-matrices-and-neural-style-transfer)

**23. 🟡 PCA vs an autoencoder?**
PCA projects onto the top eigenvectors of the covariance: linear, closed-form, orthogonal axes. An autoencoder learns a nonlinear encoder and decoder by gradient descent on reconstruction loss and can capture structure PCA cannot (e.g. concentric circles with equal variance in all directions). A linear autoencoder with MSE spans the same subspace as PCA.

**24. 🟡 How do denoising and sparse autoencoders improve on the plain one?**
Denoising: corrupt the input, reconstruct the clean version, so the code cannot just copy the input and becomes robust to noise. Sparse: penalize activations so each input uses few code units, giving more interpretable, closer to one-feature-per-unit codes and preventing a trivial copy when the code is wider than the input.

**25. 🟡 How does skip-gram with noise-contrastive training avoid a full softmax?**
The encoder is an embedding lookup. Instead of predicting a distribution over the whole vocabulary, a binary classifier compares the target's embedding with the true context word (positive) and a few randomly sampled non-context words (negatives). The cost depends on the number of negatives rather than the vocabulary size. CBOW (predict the target from the context) works better on small data; skip-gram handles rare words well.

**26. 🔴 Show why a simple RNN struggles with long-range dependencies.**
For $h^t=f(w_{in}i^t+w_{rec}h^{t-1})$ and $\lvert f'\rvert\le1$, the chain rule gives $\lvert\partial h^t/\partial i^{t-k}\rvert\le\lvert w_{rec}\rvert^{k-1}\lvert w_{in}\rvert$. With small weights this decays exponentially in $k$; with large weights it can explode. LSTMs add an additively updated memory cell controlled by keep, write and output gates, which lets gradients survive many steps. [DL_MATH §10](./DL_MATH.md#10-rnn-and-lstm-equations)

**27. 🟡 Why use beam search instead of greedy decoding, and what is global normalization?**
Greedy picks the locally best action and cannot undo early mistakes (the garden-path sentence "The complex houses married and single soldiers..."). Beam search keeps the $b$ best hypotheses: expand each by every action, then prune to the top $b$. Global normalization (Andor et al.) normalizes scores over entire action sequences rather than per step, avoiding label bias and matching the beam-search objective. [Diagram 39](./DL_DIAGRAMS.md#39-beam-search-expand-and-prune)

## D4. Generative models and interpretability

**28. 🔴 What is the optimal discriminator in a GAN and what does it imply at equilibrium?**
For fixed $G$, maximizing $p_{data}\log D+p_g\log(1-D)$ pointwise gives $D^*(x)=p_{data}(x)/(p_{data}(x)+p_g(x))$ (a Bayes-rule posterior that $x$ is real, with equal priors). At the optimum $p_g=p_{data}$, so $D^*=\tfrac12$ everywhere: the discriminator cannot tell real from fake. [DL_MATH §15](./DL_MATH.md#15-gan-minimax-objective)

**29. 🔴 Why can we sample with Langevin dynamics without knowing the normalizing constant?**
Langevin steps use only the score $\nabla_x\log p(x)$, and $\nabla_x\log\big(q_\theta(x)/Z(\theta)\big)=\nabla_x\log q_\theta(x)$ because $Z(\theta)$ does not depend on $x$. So an unnormalized model (or a network trained to output the score by denoising score matching) is enough. The added Gaussian noise term $\sqrt{2\eta}\,\epsilon$ prevents collapse to a single mode. [DL_MATH §20](./DL_MATH.md#20-score-functions-langevin-dynamics-and-denoising-score-matching)

**30. 🟡 Why can permutation importance and partial dependence plots mislead?**
Permutation importance: if two features are strongly correlated (two nearby temperature sensors), shuffling one leaves the other to carry the signal, so both look unimportant; permute them together or drop one. Partial dependence assumes the plotted features are independent of the rest and averages over unrealistic "franken-samples" the model never saw; it is also only readable for one or two features. [15_interpretability_permutation_and_pdp.py](../concepts_code/15_interpretability_permutation_and_pdp.py)

## D5. Reference notebooks and book depth

**31. 🟢 Why does `Embedding(10000, 128) -> SimpleRNN(128) -> Dense(1)` have 1.31M parameters, and where do most of them live?**
The embedding table alone has $10{,}000 \times 128 = 1{,}280{,}000$ parameters (**97.5%** of the 1,313,025 total), while `SimpleRNN(128)` has only $128(128+128+1)=32{,}896$ and `Dense(1)` has $129$. That is why text models with large vocabularies overfit quickly without dropout, weight decay, or pretrained embeddings. [REFERENCE_NOTEBOOKS_DEEP_DIVE §1.2](./REFERENCE_NOTEBOOKS_DEEP_DIVE.md#12-imdb-sentiment-analysis-simplernn)

**32. 🟢 Why should you avoid `to_categorical` on a next-word language model's targets?**
One-hot encoding $N$ targets over vocabulary $V$ allocates an $N \times V$ float matrix (for *Hamlet*: $25{,}732 \times 4{,}818 \times 4\text{ B} \approx 473\text{ MB}$). Using `sparse_categorical_crossentropy` (Keras) or `nn.CrossEntropyLoss` (PyTorch) takes integer class IDs directly (~0.20 MB) and computes the exact same loss and gradients. [REFERENCE_NOTEBOOKS_DEEP_DIVE §2.2](./REFERENCE_NOTEBOOKS_DEEP_DIVE.md#22-the-to_categorical-memory-explosion-in-hamlet)

**33. 🟡 What goes wrong with `word_index.get(w, 2) + 3` when encoding user text for Keras IMDB?**
Two bugs: unknown words return `2` and become `2 + 3 = 5` (a real common word instead of the reserved `<OOV>` ID `2`), and rare known words with index $\ge 9{,}997$ become $\ge 10{,}000$, crashing `Embedding(10000, 128)`. Map any missing word or any `idx + 3 >= num_words` directly to `2`. [REFERENCE_NOTEBOOKS_DEEP_DIVE §3](./REFERENCE_NOTEBOOKS_DEEP_DIVE.md#3-imdb-index-offset-and-the-oovvocab-overflow-bug)

**34. 🟡 Why does greedy `argmax` next-word decoding loop, and how do temperature and top-$k$ fix it?**
Greedy decoding always picks the single highest-probability token, so small language models cycle on common phrases. Dividing logits by temperature $T$ controls entropy ($T<1$ sharper, $T>1$ flatter), and top-$k$ sampling restricts sampling to the $k$ most likely tokens so rare nonsense tokens are never drawn. [REFERENCE_NOTEBOOKS_DEEP_DIVE §4](./REFERENCE_NOTEBOOKS_DEEP_DIVE.md#4-next-word-decoding-greedy-argmax-vs-temperature-and-top-k)

**35. 🟢 Why is `Test MAE = 50,167` on `EstimatedSalary` in `Churn_Modelling.csv` a useful sanity check?**
`EstimatedSalary` in that synthetic dataset is nearly $\text{Uniform}(0, 200{,}000)$, whose constant-median baseline (`100,000`) already has MAE $= 50{,}000$. Matching the dummy baseline tells you the other columns carry almost no signal for salary—always compare regression error to a trivial baseline. [REFERENCE_NOTEBOOKS_DEEP_DIVE §1.1](./REFERENCE_NOTEBOOKS_DEEP_DIVE.md#11-tabular-ann-churn-classifier-and-salary-regressor)

**36. 🟢 What is the Delta Rule in the book's Fast-Food Problem?**
For a linear neuron $\hat y = w^\top x$ with squared error, each weight update is $\Delta w = \eta\,\frac{1}{N}\sum_i (y_i - \hat y_i) x_i$: nudge each item's estimated price in proportion to the receipt error and how many servings of that item were bought. [Ch. 04 notes](./pdf_notes/fundamentals_of_dl/04_training_feedforward_networks.md#worked-example-the-fast-food-problem--delta-rule)

**37. 🟡 Why does Group Normalization outperform BatchNorm at batch size 1 or 2?**
BatchNorm estimates mean and variance across the batch dimension $N$, which becomes noisy or undefined when $N$ is tiny (e.g. high-res object detection or 3-D scans). GroupNorm splits the $C$ channels of each single image into $G$ groups and normalizes over $(C/G, H, W)$, so its statistics do not depend on $N$ at all. [Ch. 07 notes](./pdf_notes/fundamentals_of_dl/07_convolutional_neural_networks.md#group-normalization--visualizing-cnn-learning)

**38. 🟡 How does a sparse autoencoder prevent an over-complete hidden layer from learning the identity?**
It adds $\beta\sum_j \mathrm{KL}(\rho \,\|\, \hat\rho_j)$ to the reconstruction loss, forcing each hidden unit's average activation $\hat\rho_j$ toward a small target $\rho$ (e.g. $0.05$). Most units must stay off for any given input, forcing specialized part detectors. [Ch. 08 notes](./pdf_notes/fundamentals_of_dl/08_embeddings_and_representation_learning.md#sparse-autoencoder-kl-penalty)

**39. 🔴 What is the optimal GAN discriminator $D^*(x)$, and what divergence does the generator end up minimizing?**
For fixed $p_g$, $D^*(x) = \frac{p_{\text{data}}(x)}{p_{\text{data}}(x) + p_g(x)}$. Substituting $D^*$ into the minimax value function gives $2\,\mathrm{JSD}(p_{\text{data}} \,\|\, p_g) - \log 4$, so an ideal generator minimizes the Jensen-Shannon divergence and reaches $p_g = p_{\text{data}}$ with $D^*(x) = \tfrac{1}{2}$. [Ch. 10 notes](./pdf_notes/fundamentals_of_dl/10_generative_models.md#key-derivations-from-the-chapter)

**40. 🔴 Why do score-based models train with a ladder of noise levels $\sigma_1 > \dots > \sigma_L$?**
In low-density regions between separated modes, data is scarce so the estimated score is inaccurate and plain Langevin dynamics cannot cross between modes with the right relative weights. Large noise $\sigma_1$ bridges the modes to establish global weights, and annealing down to small $\sigma_L$ sharpens the samples. [Ch. 10 notes](./pdf_notes/fundamentals_of_dl/10_generative_models.md#key-derivations-from-the-chapter)

---

## D6. From a 2020 interview Q&A compilation

Questions 214–237. They come from the Deep Learning section and the deep-learning questions in the Miscellaneous section of a 2020 data-science interview compilation. Questions the repo already answers well (epochs and batches, dropout, BatchNorm vs LayerNorm, warmup, 3×3 stacks, GRU vs LSTM, Transformers vs RNNs, mode collapse, inference speed-ups) are not repeated. Where the 2020 answers are outdated or wrong, the answer below says so. Claims marked "checked in script 19" are verified by [concepts_code/19_interview_qa_pdf_verified.py](../concepts_code/19_interview_qa_pdf_verified.py).

**214. 🟢 What is a Boltzmann machine, and how is a restricted Boltzmann machine different?**
A Boltzmann machine is a network of stochastic binary units. Each unit is on or off with a probability set by a sigmoid of its weighted inputs, and the network defines an energy over its visible and hidden units, $E(\mathbf v, \mathbf h) = -\mathbf a^\top\mathbf v - \mathbf b^\top\mathbf h - \mathbf v^\top W \mathbf h - \mathbf v^\top U \mathbf v - \mathbf h^\top V \mathbf h$. A general Boltzmann machine allows connections within a layer, which makes sampling slow. A restricted Boltzmann machine (RBM) drops those within-layer connections, so the hidden units are independent given the visible units and vice versa, and training with contrastive divergence becomes practical. Stacked RBMs were used for layer-wise pretraining around 2006–2012. They are mostly of historical interest now: modern networks train end to end with good initialization, ReLU-family activations and normalization. One correction to older notes: a two-layer picture with no within-layer links describes an RBM, not a general Boltzmann machine. Unlike an MLP, which is a directed feed-forward network that maps inputs to outputs, a Boltzmann machine has symmetric, undirected connections and learns a probability distribution over its visible units, usually without labels: $P(\mathbf v,\mathbf h)=e^{-E(\mathbf v,\mathbf h)}/Z$, where $Z$ is the normalising constant. Lower-energy configurations are therefore more probable. A trained Boltzmann machine can generate samples or learn features; it is not primarily a tool for optimising the weights of another model.

**215. 🟡 Can every neuron in a hidden layer share one bias?**
You can, but it is almost never a good idea. The bias sets each neuron's threshold, $z_j = \mathbf w_j^\top \mathbf x + b_j$. Giving every neuron the same $b$ forces them all to share one threshold, so they can differ only through their weights, and the layer loses flexibility. The usual design is one bias per neuron (a bias vector). The useful exception is a convolution: one filter slides over every spatial position, so it uses one bias per output channel, shared across positions. That is weight sharing by design, not a restriction on what each feature detector can learn. Checked in script 19: a linear layer with 4 inputs and 8 outputs has 8 biases, and a conv layer with 8 output channels has 8 biases, one per channel.

**216. 🟡 What happens if all weights are initialized to the same value, not necessarily zero?**
The neurons in a layer stay identical for the whole of training. If two neurons start with the same incoming weights and the same bias, they compute the same output, receive the same gradient, and get the same update, so they remain copies of each other. This holds when their outgoing weights are equal too; if the next layer weighs them differently, their gradients can differ and the symmetry can break. The layer behaves as if it had one neuron, which is a symmetry problem, not just a zero problem. Initializing to zero is the special case where the copies also pass on no signal. The fix is random initialization that breaks symmetry, with the scale chosen for the activation: Xavier/Glorot for tanh-like activations, Kaiming/He for ReLU-family activations. "Random values very close to zero" is not enough on its own, because the variance has to match the fan-in. Checked in script 19: with identical weights, the hidden units of a layer have identical gradients after training steps; with random weights they do not. See [B2 Q7](#b2-initialization-and-gradient-flow).

**217. 🟢 What is the difference between valid and same padding, and what if the filter is larger than the input?**
For input size $n$, kernel $k$, padding $p$ and stride $s$, the output size is $\left\lfloor (n + 2p - k)/s \right\rfloor + 1$. **Valid** padding means $p = 0$, so the output shrinks to $n - k + 1$ (stride 1). **Same** padding chooses $p$ so the output keeps the input size when the stride is 1; for an odd kernel that is $p = (k-1)/2$. If the kernel is larger than the input, valid convolution is undefined: a $7\times7$ filter on a $5\times5$ input gives $5 - 7 + 1 = -1$. Padding fixes it. With $p = 1$ the padded input is $7\times7$ and the output is $1\times1$; with same padding, $p = 3$ and the output is $5\times5$. Frameworks do allow a kernel larger than the input once padding is added. Checked in script 19 with `nn.Conv2d`. See [Math §9](./DL_MATH.md#9-convolution-arithmetic).

**218. 🟡 What information is in an LSTM's hidden state and its cell state?**
The cell state $\mathbf c_t$ is the memory that runs along the sequence. It is updated additively, $\mathbf c_t = \mathbf f_t \odot \mathbf c_{t-1} + \mathbf i_t \odot \tilde{\mathbf c}_t$, so information can be carried forward with little change when the forget gate is near 1. The hidden state is the exposed output, $\mathbf h_t = \mathbf o_t \odot \tanh(\mathbf c_t)$: the output gate decides how much of the cell to reveal at this step, and $\mathbf h_t$ is what the next layer and the next step's gates see. So the cell holds the longer-term memory, and the hidden state is a gated, squashed view of it. Saying the hidden state "stores everything so far" and the cell "stores what may be needed later" reverses the usual description. A GRU has no separate cell state. See [Diagram 11](./DL_DIAGRAMS.md#11-lstm-cell) and [Diagram 45](./DL_DIAGRAMS.md#45-lstm-cell-state-vs-hidden-state).

**219. 🟢 How many parameters does an LSTM layer have?**
An LSTM has four gates (input, forget, candidate, output), and each gate has an input weight matrix $m \times h$, a recurrent matrix $h \times h$ and a bias, where $m$ is the input size and $h$ the hidden size. With one bias per gate the count is $4\,(mh + h^2 + h)$. PyTorch and Keras store two bias vectors per gate (input bias and recurrent bias), so the count is $4\,(mh + h^2 + 2h)$. A GRU has three gates, so its count is three quarters of the LSTM count. Checked in script 19 against `nn.LSTM` and `nn.GRU`. For a one-hot word input, $m$ is the vocabulary size, so the input matrices $4mh$ dominate when the vocabulary is large; an embedding layer before the LSTM avoids that.

**220. 🟡 What problems does ReLU have?**
Three common ones. (1) **Dying ReLU:** a unit whose pre-activation is negative for every input outputs 0 and has zero gradient, so it can stop learning for good. Leaky ReLU, PReLU, ELU and GELU keep a small or smooth gradient on the negative side. (2) **Unbounded positive side:** ReLU does not saturate for positive inputs, which helps gradients but means activations can grow large, so exploding activations are possible and are handled by normalization, initialization and gradient clipping. (3) **Outputs are not zero-centred:** ReLU outputs are non-negative, so their mean is positive. Batch normalization after the layer re-centres and rescales them; subtracting a constant such as 0.5 is only a rough patch. Checked in script 19: a unit pushed negative for all inputs gets zero gradient, while Leaky ReLU still gets a gradient.

**221. 🟡 Are CNNs translation-invariant?**
Not exactly. A convolution is **translation-equivariant**: shifting the input shifts the feature map by the same amount, because the same filter is applied at every position. It is not invariant, since the output moves. Pooling, strided convolutions and global pooling then throw away some position information, which gives limited, local invariance. CNNs are not invariant to rotation or scale either, which is why augmentation is used. Older answers that say convolutions give "built-in translation invariance" blur equivariance and invariance. Checked in script 19: shifting an input by one pixel shifts the convolution output by one pixel.

**222. 🟡 Why do segmentation networks use an encoder-decoder structure?**
Segmentation needs a label for every pixel, so the output must have the input's spatial size. The encoder is a CNN that downsamples, trading resolution for a large receptive field and semantic features. The decoder upsamples those features back to full resolution, with transposed convolutions, interpolation or unpooling. Skip connections from encoder stages to the matching decoder stages (as in U-Net) bring back fine spatial detail that downsampling lost, which sharpens boundaries. Classification can end at the encoder with global pooling; segmentation cannot.

**223. 🟡 What is non-maximum suppression, and where is it used?**
Object detectors propose many overlapping boxes for the same object. NMS keeps the box with the highest confidence, removes other boxes of the same class whose overlap (IoU) with it is above a threshold, and repeats with the next highest remaining box. It is a post-processing step in detectors such as Faster R-CNN, YOLO and SSD. Variants include soft-NMS, which lowers the scores of overlapping boxes instead of deleting them, and class-agnostic NMS. Some newer detectors are trained to predict one box per object and drop NMS.

**224. 🟡 What is a Feature Pyramid Network?**
An FPN builds feature maps at several scales so that objects of different sizes are detected well. The bottom-up path is the backbone CNN, whose deeper maps are semantically strong but low resolution. The top-down path upsamples the deepest map and adds it, through lateral $1\times1$ convolutions, to the higher-resolution map from the matching backbone stage. Each level of the resulting pyramid is used for detection, with small objects on the high-resolution levels and large objects on the coarse levels. It improves small-object detection without running the image at several scales.

**225. 🟡 What is the difference between hard and soft parameter sharing in multi-task learning?**
In **hard** sharing, tasks share the same hidden layers and each task has its own output head; the shared weights are updated from the sum of the task losses. It is the usual default and reduces overfitting when tasks are related. In **soft** sharing, each task has its own model, and a penalty keeps the corresponding weights of the different models close, for example an $\ell_2$ distance between them. Soft sharing does not mean "train one task at a time": training tasks separately is just separate single-task learning, with no sharing at all. See [Diagram 46](./DL_DIAGRAMS.md#46-hard-vs-soft-parameter-sharing).

**226. 🟡 How do static embeddings differ from contextual embeddings?**
Static embeddings (word2vec, GloVe, fastText) give each word type one vector, whatever the sentence. "Bank" has the same vector for a river bank and a bank account. Contextual embeddings (ELMo, BERT and later Transformers) compute a vector for each occurrence from the surrounding words, so the two senses get different vectors. Static embeddings can be trained on your own corpus with word2vec or GloVe, and pretrained ones can be loaded and fine-tuned; saying they cannot be adapted to a domain is wrong. Contextual models are pretrained and then fine-tuned or used as feature extractors. See [Diagram 47](./DL_DIAGRAMS.md#47-static-vs-contextual-word-embeddings).

**227. 🟢 What is summed to form a BERT input representation?**
For each token, BERT adds three learned embeddings: the **token** embedding, a **segment** embedding that marks sentence A or sentence B, and a **position** embedding. The sum is then passed through LayerNorm and dropout before the encoder. The segment embedding exists because BERT was pretrained with next-sentence prediction on pairs of segments. GPT uses token plus position embeddings and no segment embedding, because it reads one continuous stream. Later models such as RoBERTa dropped next-sentence prediction.

**228. 🟡 How do ELMo, GPT and BERT differ in how they read context?**
**ELMo** trains two separate LSTM language models, left-to-right and right-to-left, and concatenates their hidden states. Each direction only sees one side, so the combination is sometimes called shallowly bidirectional. **GPT** is a Transformer decoder trained as a left-to-right language model, so each token attends only to earlier tokens. **BERT** is a Transformer encoder trained with masked language modeling, so each token attends to both sides at once; that is deep bidirectionality. For classification and extraction, bidirectional context usually helps; for generation, a left-to-right model is the natural fit.

**229. 🟡 What is a masked language model?**
Some input tokens are replaced (in BERT, 15% are chosen, and of those most become `[MASK]`, some a random token, some stay the same), and the model predicts the original tokens from both the left and the right context. Because it sees both sides, it learns representations suited to understanding tasks such as classification, extraction and question answering. It differs from a causal language model, which predicts the next token from the left context only and is suited to generation. Next-sentence prediction was a separate BERT objective on sentence pairs, not part of the masking itself.

**230. 🟢 What is perplexity?**
Perplexity is the exponential of the average negative log-likelihood per token: $\mathrm{PPL} = \exp\!\left(-\frac{1}{N}\sum_{i=1}^{N}\log p(x_i \mid x_{<i})\right)$. It can be read as the average number of equally likely choices the model is deciding among at each step. Lower is better: a model that assigns high probability to the observed text has low perplexity. It depends on the tokenizer and the test set, so compare perplexities only when both are the same. Checked in script 19: a uniform model over $V$ tokens has perplexity $V$.

**231. 🟡 What are permutation language modeling and relative positional embeddings?**
**Permutation language modeling** (XLNet) predicts tokens in a random factorization order while keeping the original word order in the input, using two-stream attention so a token does not see its own content when predicting itself. It keeps autoregressive training but lets each prediction use context from both sides, avoiding BERT's `[MASK]` tokens, which never appear at fine-tuning time. **Relative positional embeddings** (Transformer-XL) encode the distance between two tokens instead of each token's absolute position, and Transformer-XL also reuses hidden states from the previous segment so it can model dependencies longer than one segment. Absolute sinusoidal or learned positions tie a representation to a fixed index, which is awkward across segment boundaries.

**232. 🟡 How did GPT-2 differ from GPT, and how does ALBERT reduce BERT's parameters?**
GPT-2 moved LayerNorm to the input of each sub-block (pre-norm), added a LayerNorm after the last block, changed initialization so residual weights are scaled by $1/\sqrt{N}$ for $N$ residual layers, and used a larger vocabulary and context. Pre-norm makes deep stacks easier to train. **ALBERT** cuts parameters in two ways: it factorizes the embedding matrix into a small vocabulary-to-embedding projection and an embedding-to-hidden projection, and it shares all parameters across layers. Sharing lowers the parameter count and acts as a regularizer; ALBERT v2 dropped dropout. It does not remove the computation: every layer is still run, so training and inference time stay roughly that of a model with the same depth and width. Parameter count and compute are different things.

**233. 🟡 Which training tricks did ULMFiT introduce for fine-tuning language models?**
ULMFiT pretrains an LSTM language model on a large corpus, fine-tunes that language model on the target task's text, then adds a classifier and fine-tunes the whole model. Its tricks: **discriminative fine-tuning** (lower layers get smaller learning rates than higher layers), **slanted triangular learning rates** (a short linear warmup, then a longer linear decay), and **gradual unfreezing** (unfreeze the top layer first, then lower layers one at a time). It also used dropout variants suited to LSTMs. The same ideas carried over to Transformer fine-tuning: small learning rates, warmup, and sometimes gradual unfreezing.

**234. 🟡 How do you evaluate a GAN?**
There is no single agreed metric, because a GAN does not give a likelihood. Common choices: **Inception Score**, which rewards samples a classifier labels confidently and with variety, but ignores the real data distribution; **FID**, which compares the mean and covariance of Inception features of real and generated images, and is the usual default, though it depends on the feature network and sample size; **precision and recall** for generative models, which separate sample quality from coverage of the data modes; and a **classifier two-sample test**, which trains a classifier to tell real from generated samples and is near chance when they match. Human judgement is the reference for perceptual quality but is expensive. Report more than one metric, and look at samples.

**235. 🔴 Why can a very good discriminator stop the generator from learning?**
If the discriminator separates real and generated samples almost perfectly, its output is nearly constant on the generated samples, so the gradient it passes back to the generator is tiny. With the original minimax generator loss, $\log(1 - D(G(z)))$, the gradient vanishes when $D$ confidently rejects fakes. The non-saturating loss, $-\log D(G(z))$, has a larger gradient in that region, which is why it is used in practice. The Wasserstein loss replaces the classifier objective with an estimate of the Earth-Mover distance, which gives useful gradients even when the critic is trained well, provided the critic is constrained (weight clipping or a gradient penalty). Checked in script 19: for a fake the discriminator scores near 0, the non-saturating gradient is much larger than the minimax gradient. See [B8 Q44](#b8-generative-models).

**236. 🟡 What are conditional GANs, CycleGAN, progressive growing and super-resolution GANs?**
A **conditional GAN** feeds a label or other condition to both generator and discriminator, so you can ask for a specific class; it models $p(x \mid y)$ instead of $p(x)$. **Image-to-image translation** conditions on an input image, for example turning a sketch or segmentation map into a photo (pix2pix, which needs paired data). **CycleGAN** learns mappings between two domains without paired examples, using a cycle-consistency loss: translating to the other domain and back should recover the original image. **Progressive growing** starts with low-resolution images and adds layers that raise the resolution during training, which stabilizes training and reaches high resolutions. **Super-resolution** GANs take a low-resolution image and produce a higher-resolution one, adding plausible detail. See [Diagram 48](./DL_DIAGRAMS.md#48-gan-variants-by-what-conditions-the-generator).

**237. 🟡 Why can't you judge GAN training by the generator's loss?**
The generator's loss measures how well it fools the current discriminator, and the discriminator keeps changing. The generator loss can rise while the images get better, because the discriminator improved, and it can fall while quality stalls. So the loss curves do not reliably show progress or tell you which checkpoint is best. Track sample quality with FID or another metric, inspect samples, and watch for mode collapse by checking diversity. Other common GAN failures are oscillation without convergence, a discriminator that overpowers the generator, and sensitivity to hyperparameters.


## D7. Diffusion training, LoRA/PEFT and experiment tracking

Questions 238–243, added with the review-suggestion round: the DDPM demo, the LoRA lab, MLflow tracking and the spam capstone.

**238. 🟡 How does a DDPM train, and what does the noise-prediction loss compute?**
A DDPM defines a fixed forward process that gradually turns data into noise: $x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon$ with $\epsilon \sim \mathcal N(0, I)$. Training samples a data point, a random step $t$ and noise $\epsilon$, builds $x_t$ in one step, and trains a network $\epsilon_\theta(x_t, t)$ to predict the noise that was added. The loss is the mean squared error $\|\epsilon - \epsilon_\theta(x_t, t)\|^2$. It is a plain regression loss, which is one reason diffusion training is more stable than the adversarial game in a GAN. The time step is given to the network, usually through a sinusoidal embedding, so one network handles every noise level. [Diffusion notes](./DIFFUSION_MODELS.md#hands-on-train-a-tiny-ddpm-on-2-d-data) · [Script 20](../concepts_code/20_ddpm_toy.py)

**239. 🟡 How does ancestral sampling generate data in a DDPM, and why is it slow?**
Sampling starts from pure noise $x_T \sim \mathcal N(0, I)$ and applies the learned reverse step repeatedly down to $x_0$: $x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\, \epsilon_\theta(x_t, t)\right) + \sigma_t z$. Each step removes a little of the predicted noise and adds a smaller amount of fresh noise, except at the last step. It is slow because the steps are sequential: a sample needs one network evaluation per step, often hundreds or a thousand. Faster samplers (DDIM, DPM-Solver), distillation and latent diffusion reduce that cost. Predicting the noise is equivalent to estimating the score, which connects DDPM to score-based models. [Diagram 49](./DL_DIAGRAMS.md#49-ddpm-forward-noising-training-and-ancestral-sampling)

**240. 🟢 What is LoRA, and how many parameters does it train?**
LoRA freezes a pretrained weight matrix $W \in \mathbb R^{d \times k}$ and learns a low-rank update $W + \frac{\alpha}{r} BA$, where $B \in \mathbb R^{d \times r}$, $A \in \mathbb R^{r \times k}$ and $r \ll \min(d, k)$. Only $A$ and $B$ are trained, so each adapted matrix adds $r(d + k)$ parameters instead of $dk$. $B$ starts at zero, so training begins from the pretrained model. After training the update can be merged into $W$, so inference has no extra latency. In the lab, LoRA with $r = 8$ on the `c_attn` projections of distilgpt2 trains 147,456 parameters, 0.18% of 82,060,032. [LoRA lab](../LLM_PEFT_Exercise/README.md) · [Diagram 50](./DL_DIAGRAMS.md#50-lora-frozen-weights-plus-a-low-rank-update)

**241. 🟡 How would you evaluate an instruction-tuned small language model beyond training loss?**
Use a held-out set that differs from training in a meaningful way, for example unseen inputs, and report more than one metric. **Perplexity on the answer tokens** shows whether the model assigns higher probability to correct answers; it can improve even when generated answers are still wrong. **Exact match** after greedy decoding measures whether the generated answer is exactly right, but it is strict about formatting. Per-task exact match shows which instructions were learned. For open-ended answers, exact match is not meaningful; a fixed **LLM-as-judge rubric** (for example 2 correct, 1 partly correct, 0 wrong) with spot checks by hand is an option. In the lab, held-out answer perplexity fell from 4276.44 before training to 26.52 after LoRA, while exact match rose from 0.000 to 0.208, so the model learned the format before it reliably produced exact answers. [LoRA lab](../LLM_PEFT_Exercise/README.md#measured-results-cpu-4-epochs-seed-0)

**242. 🟢 What should an experiment tracker record, and why use one?**
Record **parameters** fixed before the run (learning rate, batch size, seed, architecture, LoRA rank), **metrics** over time (loss per epoch, validation metrics), **artifacts** (plots, confusion matrices, predictions, configs) and the **model or adapter** produced. Then runs can be compared, reproduced and explained later. In this repo, MLflow logs to a local SQLite file, and `mlflow ui --backend-store-uri sqlite:///mlflow.db` shows the runs side by side. Log the seed and split too, otherwise two runs may differ for reasons you did not change. [Experiment tracking](./EXPERIMENT_TRACKING.md) · [Diagram 51](./DL_DIAGRAMS.md#51-experiment-tracking-loop)

**243. 🟡 In the spam capstone, why tune the decision threshold on validation data, and why compare against a simple baseline?**
A classifier outputs a probability, and 0.5 is not always the best cut-off, especially with imbalanced classes such as 13% spam. Choosing the threshold on validation data and then applying it once to the test set avoids tuning on the test set. In the capstone the frozen DistilBERT model chose 0.90 and the LoRA model 0.05, and at 0.5 the frozen model's spam F1 was 0.9196 instead of 0.9619 at its tuned threshold. A simple baseline such as TF-IDF with logistic regression shows whether the larger model is worth its cost: it reached spam F1 0.9320, close to the DistilBERT variants at about 0.962, with far fewer trainable parameters. Also report precision, recall, F1 and PR-AUC, because accuracy is high for any model that predicts "ham" on most messages. [Capstone](../Capstone_Spam_LoRA/README.md) · [Diagram 52](./DL_DIAGRAMS.md#52-capstone-sms-spam-classifier-pipeline)

## Counts

| Part | Sections | Questions answered |
|---|---|---|
| A: existing bank (previously unanswered) | 9 | 73 |
| B: new gap questions | 11 | 60 |
| C: math, coding, scenarios, recent topics | 4 | 40 |
| D: from Fundamentals of Deep Learning & reference notebooks | 5 | 40 |
| D6: from a 2020 interview Q&A compilation | 1 | 24 |
| D7: diffusion training, LoRA/PEFT and experiment tracking | 1 | 6 |
| **Total** | | **243** |

*Last updated: 2026-12-14*

---

<!-- footnav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · ← Prev: [Diagrams](./DL_DIAGRAMS.md) · Next: [Resources](./RESOURCES.md) →
<!-- /footnav -->
