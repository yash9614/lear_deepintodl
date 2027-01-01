# Must-Answer in 2 Weeks: Interview Shortlist

<!-- nav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · [Interview Q&A](./DL_INTERVIEW_QUESTIONS.md) · [Mock interviews](./MOCK_INTERVIEWS_30MIN.md)
<!-- /nav -->

The full [Interview Q&A](./DL_INTERVIEW_QUESTIONS.md) has 243 questions, which is too many to revise in a fortnight. This shortlist picks **50 of them**: the questions that come up most often and that the others build on. Each entry links to the section that holds the full answer.

**How to use it**

1. Cover the "Recall cue" column, read the question, and answer out loud in 30 to 60 seconds.
2. Uncover the cue. If you missed the key point, open the linked answer and say it again.
3. Tick the box when you can give the answer without looking.
4. On Day 7 and Day 14, or whenever you finish a week, sit one of the [timed mock interviews](./MOCK_INTERVIEWS_30MIN.md).

**Tags:** Conceptual · Math · Coding · Production · LLM. A question can carry more than one tag.

Questions are numbered as in the Q&A file: `A1.1` is question 1 of section A1, `B7.39` is question 39 of Part B, and `D7.238` is question 238 of Section D7. The Q&A file gives each question a bold line rather than a heading, so each link opens the section that contains the question.

## Contents

- [Week 1: foundations, vision and sequences](#week-1-foundations-vision-and-sequences)
- [Week 2: Transformers, LLMs, generative models and production](#week-2-transformers-llms-generative-models-and-production)
- [Coverage](#coverage)

---

## Week 1: foundations, vision and sequences

### Day 1: Neural networks and losses

| Done | ID | Question | Tag | Recall cue | Full answer |
|---|---|---|---|---|---|
| [ ] | A1.1 | Why is Binary Cross Entropy preferred over MSE for binary classification? | Conceptual, Math | BCE is the Bernoulli negative log-likelihood; its logit gradient is $\hat y - y$. MSE through a sigmoid is scaled by $\sigma'(z)$, which vanishes when the model is confidently wrong. | [A1](./DL_INTERVIEW_QUESTIONS.md#a1-neural-networks-and-pytorch-basics-ch7) |
| [ ] | A1.4 | Categorical vs Binary Cross Entropy? | Conceptual, Coding | BCE: one sigmoid output per label (binary or multi-label). Categorical CE: softmax over $K$ exclusive classes. In PyTorch, `BCEWithLogitsLoss` vs `CrossEntropyLoss` with integer targets. | [A1](./DL_INTERVIEW_QUESTIONS.md#a1-neural-networks-and-pytorch-basics-ch7) |
| [ ] | A1.7 | Why `model.train()` and `model.eval()`? | Conceptual, Coding | They switch Dropout and BatchNorm behaviour. They do **not** turn off gradients; use `torch.no_grad()` or `inference_mode()` for that. | [A1](./DL_INTERVIEW_QUESTIONS.md#a1-neural-networks-and-pytorch-basics-ch7) |
| [ ] | B1.3 | ReLU vs Leaky ReLU vs GELU? | Conceptual | ReLU is cheap but units can die. Leaky ReLU keeps a small negative slope. GELU is smooth and is the usual choice in Transformers. | [B1](./DL_INTERVIEW_QUESTIONS.md#b1-foundations) |

### Day 2: Backpropagation and initialization

| Done | ID | Question | Tag | Recall cue | Full answer |
|---|---|---|---|---|---|
| [ ] | C1.2 | Show that the gradient of softmax + cross-entropy w.r.t. the logits is $\hat{\mathbf p}-\mathbf y$. | Math | Differentiate $-\log \hat p_y$ through the softmax Jacobian; the terms collapse to $\hat p - y$. | [C1](./DL_INTERVIEW_QUESTIONS.md#c1-math-and-derivations) |
| [ ] | C1.4 | Write the backprop equations for a 2-layer ReLU network. | Math, Coding | Output delta, then $dW_2 = h^\top \delta_2$; propagate back through $W_2$ and multiply by the ReLU mask to get $\delta_1$; $dW_1 = x^\top \delta_1$. | [C1](./DL_INTERVIEW_QUESTIONS.md#c1-math-and-derivations) |
| [ ] | B2.7 | Why not initialize all weights to zero? | Conceptual | Every unit in a layer computes the same thing and gets the same gradient, so the symmetry never breaks. Biases may start at zero. | [B2](./DL_INTERVIEW_QUESTIONS.md#b2-initialization-and-gradient-flow) |
| [ ] | B2.8 | Xavier vs Kaiming initialization? | Conceptual, Math | Both keep activation variance stable across layers. Xavier uses $2/(n_{in}+n_{out})$ for tanh/sigmoid; Kaiming uses $2/n_{in}$ because ReLU zeroes about half the units. | [B2](./DL_INTERVIEW_QUESTIONS.md#b2-initialization-and-gradient-flow) |

### Day 3: Optimization and learning rates

| Done | ID | Question | Tag | Recall cue | Full answer |
|---|---|---|---|---|---|
| [ ] | A2.1 | SGD with Momentum vs RMSProp vs Adam? | Conceptual | Momentum averages past gradients. RMSProp divides by the RMS of recent gradients (per-parameter step size). Adam does both, plus bias correction. | [A2](./DL_INTERVIEW_QUESTIONS.md#a2-optimizers-ch8) |
| [ ] | A2.6 | What is AdamW and why for Transformers? | Conceptual, LLM | Weight decay is applied directly to the weights, decoupled from the adaptive gradient scaling, so every parameter is regularized equally. | [A2](./DL_INTERVIEW_QUESTIONS.md#a2-optimizers-ch8) |
| [ ] | B3.14 | What is learning-rate warmup and why do Transformers need it? | Conceptual, LLM | Start small and ramp up over the first steps. Early on Adam's second-moment estimates are unreliable and deep residual/attention stacks are sensitive, so a large LR can diverge. | [B3](./DL_INTERVIEW_QUESTIONS.md#b3-optimization-and-learning-rate-schedules) |

### Day 4: Regularization and normalization

| Done | ID | Question | Tag | Recall cue | Full answer |
|---|---|---|---|---|---|
| [ ] | A3.1 | How does Dropout prevent overfitting? Typical rate? | Conceptual | Randomly zeroes activations during training so units cannot co-adapt; like an ensemble of thinned networks. Roughly 0.1–0.5 depending on model size. | [A3](./DL_INTERVIEW_QUESTIONS.md#a3-regularization-ch9) |
| [ ] | A3.3 | What is BatchNorm and how does it help? | Conceptual | Normalizes each feature over the minibatch, then learned scale and shift. Allows higher learning rates and is less sensitive to initialization. | [A3](./DL_INTERVIEW_QUESTIONS.md#a3-regularization-ch9) |
| [ ] | B4.18 | BatchNorm vs LayerNorm? | Conceptual, LLM | BatchNorm: per feature across the batch, uses running stats at inference. LayerNorm: per sample across features, same at train and test, independent of batch size, so it suits sequences. | [B4](./DL_INTERVIEW_QUESTIONS.md#b4-normalization-and-regularization) |
| [ ] | A8.1 | Bias-variance tradeoff and overfitting? | Conceptual | High bias underfits; high variance overfits. Diagnose with train vs validation curves, then add data, regularize, or change capacity. | [A8](./DL_INTERVIEW_QUESTIONS.md#a8-broader-ml-concepts) |

### Day 5: CNNs and transfer learning

| Done | ID | Question | Tag | Recall cue | Full answer |
|---|---|---|---|---|---|
| [ ] | B5.24 | Compute the output size of a conv layer. | Math | $\lfloor (n + 2p - k)/s \rfloor + 1$ per spatial dimension. | [B5](./DL_INTERVIEW_QUESTIONS.md#b5-cnn-architectures) |
| [ ] | A5.5 | How does the receptive field grow with depth? | Conceptual | Each layer adds $(k-1)$ times the product of earlier strides. Three stacked 3×3 stride-1 convs see 7×7. | [A5](./DL_INTERVIEW_QUESTIONS.md#a5-convolutional-neural-networks-ch11) |
| [ ] | A5.8 | Why do residual connections help very deep networks? | Conceptual | Output $F(x)+x$: the identity path carries gradients straight back and lets a block learn "do nothing", which fixes the degradation problem. | [A5](./DL_INTERVIEW_QUESTIONS.md#a5-convolutional-neural-networks-ch11) |
| [ ] | A5.7 | Transfer learning: when and why freeze the backbone? | Conceptual, Production | Freeze and train a new head with little data or a similar domain; unfreeze top blocks at a lower LR with more data or a different domain. | [A5](./DL_INTERVIEW_QUESTIONS.md#a5-convolutional-neural-networks-ch11) |

### Day 6: Sequence models

| Done | ID | Question | Tag | Recall cue | Full answer |
|---|---|---|---|---|---|
| [ ] | A6.2 | Vanishing gradients and how LSTM solves it? | Conceptual, Math | BPTT multiplies Jacobians at every step, so gradients shrink exponentially. The LSTM cell state is updated additively, gated by the forget gate, which keeps gradients flowing. | [A6](./DL_INTERVIEW_QUESTIONS.md#a6-sequence-models-rnn-lstm-gru-ch12) |
| [ ] | A6.5 | Why have Transformers largely replaced LSTMs in NLP? | Conceptual, LLM | Any two positions connect in one step, all tokens are processed in parallel, and the architecture scales well with data and parameters. | [A6](./DL_INTERVIEW_QUESTIONS.md#a6-sequence-models-rnn-lstm-gru-ch12) |
| [ ] | B6.31 | Greedy decoding vs beam search vs sampling? | Conceptual, LLM | Greedy takes the top token; beam keeps the best $k$ partial sequences; sampling (temperature, top-$k$, top-$p$) adds diversity for open-ended generation. | [B6](./DL_INTERVIEW_QUESTIONS.md#b6-sequence-models-seq2seq-and-decoding) |

### Day 7: Attention and Transformers, then Mock interview 1 or 2

| Done | ID | Question | Tag | Recall cue | Full answer |
|---|---|---|---|---|---|
| [ ] | A7.1 | Self-attention with Q, K, V? | Conceptual, LLM | Queries ask, keys offer, values carry content. Weights are $\mathrm{softmax}(QK^\top/\sqrt{d_k})$; output is the weighted sum of values. | [A7](./DL_INTERVIEW_QUESTIONS.md#a7-transformers-and-attention-ch13) |
| [ ] | C1.5 | Why divide attention scores by $\sqrt{d_k}$? | Math, LLM | Dot products of $d_k$-dimensional vectors have variance about $d_k$; without scaling, softmax saturates and gradients vanish. | [C1](./DL_INTERVIEW_QUESTIONS.md#c1-math-and-derivations) |
| [ ] | A7.2 | Multi-head attention and why it helps? | Conceptual, LLM | $h$ parallel attentions on $d/h$-dimensional projections, concatenated and projected; heads can specialise at about the same cost as one full head. | [A7](./DL_INTERVIEW_QUESTIONS.md#a7-transformers-and-attention-ch13) |
| [ ] | A7.4 | Masked self-attention in the decoder? | Conceptual, LLM | Future positions get $-\infty$ before softmax, so position $i$ only attends to positions $\le i$ and training stays autoregressive. | [A7](./DL_INTERVIEW_QUESTIONS.md#a7-transformers-and-attention-ch13) |

Checkpoint: [Mock interview 1 (Core DL foundations)](./MOCK_INTERVIEWS_30MIN.md#mock-1-core-dl-foundations) or [Mock interview 2 (Vision and architectures)](./MOCK_INTERVIEWS_30MIN.md#mock-2-vision-and-architectures).

---

## Week 2: Transformers, LLMs, generative models and production

### Day 8: LLMs and parameter-efficient fine-tuning

| Done | ID | Question | Tag | Recall cue | Full answer |
|---|---|---|---|---|---|
| [ ] | B7.34 | What is the computational complexity of self-attention? | Math, LLM | $O(n^2 d)$ time and $O(n^2)$ memory for the score matrix; the projections cost $O(n d^2)$. | [B7](./DL_INTERVIEW_QUESTIONS.md#b7-transformers-and-llms-advanced) |
| [ ] | B7.39 | What are LoRA and parameter-efficient fine-tuning (PEFT)? | LLM | Freeze $W$, learn $\Delta W = \frac{\alpha}{r}BA$ with small rank $r$; tiny adapters, much less optimizer memory, mergeable for no extra inference latency. | [B7](./DL_INTERVIEW_QUESTIONS.md#b7-transformers-and-llms-advanced) |
| [ ] | D7.240 | What is LoRA, and how many parameters does it train? | LLM, Math | Per adapted matrix: $r(d + k)$ instead of $dk$. | [D7](./DL_INTERVIEW_QUESTIONS.md#d7-diffusion-training-lorapeft-and-experiment-tracking) |
| [ ] | C4.31 | What is QLoRA? | LLM | Keep the frozen base model in 4-bit (NF4) with double quantization, and train LoRA adapters in higher precision on top; fits large models on one GPU. | [C4](./DL_INTERVIEW_QUESTIONS.md#c4-recent-topics) |

### Day 9: Generative models

| Done | ID | Question | Tag | Recall cue | Full answer |
|---|---|---|---|---|---|
| [ ] | B8.41 | What is the reparameterization trick? | Conceptual, Math | Write $z = \mu + \sigma \odot \epsilon$ with $\epsilon \sim \mathcal N(0, I)$, so gradients flow through $\mu$ and $\sigma$ despite sampling. | [B8](./DL_INTERVIEW_QUESTIONS.md#b8-generative-models) |
| [ ] | B8.43 | What is mode collapse in GANs, and how do you spot it? | Conceptual | The generator produces few distinct outputs; samples look alike and diversity metrics drop even if the losses look stable. | [B8](./DL_INTERVIEW_QUESTIONS.md#b8-generative-models) |
| [ ] | D7.238 | How does a DDPM train, and what does the noise-prediction loss compute? | Conceptual, Math | Add noise at a random step $t$: $x_t = \sqrt{\bar\alpha_t}x_0 + \sqrt{1-\bar\alpha_t}\epsilon$; train a network to predict $\epsilon$ with MSE. | [D7](./DL_INTERVIEW_QUESTIONS.md#d7-diffusion-training-lorapeft-and-experiment-tracking) |

### Day 10: Evaluation beyond accuracy

| Done | ID | Question | Tag | Recall cue | Full answer |
|---|---|---|---|---|---|
| [ ] | B9.47 | Why can 95% accuracy be useless? | Conceptual, Production | With 5% positives, "always negative" scores 95% and finds nothing. Use precision, recall, F1, PR-AUC. | [B9](./DL_INTERVIEW_QUESTIONS.md#b9-evaluation-and-imbalanced-data) |
| [ ] | B9.48 | ROC-AUC vs PR-AUC? | Conceptual | ROC-AUC can look good under heavy imbalance because true negatives dominate; PR-AUC focuses on the positive class. | [B9](./DL_INTERVIEW_QUESTIONS.md#b9-evaluation-and-imbalanced-data) |
| [ ] | B9.49 | How should you choose a classification threshold? | Production | On validation data, for the metric or cost that matters; class weighting shifts the best threshold, so retune after changing the loss. | [B9](./DL_INTERVIEW_QUESTIONS.md#b9-evaluation-and-imbalanced-data) |
| [ ] | B9.50 | What is calibration and how do you fix a miscalibrated network? | Production, Math | Among predictions at confidence 0.8, about 80% should be correct. Measure with reliability diagrams or ECE; fix with temperature scaling on validation logits. | [B9](./DL_INTERVIEW_QUESTIONS.md#b9-evaluation-and-imbalanced-data) |

See also [Evaluation beyond accuracy](./EVALUATION_BEYOND_ACCURACY.md).

### Day 11: Coding from scratch

| Done | ID | Question | Tag | Recall cue | Full answer |
|---|---|---|---|---|---|
| [ ] | C2.11 | Implement scaled dot-product attention in PyTorch. | Coding | `scores = q @ k.transpose(-2, -1) / sqrt(d_k)`, masked fill, softmax over keys, then `weights @ v`. | [C2](./DL_INTERVIEW_QUESTIONS.md#c2-coding) |
| [ ] | C2.12 | Write a minimal PyTorch training loop with validation. | Coding | Per batch: `zero_grad`, forward, loss, `backward`, `step`. Then `eval()` + `no_grad()` for validation. | [C2](./DL_INTERVIEW_QUESTIONS.md#c2-coding) |
| [ ] | C2.15 | Implement a LoRA linear layer. | Coding, LLM | `base(x) + (alpha/r) * B(A(x))`; $A$ random, $B$ zero so training starts from the base model. | [C2](./DL_INTERVIEW_QUESTIONS.md#c2-coding) |

Practise these in [Coding drills from scratch](./CODING_DRILLS_FROM_SCRATCH.md) and run [script 21](../concepts_code/21_from_scratch_interview_drills.py).

### Day 12: Debugging scenarios

| Done | ID | Question | Tag | Recall cue | Full answer |
|---|---|---|---|---|---|
| [ ] | B10.51 | Your loss is NaN. What do you check? | Coding, Production | Learning rate too high, exploding gradients, `log(0)` or division by zero, bad inputs (NaNs, unscaled features), mixed-precision overflow. | [B10](./DL_INTERVIEW_QUESTIONS.md#b10-debugging-and-practical-training) |
| [ ] | B10.54 | What is data leakage? Give a deep-learning example. | Conceptual, Production | Information from validation/test or the future reaches training: fitting a scaler on all data, splitting by image when patients repeat, target-derived features. | [B10](./DL_INTERVIEW_QUESTIONS.md#b10-debugging-and-practical-training) |
| [ ] | C3.23 | The model works in the notebook but gives garbage in the deployed app. | Production | Training–serving skew: different preprocessing, missing `eval()` mode, wrong channel order or normalization, version mismatch. | [C3](./DL_INTERVIEW_QUESTIONS.md#c3-scenarios-and-debugging) |
| [ ] | C3.24 | GPU runs out of memory. Options, cheapest first? | Production, LLM | Smaller batch, gradient accumulation, mixed precision, shorter sequences, gradient checkpointing, freezing layers or LoRA, then sharding. | [C3](./DL_INTERVIEW_QUESTIONS.md#c3-scenarios-and-debugging) |

### Day 13: Deployment and production

| Done | ID | Question | Tag | Recall cue | Full answer |
|---|---|---|---|---|---|
| [ ] | B11.59 | How do you make inference faster or smaller? | Production | Quantization, distillation, pruning, batching, `inference_mode`, export to ONNX/TensorRT, smaller architecture. | [B11](./DL_INTERVIEW_QUESTIONS.md#b11-deployment-and-mlops) |
| [ ] | B11.60 | What is data drift and how do you monitor a deployed model? | Production | Input distribution changes. Monitor input statistics, prediction distribution and confidence, latency and errors, and delayed labels; use PSI or KS tests. | [B11](./DL_INTERVIEW_QUESTIONS.md#b11-deployment-and-mlops) |
| [ ] | C4.33 | Explain quantization. What is the difference between PTQ and QAT? | Production, LLM | Store weights/activations in fewer bits, $x \approx s(q - z)$. PTQ quantizes a trained model; QAT simulates quantization during training to recover accuracy. | [C4](./DL_INTERVIEW_QUESTIONS.md#c4-recent-topics) |

See also the [production checklist](./PRODUCTION_CHECKLIST.md).

### Day 14: Recent topics, then Mock interview 3 or 4

| Done | ID | Question | Tag | Recall cue | Full answer |
|---|---|---|---|---|---|
| [ ] | C4.35 | What is the KV cache and what does it cost? | LLM, Production | Reuse keys and values of earlier tokens so each decoding step is $O(n)$ instead of recomputing the prefix; costs memory proportional to layers × tokens × KV heads × head size. | [C4](./DL_INTERVIEW_QUESTIONS.md#c4-recent-topics) |
| [ ] | C4.37 | What is FlashAttention? | LLM | Exact attention computed in SRAM tiles with an online softmax, so the $n \times n$ matrix never goes to GPU memory: less memory traffic, faster. | [C4](./DL_INTERVIEW_QUESTIONS.md#c4-recent-topics) |
| [ ] | C4.39 | What is a Mixture of Experts (MoE) layer? | LLM | Many expert MLPs plus a router that sends each token to the top-$k$ experts; many parameters, little compute per token; needs load balancing. | [C4](./DL_INTERVIEW_QUESTIONS.md#c4-recent-topics) |

Checkpoint: [Mock interview 3 (Transformers and modern LLMs)](./MOCK_INTERVIEWS_30MIN.md#mock-3-transformers-and-modern-llms) or [Mock interview 4 (Production DL and evaluation)](./MOCK_INTERVIEWS_30MIN.md#mock-4-production-dl-and-evaluation).

---

## Coverage

| Tag | Questions on the shortlist |
|---|---|
| Conceptual | Days 1–7 and 9–10 |
| Math | C1.2, C1.4, C1.5, B2.8, B5.24, A6.2, B7.34, B8.41, D7.238, D7.240 |
| Coding | A1.4, A1.7, C1.4, C2.11, C2.12, C2.15, B10.51 |
| Production | A5.7, Days 10, 12 and 13 |
| LLM | A2.6, B3.14, B4.18, A6.5, B6.31, Day 7, Day 8, Day 14, C3.24, C4.33 |

After the shortlist, go back to the full bank: [Part A](./DL_INTERVIEW_QUESTIONS.md#part-a-answers-to-the-existing-question-bank), [Part B](./DL_INTERVIEW_QUESTIONS.md#part-b-new-questions-for-the-gaps), [Part C](./DL_INTERVIEW_QUESTIONS.md#part-c-math-coding-scenarios-and-recent-topics), [Part D](./DL_INTERVIEW_QUESTIONS.md#part-d-from-fundamentals-of-deep-learning).

---

<!-- footnav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · [Mock interviews](./MOCK_INTERVIEWS_30MIN.md) →
<!-- /footnav -->
