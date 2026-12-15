# Must-Know Deep Learning Concepts

<!-- nav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · ← Prev: [Roadmap](../ROADMAP.md) · Next: [Cheat sheet](./DL_CONCEPTS_CHEATSHEET.md) →
<!-- /nav -->

A checklist of the 40 core concepts (plus 10 book-derived extras at the end) every deep learning practitioner should be able to explain without notes. Tick a box when you can explain the concept in about a minute, write its key formula, and point to code that uses it.

> **Where this fits:** a self-test checklist (one line and one formula per concept, no long explanations). Explanation and gotchas: [Cheat sheet](./DL_CONCEPTS_CHEATSHEET.md) · derivations: [DL_MATH](./DL_MATH.md) · pictures: [Diagrams](./DL_DIAGRAMS.md) · out-loud practice: [Interview Q&A](./DL_INTERVIEW_QUESTIONS.md) · the original highlighted list: [Most Important Concepts](../Krish_Naik_Bootcamp_DL/MOST_IMPORTANT_CONCEPTS.md).

## Contents

- [Foundations (1–8)](#foundations-18)
- [Training and optimization (9–16)](#training-and-optimization-916)
- [Generalization and regularization (17–22)](#generalization-and-regularization-1722)
- [Architectures (23–32)](#architectures-2332)
- [Modern practice and deployment (33–40)](#modern-practice-and-deployment-3340)
- [Book-derived extras (41–50)](#book-derived-extras-4150)

---

## Foundations (1–8)

- [ ] **1. Neuron and dense layer.** $y=\phi(W\mathbf x+\mathbf b)$; a layer is a matrix multiply plus a non-linearity. *Why it matters:* every model is built from it. → [Cheatsheet §1](./DL_CONCEPTS_CHEATSHEET.md#1-neuron-layer-network)
- [ ] **2. Why non-linearity.** Stacked linear layers collapse into one linear map; activations let a network fit XOR and beyond. → [01_mlp_from_scratch_numpy.py](../concepts_code/01_mlp_from_scratch_numpy.py)
- [ ] **3. Activation functions.** ReLU (default hidden), GELU (Transformers), sigmoid (binary output), softmax (multi-class output), tanh (RNN state). → [Cheatsheet §2](./DL_CONCEPTS_CHEATSHEET.md#2-activation-functions)
- [ ] **4. Loss as negative log-likelihood.** MSE ↔ Gaussian noise; BCE ↔ Bernoulli; cross-entropy ↔ categorical. → [Math §4](./DL_MATH.md#4-loss-functions-mse-bce-cross-entropy)
- [ ] **5. Logits vs probabilities.** PyTorch's `CrossEntropyLoss` and `BCEWithLogitsLoss` take raw logits; apply softmax/sigmoid only at inference. → [Math §5](./DL_MATH.md#5-softmax--cross-entropy-gradient)
- [ ] **6. Chain rule and computational graphs.** Gradients multiply along a path and add across paths. → [Math §2](./DL_MATH.md#2-derivatives-and-the-chain-rule) · [Diagram 23](./DL_DIAGRAMS.md#23-computational-graph-and-backprop-for-a-2-layer-net)
- [ ] **7. Backpropagation.** $\boldsymbol\delta_l=(W_{l+1}^\top\boldsymbol\delta_{l+1})\odot\phi'(\mathbf z_l)$, $\partial L/\partial W_l=\boldsymbol\delta_l\mathbf a_{l-1}^\top$. → [Math §6](./DL_MATH.md#6-backpropagation-for-a-2-layer-network)
- [ ] **8. Autograd.** Records operations in the forward pass and replays vector-Jacobian products backward; gradients **accumulate** until `zero_grad()`.

## Training and optimization (9–16)

- [ ] **9. The training loop.** forward → loss → `zero_grad` → `backward` → `step`; `model.train()` vs `model.eval()`. → [Diagram 2](./DL_DIAGRAMS.md#2-the-training-loop)
- [ ] **10. Minibatch SGD.** Noisy gradient estimates from batches; batch size trades noise, speed and memory.
- [ ] **11. Learning rate.** The single most important hyperparameter; too high diverges, too low crawls. Use an LR finder or sweep on a log scale.
- [ ] **12. Momentum, RMSProp, Adam, AdamW.** First and second moment estimates; bias correction; decoupled weight decay. → [Math §7](./DL_MATH.md#7-gradient-descent-momentum-and-adam) · [Diagram 24](./DL_DIAGRAMS.md#24-optimizer-family-tree)
- [ ] **13. Learning-rate schedules and warmup.** Step, cosine, one-cycle; warmup stabilizes Adam and Transformers early on. → [03_optimizers_and_lr_schedules.py](../concepts_code/03_optimizers_and_lr_schedules.py)
- [ ] **14. Weight initialization.** Xavier for tanh/sigmoid, Kaiming (He) for ReLU; keeps activation variance stable. → [Math §13](./DL_MATH.md#13-initialization-and-regularization-math)
- [ ] **15. Vanishing and exploding gradients.** Products of Jacobians across depth or time; fixed by ReLU, good init, normalization, residuals, gating and clipping. → [02_weight_init_and_gradient_flow.py](../concepts_code/02_weight_init_and_gradient_flow.py)
- [ ] **16. Normalization layers.** BatchNorm normalizes over the batch, LayerNorm over features; know train vs eval behavior. → [Math §8](./DL_MATH.md#8-normalization-batchnorm-and-layernorm) · [Diagram 26](./DL_DIAGRAMS.md#26-batchnorm-vs-layernorm-axes)

## Generalization and regularization (17–22)

- [ ] **17. Train/validation/test splits and leakage.** Fit scalers, encoders and vocabularies on the training split only. (Two notebooks in this repo had this bug; see [GAP_ANALYSIS](./GAP_ANALYSIS.md#changelog).)
- [ ] **18. Bias–variance and reading learning curves.** Underfit: both losses high. Overfit: train low, validation rising. → [Diagram 25](./DL_DIAGRAMS.md#25-bias-variance-decision-flow)
- [ ] **19. L1/L2 regularization and weight decay.** Penalize large weights; L2 is a Gaussian prior. → [Math §13](./DL_MATH.md#13-initialization-and-regularization-math)
- [ ] **20. Dropout.** Randomly zero units in training and rescale by $1/(1-p)$; off at eval.
- [ ] **21. Early stopping and checkpointing.** Keep the weights with the best validation score. → [Diagram 21](./DL_DIAGRAMS.md#21-early-stopping-and-checkpointing)
- [ ] **22. Data augmentation.** Label-preserving transforms (flips, crops, color jitter, noise) that expand the training distribution.

## Architectures (23–32)

- [ ] **23. Convolution.** Local connectivity and weight sharing; output size $\lfloor(n+2p-k)/s\rfloor+1$; parameters $C_{out}(C_{in}k^2+1)$. → [Math §9](./DL_MATH.md#9-convolution-arithmetic)
- [ ] **24. Pooling and receptive field.** Downsampling builds translation tolerance and enlarges the area each unit sees.
- [ ] **25. Residual connections.** $y=x+F(x)$ gives gradients an identity path, enabling very deep nets. → [Diagram 17](./DL_DIAGRAMS.md#17-residual-block-resnet-basicblock)
- [ ] **26. Transfer learning and fine-tuning.** Reuse pretrained features; freeze the backbone first, then unfreeze with a small LR. → [Diagram 8](./DL_DIAGRAMS.md#8-transfer-learning-with-resnet18)
- [ ] **27. Embeddings.** Dense learned vectors for discrete tokens; similar items end up close. → [12_word_embeddings_skipgram.py](../concepts_code/12_word_embeddings_skipgram.py)
- [ ] **28. RNN, LSTM, GRU.** Recurrence over time; gates control what is kept, so LSTMs reach longer dependencies. → [Math §10](./DL_MATH.md#10-rnn-and-lstm-equations)
- [ ] **29. Seq2seq and attention.** An encoder summarizes the input; attention lets the decoder look back at every encoder state. → [07_seq2seq_attention.py](../concepts_code/07_seq2seq_attention.py)
- [ ] **30. Scaled dot-product and multi-head attention.** $\mathrm{softmax}(QK^\top/\sqrt{d_k})V$; several heads attend to different relations. → [Math §11](./DL_MATH.md#11-scaled-dot-product-attention) · [Diagram 27](./DL_DIAGRAMS.md#27-attention-qkv-flow)
- [ ] **31. The Transformer block and positional encoding.** Attention + MLP, each wrapped in residual + LayerNorm; positions added via sinusoids, learned vectors or RoPE. → [08_transformer_from_scratch.py](../concepts_code/08_transformer_from_scratch.py)
- [ ] **32. Encoder-only, decoder-only, encoder-decoder.** BERT (understanding), GPT (generation), T5/BART (translation, summarization). → [Diagram 29](./DL_DIAGRAMS.md#29-encoder-only-vs-decoder-only-vs-encoder-decoder)

## Modern practice and deployment (33–40)

- [ ] **33. Autoencoders and VAEs.** Compress and reconstruct; a VAE adds a KL term and the reparameterization trick. → [Math §14](./DL_MATH.md#14-kl-divergence-and-the-vae-elbo)
- [ ] **34. GANs.** Generator vs discriminator minimax game; watch for mode collapse. → [Math §15](./DL_MATH.md#15-gan-minimax-objective)
- [ ] **35. Metrics beyond accuracy.** Precision, recall, F1, ROC-AUC, PR-AUC; choose by the cost of each error type, especially with class imbalance. → [11_metrics_and_overfitting.py](../concepts_code/11_metrics_and_overfitting.py)
- [ ] **36. Mixed precision and gradient accumulation.** fp16/bf16 compute with loss scaling; simulate large batches on small GPUs.
- [ ] **37. Parameter-efficient fine-tuning (LoRA).** Freeze $W$ and learn a low-rank update $BA$ with rank $r\ll d$. → [Diagram 30](./DL_DIAGRAMS.md#30-lora-adapter)
- [ ] **38. Retrieval-augmented generation (RAG).** Embed documents, retrieve the top-$k$ chunks for a query, and put them in the LLM prompt. → [Diagram 31](./DL_DIAGRAMS.md#31-rag-pipeline)
- [ ] **39. Efficient inference: KV cache and quantization.** Reuse past keys/values during decoding; store weights in int8/int4 to cut memory. → [Diagram 34](./DL_DIAGRAMS.md#34-kv-cache-in-autoregressive-decoding)
- [ ] **40. Deployment and monitoring.** Save state_dict + preprocessing, serve behind an API, monitor drift and retrain. → [Diagram 32](./DL_DIAGRAMS.md#32-deployment-and-mlops-pipeline) · [13_save_load_and_deploy_basics.py](../concepts_code/13_save_load_and_deploy_basics.py)

## Book-derived extras (41–50)

Added from *Fundamentals of Deep Learning* (Buduma, Buduma, Papa, 2nd ed.). Chapter notes: [pdf_notes/fundamentals_of_dl](./pdf_notes/fundamentals_of_dl/README.md).

- [ ] **41. Linear-algebra toolbox.** Matrix product shapes, column space, null space, rank, eigenvectors ($A\mathbf v=c\mathbf v$); PCA = top eigenvectors of the covariance. → [Math §19](./DL_MATH.md#19-eigenvectors-pca-and-the-svd) · [notes ch. 1](./pdf_notes/fundamentals_of_dl/01_linear_algebra.md)
- [ ] **42. Entropy, cross-entropy, KL and Bayes.** $H(p,q)=H(p)+\mathrm{KL}(p\Vert q)$, so minimizing cross-entropy minimizes KL to the data. Posterior ∝ likelihood × prior. → [Math §17](./DL_MATH.md#17-information-theory-and-bayes-in-one-page) · [notes ch. 2](./pdf_notes/fundamentals_of_dl/02_probability.md)
- [ ] **43. Saddle points beat local minima.** In high dimensions a minimum needs positive curvature in every direction, so saddles and flat regions dominate; they slow training more than bad minima do. → [Math §16](./DL_MATH.md#16-curvature-the-hessian-and-why-plain-gradient-descent-struggles) · [Diagram 35](./DL_DIAGRAMS.md#35-why-training-is-hard-and-what-fixes-it)
- [ ] **44. Hessian, ill-conditioning and why momentum helps.** The gradient can point nearly 90° from the minimum on elongated contours; the step limit is $2/\lambda_{\max}$ and the speed is set by $\lambda_{\min}$. Velocity averages out the zig-zag. → [14_loss_landscape_and_momentum.py](../concepts_code/14_loss_landscape_and_momentum.py)
- [ ] **45. Model identifiability.** Permuting a layer's units, or rescaling in/out weights of a ReLU unit, gives equivalent networks: many "different" minima are the same function, hence harmless. The straight-line interpolation from init to solution shows no barrier. → [notes ch. 6](./pdf_notes/fundamentals_of_dl/06_beyond_gradient_descent.md)
- [ ] **46. Regularizer variants.** L2 = weight decay (diffuse weights), L1 = sparse weights, max-norm = projected bound on each unit's weight norm, **inverted** dropout = rescale at train time. Know the book's keep-probability convention vs PyTorch's drop probability. → [notes ch. 4](./pdf_notes/fundamentals_of_dl/04_training_feedforward_networks.md)
- [ ] **47. Group normalization.** Normalize groups of channels per sample, so it works with tiny batches; LayerNorm is one group; BatchNorm needs reasonable batch sizes. → [Diagram 26](./DL_DIAGRAMS.md#26-batchnorm-vs-layernorm-axes) · [notes ch. 7](./pdf_notes/fundamentals_of_dl/07_convolutional_neural_networks.md)
- [ ] **48. Score-based generative models.** Learn $\nabla_x\log p(x)$ (the partition function drops out), sample with Langevin dynamics, train with denoising score matching. → [Math §20](./DL_MATH.md#20-score-functions-langevin-dynamics-and-denoising-score-matching) · [Diagram 40](./DL_DIAGRAMS.md#40-three-families-of-generative-models) · [16_score_matching_and_langevin.py](../concepts_code/16_score_matching_and_langevin.py)
- [ ] **49. Model-agnostic interpretability.** Permutation importance and partial dependence; both mislead when features are correlated. → [Diagram 41](./DL_DIAGRAMS.md#41-choosing-an-interpretability-method) · [15_interpretability_permutation_and_pdp.py](../concepts_code/15_interpretability_permutation_and_pdp.py)
- [ ] **50. Beam search and label bias.** Keep the best $b$ hypotheses (expand, prune); globally normalized models score whole sequences instead of normalizing each step. → [Diagram 39](./DL_DIAGRAMS.md#39-beam-search-expand-and-prune) · [notes ch. 9](./pdf_notes/fundamentals_of_dl/09_models_for_sequence_analysis.md)


---

**Self-test:** pick any five boxes at random and answer the matching questions in [DL_INTERVIEW_QUESTIONS.md](./DL_INTERVIEW_QUESTIONS.md). When something fails, use the [debugging flowchart](./DL_DIAGRAMS.md#33-debugging-a-model-that-is-not-learning).

*Last updated: 2026-12-14*

---

<!-- footnav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · ← Prev: [Roadmap](../ROADMAP.md) · Next: [Cheat sheet](./DL_CONCEPTS_CHEATSHEET.md) →
<!-- /footnav -->
