# Deep Learning Roadmap

<!-- nav -->
**[← Back to README](./README.md)** · [Docs map](./docs/README.md) · Next: [Must-know concepts](./docs/MUST_KNOW_CONCEPTS.md) →
<!-- /nav -->

A phase-by-phase path from prerequisites to deploying models, built on the material in this repository. Every phase lists goals, must-know concepts, what to open in this repo, a checklist, a mini-project, and a suggested time.

> **How to use it:** work top to bottom. In each phase, read the concepts, run the notebooks and scripts, tick the checklist, then build the mini-project before moving on. Budget about 1 to 2 hours a day, which gives roughly **14 to 18 weeks** for the full path. The shorter course-only version is [Krish_Naik_Bootcamp_DL/DL_LEARNING_ROADMAP.md](Krish_Naik_Bootcamp_DL/DL_LEARNING_ROADMAP.md).

**Quick links:** [Concepts cheat sheet](docs/DL_CONCEPTS_CHEATSHEET.md) · [Math for DL](docs/DL_MATH.md) · [Must-know concepts](docs/MUST_KNOW_CONCEPTS.md) · [Diagrams](docs/DL_DIAGRAMS.md) · [Interview Q&A](docs/DL_INTERVIEW_QUESTIONS.md) · [Concept code](concepts_code/README.md) · [Resources](docs/RESOURCES.md)

**Advanced notes (addressing industry gaps):** [Modern Vision](docs/MODERN_VISION.md) · [Diffusion Models](docs/DIFFUSION_MODELS.md) · [Large-Scale Training](docs/LARGE_SCALE_TRAINING.md) · [Production MLOps](docs/PRODUCTION_MLOPS.md)

## Contents

- [Roadmap at a glance](#roadmap-at-a-glance)
- [Phase 0: Prerequisites](#phase-0-prerequisites-python-numpy-and-math)
- [Phase 1: Neural networks (ANN)](#phase-1-neural-networks-ann)
- [Phase 2: Optimization](#phase-2-optimization)
- [Phase 3: Regularization and tuning](#phase-3-regularization-and-tuning)
- [Phase 4: CNNs](#phase-4-convolutional-neural-networks)
- [Phase 5: Transfer learning](#phase-5-transfer-learning)
- [Phase 6: RNN, LSTM, GRU](#phase-6-sequence-models-rnn-lstm-gru)
- [Phase 7: Attention and Transformers](#phase-7-attention-and-transformers)
- [Phase 8: Generative models](#phase-8-generative-models)
- [Phase 9: Evaluation, deployment and MLOps basics](#phase-9-evaluation-deployment-and-mlops-basics)
- [Phase 10: Capstone and interview prep](#phase-10-capstone-and-interview-prep)
- [Advanced reading (industry gaps)](#advanced-reading-industry-gaps)
- [Companion reading: Fundamentals of Deep Learning](#companion-reading-fundamentals-of-deep-learning)
- [Progress tracker](#progress-tracker)

---

## Roadmap at a glance

```mermaid
timeline
    title Deep learning path (about 1-2 hours a day)
    Weeks 1-2 : Phase 0 Prerequisites : Python, NumPy, linear algebra, calculus, probability
    Weeks 3-4 : Phase 1 Neural networks : Perceptron, MLP, losses, backprop
    Week 5 : Phase 2 Optimization : SGD, momentum, Adam, LR schedules
    Week 6 : Phase 3 Regularization and tuning : Dropout, weight decay, BatchNorm, Optuna
    Weeks 7-8 : Phase 4 CNNs : Convolution, pooling, ResNet
    Week 9 : Phase 5 Transfer learning : Freeze, fine-tune, ResNet18
    Weeks 10-11 : Phase 6 Sequence models : Embeddings, RNN, LSTM, GRU
    Weeks 12-13 : Phase 7 Transformers : Attention, BERT, GPT
    Week 14 : Phase 8 Generative models : Autoencoder, VAE, GAN
    Week 15 : Phase 9 Deployment : Metrics, saving, serving, monitoring
    Weeks 16-18 : Phase 10 Capstone : Project, interview prep
```

```mermaid
flowchart LR
    P0["0 Prerequisites"] --> P1["1 ANN"] --> P2["2 Optimization"] --> P3["3 Regularization"]
    P3 --> P4["4 CNNs"] --> P5["5 Transfer learning"]
    P3 --> P6["6 RNN / LSTM"] --> P7["7 Transformers"]
    P5 --> P8["8 Generative models"]
    P7 --> P8
    P8 --> P9["9 Deployment and MLOps"] --> P10["10 Capstone"]
```

Phases 4-5 (vision) and 6-7 (sequences) can be done in either order after Phase 3.

---

## Phase 0: Prerequisites (Python, NumPy and math)

**Time:** 1-2 weeks. **Goal:** be comfortable with array code and the four pieces of math that deep learning uses every day.

**Must-know concepts**
- Python: functions, classes, list/dict comprehensions, virtual environments, Jupyter.
- NumPy: arrays, shapes, broadcasting, vectorized operations, matrix multiplication (`@`).
- Linear algebra: vectors, matrices, dot product, matrix-vector shapes, transpose.
- Calculus: derivatives, partial derivatives, the chain rule, gradients.
- Probability: distributions, expectation, variance, log-likelihood, entropy.
- ML basics: train/validation/test split, overfitting, bias-variance, basic metrics.

**In this repo**
- Math: [docs/DL_MATH.md](docs/DL_MATH.md) §1-3 and [FOUNDATIONS_SUPPLEMENT.md](Krish_Naik_Bootcamp_DL/FOUNDATIONS_SUPPLEMENT.md)
- ML refresh: [NOTES.md](Krish_Naik_Bootcamp_DL/NOTES.md) section 1 and [ML_QUIZ.md](Krish_Naik_Bootcamp_DL/ML_QUIZ.md)

**Checklist**
- [ ] I can predict the output shape of `A @ B` and of broadcasting `(n, 1) + (1, m)`.
- [ ] I can differentiate $\sigma(wx+b)$ with respect to $w$ using the chain rule.
- [ ] I can explain why we need a validation set.
- [ ] I scored 80%+ on [ML_QUIZ.md](Krish_Naik_Bootcamp_DL/ML_QUIZ.md).

**Mini-project:** implement linear regression with gradient descent in NumPy and compare it with scikit-learn's result.

---

## Phase 1: Neural networks (ANN)

**Time:** 2 weeks. **Goal:** understand and write the full training loop yourself.

**Must-know concepts:** neuron and perceptron, MLP layers, activations (ReLU, sigmoid, tanh, softmax), loss functions (MSE, BCE, cross-entropy), forward pass, backpropagation, gradient descent, PyTorch `nn.Module`, `Dataset`/`DataLoader`, devices.

**In this repo**
- Notebooks: [PyTorch_Exercise](PyTorch_Exercise/Getting_Started_with_PyTorch_Exercise_Solutions.ipynb), [Neural_Networks_PyTorch_Solutions_Clean.ipynb](NeuralNetworks_PyTorch_Exercise/Neural_Networks_PyTorch_Solutions_Clean.ipynb), [Neural_Network_Training_Solutions.ipynb](NeuralNetworks_Training_Exercise/Neural_Network_Training_Solutions.ipynb)
- Code: [01_mlp_from_scratch_numpy.py](concepts_code/01_mlp_from_scratch_numpy.py)
- Docs: [Cheat sheet §1-4](docs/DL_CONCEPTS_CHEATSHEET.md#1-neuron-layer-network), [Math §4-6](docs/DL_MATH.md), [Diagrams 2-4](docs/DL_DIAGRAMS.md#2-the-training-loop)

**Checklist**
- [ ] I can derive the gradient of sigmoid + BCE ($\hat y - y$).
- [ ] I wrote the PyTorch training loop from memory (zero_grad, forward, loss, backward, step).
- [ ] I know when to use `BCEWithLogitsLoss` vs `CrossEntropyLoss` and why the model should output logits.
- [ ] I ran the NumPy MLP and its gradient check passed.
- [ ] I answered [Interview Q&A A1](docs/DL_INTERVIEW_QUESTIONS.md#a1-neural-networks-and-pytorch-basics-ch7).

**Mini-project:** a tabular classifier (e.g. churn) in PyTorch with a proper train/validation split, scaling fitted on train only, and a confusion matrix.

---

## Phase 2: Optimization

**Time:** 1 week. **Goal:** make training fast and stable.

**Must-know concepts:** batch vs minibatch vs stochastic GD, learning rate, momentum, RMSProp, Adam, AdamW, learning-rate schedules and warmup, weight initialization (Xavier, Kaiming), vanishing/exploding gradients, gradient clipping.

**In this repo**
- Notebooks: [Training_Algorithms_Solutions_Clean.ipynb](Model_Optimization_Training_Exercises/Training_Algorithms_Solutions_Clean.ipynb), [colab 04](colab_solutions/04_optimizers_fashionmnist_solved.ipynb), [colab 05](colab_solutions/05_optimizers_math_bonus_solved.ipynb)
- Code: [02_weight_init_and_gradient_flow.py](concepts_code/02_weight_init_and_gradient_flow.py), [03_optimizers_and_lr_schedules.py](concepts_code/03_optimizers_and_lr_schedules.py)
- Docs: [Cheat sheet §5, §15-16](docs/DL_CONCEPTS_CHEATSHEET.md#5-optimizers), [Math §7](docs/DL_MATH.md#7-gradient-descent-momentum-and-adam)

**Checklist**
- [ ] I can write the Adam update equations, including bias correction.
- [ ] I compared SGD, momentum and Adam on the same model and seed.
- [ ] I can explain why AdamW decouples weight decay.
- [ ] I know where `scheduler.step()` goes for epoch-based vs per-batch schedules.

**Mini-project:** learning-rate range test plus OneCycle on FashionMNIST; plot loss vs LR.

**Advanced:** [Large-Scale Training](docs/LARGE_SCALE_TRAINING.md) (mixed precision, gradient accumulation, DDP, FSDP).

---

## Phase 3: Regularization and tuning

**Time:** 1 week. **Goal:** generalize instead of memorizing.

**Must-know concepts:** overfitting diagnosis from curves, dropout, L1/L2 and weight decay, early stopping, data augmentation, BatchNorm vs LayerNorm, hyperparameter search (grid, random, Bayesian/Optuna).

**In this repo**
- Notebooks: [Regularization_Solutions_Clean.ipynb](Model_Optimization_Regularization_Exercise/Regularization_Solutions_Clean.ipynb), [Hyperparameter_Tuning_Solutions_Clean.ipynb](Model_Optimization_HyperparameterTuning_Exercise/Hyperparameter_Tuning_Solutions_Clean.ipynb)
- Code: [04_batchnorm_layernorm_dropout.py](concepts_code/04_batchnorm_layernorm_dropout.py), [11_metrics_and_overfitting.py](concepts_code/11_metrics_and_overfitting.py)
- Docs: [Cheat sheet §6-7, §13, §17](docs/DL_CONCEPTS_CHEATSHEET.md#6-regularization-and-normalization), [Math §8](docs/DL_MATH.md#8-normalization-batchnorm-and-layernorm)

**Checklist**
- [ ] I can tell underfitting from overfitting by looking at train and validation curves.
- [ ] I know what changes between `model.train()` and `model.eval()`.
- [ ] I implemented early stopping that restores the best weights.
- [ ] I ran an Optuna study with a log-scale learning rate.

**Mini-project:** take the Phase 1 model, make it overfit on purpose, then fix it with two regularizers and document the curves.

---

## Phase 4: Convolutional neural networks

**Time:** 2 weeks. **Goal:** build and reason about image models.

**Must-know concepts:** convolution, kernels, stride, padding, output-size formula, pooling, receptive field, parameter counting, Conv-BN-ReLU blocks, residual connections, classic architectures (LeNet, VGG, ResNet, MobileNet), augmentation.

**In this repo**
- Notebooks: [CNNs_Solutions_Clean.ipynb](CNN_Exercise/CNNs_Solutions_Clean.ipynb), [colab 08](colab_solutions/08_cnn_fashionmnist_solved.ipynb)
- Code: [05_cnn_shapes_and_resnet_block.py](concepts_code/05_cnn_shapes_and_resnet_block.py)
- Docs: [Cheat sheet §8, §18](docs/DL_CONCEPTS_CHEATSHEET.md#8-convolutional-networks-and-transfer-learning), [Math §9](docs/DL_MATH.md#9-convolution-arithmetic), [Diagrams 7 and 17](docs/DL_DIAGRAMS.md#7-cnn-pipeline-this-repos-fashionmnist-model)

**Checklist**
- [ ] I can compute the output shape and parameter count of any conv layer by hand.
- [ ] I can explain why residual connections help very deep networks.
- [ ] I trained a CNN with augmentation and measured the difference.

**Mini-project:** a CIFAR-10 CNN reaching 80%+ test accuracy with augmentation and a small ResNet.

**Advanced:** [Modern Vision](docs/MODERN_VISION.md) (detection, segmentation, Vision Transformers).

---

## Phase 5: Transfer learning

**Time:** 1 week. **Goal:** get strong results with little data.

**Must-know concepts:** pretrained backbones, feature extraction vs fine-tuning, freezing layers, replacing the head, ImageNet normalization, discriminative learning rates, when transfer fails (domain shift).

**In this repo**
- Notebooks: [Transfer_Learning_Solutions_Clean.ipynb](CNN_Exercise/Transfer_Learning_Solutions_Clean.ipynb), [colab 09](colab_solutions/09_transfer_learning_flowers_solved.ipynb), [Visual Sort self-study](SelfStudy_IndustryCV_VisualSort/README.md)
- Docs: [Diagram 8](docs/DL_DIAGRAMS.md#8-transfer-learning-with-resnet18), [Interview A5.7](docs/DL_INTERVIEW_QUESTIONS.md#a5-convolutional-neural-networks-ch11)

**Checklist**
- [ ] I froze a ResNet18 backbone and trained only the new head.
- [ ] I fine-tuned the last block at a 10x lower learning rate and compared.
- [ ] I can explain why the input must be resized and normalized like ImageNet.

**Mini-project:** classify your own photos (3-5 classes, 50-100 images each) with a fine-tuned ResNet18 and report per-class precision and recall.

**Advanced:** [Modern Vision](docs/MODERN_VISION.md).

---

## Phase 6: Sequence models (RNN, LSTM, GRU)

**Time:** 2 weeks. **Goal:** model text and time series.

**Must-know concepts:** tokenization, padding, embeddings (one-hot vs dense, word2vec), RNN recurrence, backprop through time, vanishing gradients, LSTM gates, GRU, bidirectional RNNs, packed sequences, gradient clipping.

**In this repo**
- Apps: [simple_rnn_imdb](Krish_Naik_Bootcamp_DL/simple_rnn_imdb), [lstm_next_word](Krish_Naik_Bootcamp_DL/lstm_next_word) (Keras; source notebooks in the [reference repo](docs/REFERENCE_REPO_MAP.md))
- Code: [06_rnn_lstm_gru_pytorch.py](concepts_code/06_rnn_lstm_gru_pytorch.py), [12_word_embeddings_skipgram.py](concepts_code/12_word_embeddings_skipgram.py)
- Docs: [Cheat sheet §9, §22](docs/DL_CONCEPTS_CHEATSHEET.md#9-embeddings-and-sequence-models-rnn-lstm-gru), [Math §10](docs/DL_MATH.md#10-rnn-and-lstm-equations), [Diagrams 9-11](docs/DL_DIAGRAMS.md#9-text-pipeline-for-rnnlstm-models), [DL_Takeaways_CH12.pdf](https://github.com/yash9614/lear_deepintodl/releases/download/assets-v1/DL_Takeaways_CH12.pdf)

**Checklist**
- [ ] I can write the LSTM gate equations and explain the additive cell-state update.
- [ ] I ran the gradient-flow comparison of RNN vs LSTM.
- [ ] I used `pack_padded_sequence` for variable-length batches.

**Mini-project:** an LSTM sentiment classifier in PyTorch on IMDB, compared against a bag-of-words logistic regression baseline.

---

## Phase 7: Attention and Transformers

**Time:** 2 weeks. **Goal:** understand and fine-tune Transformers.

**Must-know concepts:** seq2seq, additive attention, scaled dot-product attention and the $\sqrt{d_k}$ scaling, multi-head attention, positional encoding, masks (padding, causal), encoder-only vs decoder-only vs encoder-decoder, tokenizers (BPE/WordPiece), fine-tuning with AdamW and warmup, PEFT/LoRA basics.

**In this repo**
- Notebooks: [Transformers_Solutions_Clean.ipynb](Transformers_Exercise/Transformers_Solutions_Clean.ipynb), [bert_spam_classification.ipynb](Download%20files/bert_spam_classification.ipynb), [gpt2_next_word_prediction.ipynb](gpt2_next_word_prediction.ipynb)
- LoRA lab: [LLM_PEFT_Exercise](LLM_PEFT_Exercise/README.md) (exercise + solution notebooks, script; instruction tuning on distilgpt2)
- Code: [07_seq2seq_attention.py](concepts_code/07_seq2seq_attention.py), [08_transformer_from_scratch.py](concepts_code/08_transformer_from_scratch.py)
- Docs: [TRANSFORMERS_IN_DEPTH.md](Krish_Naik_Bootcamp_DL/TRANSFORMERS_IN_DEPTH.md), [Cheat sheet §10-11](docs/DL_CONCEPTS_CHEATSHEET.md#11-transformers-and-fine-tuning), [Math §11-12](docs/DL_MATH.md#11-scaled-dot-product-attention), [Diagrams 12-14, 20](docs/DL_DIAGRAMS.md#13-transformer-encoder-block)

**Checklist**
- [ ] I can implement scaled dot-product and multi-head attention in PyTorch.
- [ ] I can explain why we divide by $\sqrt{d_k}$.
- [ ] I fine-tuned BERT on a classification task with an attention mask.
- [ ] I can say when to pick BERT-style vs GPT-style models.

**Mini-project:** fine-tune DistilBERT on a text dataset of your choice and serve predictions from a small Streamlit app.

---

## Phase 8: Generative models

**Time:** 1 week. **Goal:** know how models generate data.

**Must-know concepts:** autoencoders and bottlenecks, denoising AE, VAE (reparameterization, KL, ELBO), GANs (minimax, non-saturating loss, mode collapse), diffusion models at a high level, autoregressive language models.

**In this repo**
- Code: [09_autoencoder_and_vae.py](concepts_code/09_autoencoder_and_vae.py), [10_gan_1d.py](concepts_code/10_gan_1d.py)
- Diffusion demo: [20_ddpm_toy.py](concepts_code/20_ddpm_toy.py) (forward noising, noise-prediction loss, ancestral sampling)
- Docs: [GENERATIVE_AND_INTERPRETABILITY.md](Krish_Naik_Bootcamp_DL/GENERATIVE_AND_INTERPRETABILITY.md), [Cheat sheet §19-20](docs/DL_CONCEPTS_CHEATSHEET.md#19-autoencoders-and-vaes), [Math §14-15](docs/DL_MATH.md#14-kl-divergence-and-the-vae-elbo), [Diagrams 18-19](docs/DL_DIAGRAMS.md#18-variational-autoencoder)

**Checklist**
- [ ] I can derive the closed-form KL between a Gaussian and $\mathcal N(0, I)$.
- [ ] I can explain the reparameterization trick.
- [ ] I can spot mode collapse in GAN samples.

**Mini-project:** a convolutional VAE on MNIST; show reconstructions and a grid of samples from the prior.

**Advanced:** [Diffusion Models](docs/DIFFUSION_MODELS.md) (DDPM, latent diffusion, classifier-free guidance).

---

## Phase 9: Evaluation, deployment and MLOps basics

**Time:** 1 week. **Goal:** ship a model someone else can use.

**Must-know concepts:** precision/recall/F1, ROC-AUC vs PR-AUC, threshold tuning, class imbalance, calibration, saving state_dict and checkpoints, inference mode, export (torch.export / ONNX), serving with an API, input validation, monitoring and drift, reproducibility.

**In this repo**
- Code: [11_metrics_and_overfitting.py](concepts_code/11_metrics_and_overfitting.py), [13_save_load_and_deploy_basics.py](concepts_code/13_save_load_and_deploy_basics.py)
- Tracking: [Experiment tracking with MLflow](docs/EXPERIMENT_TRACKING.md)
- Apps: [ann_churn](Krish_Naik_Bootcamp_DL/ann_churn), [simple_rnn_imdb](Krish_Naik_Bootcamp_DL/simple_rnn_imdb), [lstm_next_word](Krish_Naik_Bootcamp_DL/lstm_next_word)
- Docs: [Cheat sheet §21, §23-24](docs/DL_CONCEPTS_CHEATSHEET.md#21-evaluation-metrics-and-class-imbalance), [Diagrams 15, 21](docs/DL_DIAGRAMS.md#15-tabular-ann-deployment-flow), [INDUSTRY_PRACTICAL_PATTERNS.md](Krish_Naik_Bootcamp_DL/INDUSTRY_PRACTICAL_PATTERNS.md)

**Checklist**
- [ ] I chose a decision threshold on validation data and reported test metrics at that threshold.
- [ ] I saved and reloaded a model plus its preprocessing, and got identical predictions.
- [ ] I wrapped a model in a FastAPI or Streamlit endpoint.

**Mini-project:** deploy the Phase 1 or Phase 5 model behind FastAPI with input validation, a Dockerfile, and a README.

**Advanced:** [Production MLOps](docs/PRODUCTION_MLOPS.md) (monitoring, drift, serving options, feature stores) and [Large-Scale Training](docs/LARGE_SCALE_TRAINING.md).

---

## Phase 10: Capstone and interview prep

**Time:** 2-3 weeks. **Goal:** one portfolio-grade project and confident interview answers.

**In this repo:** [MUST_DO_PROJECTS.md](Krish_Naik_Bootcamp_DL/MUST_DO_PROJECTS.md), [DL_INTERVIEW_QUESTIONS.md](docs/DL_INTERVIEW_QUESTIONS.md) (Parts A-C), [QUIZ.md](Krish_Naik_Bootcamp_DL/QUIZ.md), [MUST_KNOW_CONCEPTS.md](docs/MUST_KNOW_CONCEPTS.md)

**Checklist**
- [ ] Capstone: data pipeline, baseline, deep model, error analysis, deployed demo, written report.
- [ ] I can whiteboard backprop for a 2-layer network and attention from scratch.
- [ ] I answered every question in Parts A-C out loud.
- [ ] I scored 90%+ on [QUIZ.md](Krish_Naik_Bootcamp_DL/QUIZ.md).

**Capstone ideas:** document classifier with a fine-tuned Transformer and a RAG-style search demo; defect detection with transfer learning; demand forecasting with an LSTM vs a gradient-boosting baseline.
- Worked capstone: [SMS spam classifier with LoRA, MLflow and Streamlit](Capstone_Spam_LoRA/README.md) (spec, success criteria, measured results)

---

## Advanced reading (industry gaps)

These notes address common gaps for stronger industry readiness and interview depth:

| Gap | Note | When to read |
|-----|------|--------------|
| Modern vision beyond CNNs | [MODERN_VISION.md](docs/MODERN_VISION.md) | After Phase 5 |
| Current diffusion practices | [DIFFUSION_MODELS.md](docs/DIFFUSION_MODELS.md) | After Phase 8 |
| Large-scale training systems | [LARGE_SCALE_TRAINING.md](docs/LARGE_SCALE_TRAINING.md) | After Phase 2 or 9 |
| Production MLOps | [PRODUCTION_MLOPS.md](docs/PRODUCTION_MLOPS.md) | After Phase 9 |

---

## Companion reading: *Fundamentals of Deep Learning*

Chapter-by-chapter notes on the book (Buduma, Buduma, Papa; O'Reilly, 2nd ed.) are in [docs/pdf_notes/fundamentals_of_dl/](docs/pdf_notes/fundamentals_of_dl/README.md). Read the matching chapter alongside each phase.

---

## Progress tracker

| Phase | Topic | Weeks | Status | Date done |
|---|---|---|---|---|
| 0 | Prerequisites | 1-2 | ⬜ | |
| 1 | Neural networks | 2 | ⬜ | |
| 2 | Optimization | 1 | ⬜ | |
| 3 | Regularization and tuning | 1 | ⬜ | |
| 4 | CNNs | 2 | ⬜ | |
| 5 | Transfer learning | 1 | ⬜ | |
| 6 | Sequence models | 2 | ⬜ | |
| 7 | Attention and Transformers | 2 | ⬜ | |
| 8 | Generative models | 1 | ⬜ | |
| 9 | Deployment and MLOps | 1 | ⬜ | |
| 10 | Capstone and interviews | 2-3 | ⬜ | |

Change ⬜ to ✅ as you finish each phase.

*Last updated: 2026-12-21*

---

<!-- footnav -->
**[← Back to README](./README.md)** · [Docs map](./docs/README.md) · Next: [Must-know concepts](./docs/MUST_KNOW_CONCEPTS.md) →
<!-- /footnav -->
