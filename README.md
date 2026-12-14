# lear_deepintodl

A hands-on **Deep Learning study repository**: a structured learning path, concept notes with formulas and diagrams, solved PyTorch practice notebooks, quizzes, and small Streamlit apps.

It combines Krish Naik bootcamp materials (sourced from [Nrish_Karik_SataDience](https://github.com/yash9614/Nrish_Karik_SataDience)), Codebasics Deep Learning exercises and takeaway PDFs, and foundational concepts from *Fundamentals of Deep Learning* (Buduma et al.).

> 🗺️ **Start here: [the Deep Learning Roadmap (ROADMAP.md)](ROADMAP.md)**: 11 phases from prerequisites to deployment/MLOps and a capstone, each with goals, must-know concepts, links to the notebooks and scripts in this repo, a checklist, a mini-project and a time estimate.

> **Fastest way in:** read the [Concepts Cheat Sheet](docs/DL_CONCEPTS_CHEATSHEET.md), skim the [Diagrams](docs/DL_DIAGRAMS.md), then follow the [Learning Roadmap](Krish_Naik_Bootcamp_DL/DL_LEARNING_ROADMAP.md) phase by phase.

## Contents

- [What is in this repo](#what-is-in-this-repo)
- [Learning path](#learning-path)
- [Concepts and diagrams](#concepts-and-diagrams)
- [Practice notebooks](#practice-notebooks)
- [Concept code](#concept-code)
- [Streamlit apps](#streamlit-apps)
- [Prerequisites and setup](#prerequisites-and-setup)
- [Repository structure](#repository-structure)
- [Reference repository](#reference-repository)
- [How to study with this repo](#how-to-study-with-this-repo)

---

## What is in this repo

| Area | What you get | Start with |
|---|---|---|
| Roadmap | 11-phase path (prerequisites → deployment/MLOps → capstone), 14 to 18 weeks, with checklists and mini-projects | [ROADMAP.md](ROADMAP.md) |
| Concepts | Formula-first cheat sheet (24 sections) with gotchas, plus 41 Mermaid diagrams | [docs/DL_CONCEPTS_CHEATSHEET.md](docs/DL_CONCEPTS_CHEATSHEET.md) |
| Math | Derivations: backprop, softmax + CE, Adam, BatchNorm/LayerNorm, conv arithmetic, LSTM, attention and √d_k, VAE ELBO, GAN minimax | [docs/DL_MATH.md](docs/DL_MATH.md) |
| Must-know concepts | 50-item checklist (40 core + 10 book extras) with formulas and links | [docs/MUST_KNOW_CONCEPTS.md](docs/MUST_KNOW_CONCEPTS.md) |
| Concept code | 16 small runnable PyTorch scripts: loss landscape and momentum, interpretability and score matching on top of backprop by hand, init, LR schedules, LayerNorm, ResNet block, LSTM, attention, Transformer, VAE, GAN, metrics, embeddings, deployment | [concepts_code/](concepts_code/README.md) |
| Learning path (original) | 7-phase roadmap with checkpoints, 4 to 8 weeks | [DL_LEARNING_ROADMAP.md](Krish_Naik_Bootcamp_DL/DL_LEARNING_ROADMAP.md) |
| Practice | Solved PyTorch notebooks (clean versions plus full solutions) | [Practice notebooks](#practice-notebooks) |
| Revision | 32 DL MCQs, 40 ML MCQs, 203 interview questions with answers | [DL_INTERVIEW_QUESTIONS.md](docs/DL_INTERVIEW_QUESTIONS.md) · [QUIZ.md](Krish_Naik_Bootcamp_DL/QUIZ.md) |
| Gap analysis | What is covered, what was added, bugs found in existing notebooks (now fixed) and a changelog | [docs/GAP_ANALYSIS.md](docs/GAP_ANALYSIS.md) |
| Projects | Streamlit apps and a must-do project list | [MUST_DO_PROJECTS.md](Krish_Naik_Bootcamp_DL/MUST_DO_PROJECTS.md) |
| Course material | Codebasics takeaway PDFs for chapters 7 to 13 | [Repository structure](#repository-structure) |
| Resources | Free books, courses, key papers and free compute (links checked) | [docs/RESOURCES.md](docs/RESOURCES.md) |
| Book notes | Chapter-by-chapter notes (ch. 1-11) on *Fundamentals of Deep Learning* (Buduma et al., 2nd ed.), mapped to the math, diagrams, questions and code in this repo | [docs/pdf_notes/fundamentals_of_dl/](docs/pdf_notes/fundamentals_of_dl/README.md) |

---

## Learning path

The detailed, up-to-date version with checklists, mini-projects and time estimates is **[ROADMAP.md](ROADMAP.md)**. The overview below follows the original 7-phase plan.

```mermaid
flowchart TD
    A["Phase 0: Prerequisites"] --> B["Phase 1: Neural Networks"]
    B --> C["Phase 2: Training and Regularization"]
    C --> D["Phase 3: CNNs and Transfer Learning"]
    D --> E["Phase 4: Sequence Models"]
    E --> F["Phase 5: Attention and Transformers"]
    F --> G["Phase 6: Consolidation and Projects"]

    style A fill:#e1f5fe
    style B fill:#fff3e0
    style C fill:#fff3e0
    style D fill:#e8f5e9
    style E fill:#e8f5e9
    style F fill:#f3e5f5
    style G fill:#fce4ec
```

| Phase | Focus | Concepts | Key practice |
|---|---|---|---|
| 0 | Prerequisites | Supervised learning, validation split, bias-variance | [ML_QUIZ.md](Krish_Naik_Bootcamp_DL/ML_QUIZ.md) as a self-check |
| 1 | Neural networks | Neuron, activations, losses, backprop, training loop | [Neural Networks notebook](NeuralNetworks_PyTorch_Exercise/Neural_Networks_PyTorch_Solutions_Clean.ipynb) |
| 2 | Training and regularization | Optimizers, Dropout, weight decay, BatchNorm, tuning | [Training Algorithms](Model_Optimization_Training_Exercises/Training_Algorithms_Solutions_Clean.ipynb) · [Regularization](Model_Optimization_Regularization_Exercise/Regularization_Solutions_Clean.ipynb) · [Hyperparameter Tuning](Model_Optimization_HyperparameterTuning_Exercise/Hyperparameter_Tuning_Solutions_Clean.ipynb) |
| 3 | CNNs | Convolution, pooling, augmentation, transfer learning | [CNN notebook](CNN_Exercise/CNNs_Solutions_Clean.ipynb) · [Transfer Learning](CNN_Exercise/Transfer_Learning_Solutions_Clean.ipynb) · [Self-study: Visual Sort](SelfStudy_IndustryCV_VisualSort/README.md) |
| 4 | Sequence models | Embeddings, RNN, LSTM, GRU, seq2seq | [Streamlit apps](#streamlit-apps) · [Reference repo notebooks](docs/REFERENCE_REPO_MAP.md) · [CH12 takeaways](DL_Takeaways_CH12.pdf) |
| 5 | Transformers | Attention, multi-head, BERT fine-tuning, GPT-2 | [Transformers notebook](Transformers_Exercise/Transformers_Solutions_Clean.ipynb) · [GPT-2 notebook](gpt2_next_word_prediction.ipynb) |
| 6 | Consolidation | Revision and an end-to-end project | [Quizzes](Krish_Naik_Bootcamp_DL/QUIZ.md) · [Must-do projects](Krish_Naik_Bootcamp_DL/MUST_DO_PROJECTS.md) |

---

## Concepts and diagrams

New in the `docs/` folder:

| Document | What it covers |
|---|---|
| [DL Concepts Cheat Sheet](docs/DL_CONCEPTS_CHEATSHEET.md) | Neurons, activations, losses, backprop, optimizers, regularization, tuning, CNNs, RNN/LSTM/GRU, attention, Transformers, data preparation, reading loss curves; Part 2 adds initialization, LR schedules, LayerNorm, classic CNN architectures, autoencoders/VAE, GANs, metrics, embeddings, deployment and training tricks. Each section has formulas, the notebook or script to practice in, and common gotchas. |
| [DL Diagrams](docs/DL_DIAGRAMS.md) | 41 diagrams: roadmap, training loop, forward and backward flow, activation and loss chooser, curve diagnosis, regularization map, this repo's CNN shapes, ResNet18 transfer learning, text pipeline, LSTM cell, attention, Transformer block, BERT fine-tuning, tabular deployment flow, repo map, residual block, VAE, GAN step, causal mask, early stopping, normalization chooser; Part 3 adds a backprop computational graph, optimizer family tree, bias-variance flow, BatchNorm vs LayerNorm axes, QKV attention, multi-head attention, Transformer families, LoRA, RAG, MLOps pipeline, a debugging flowchart and the KV cache; Part 4 adds why training is hard, style transfer, PCA vs autoencoders, word2vec, beam search, the three generative families and an interpretability chooser. |
| [Math for DL](docs/DL_MATH.md) | 20 sections of derivations in GitHub math (sections 16-20 add the Hessian, information theory, Gram matrices, PCA/SVD and score matching): shapes, chain rule, Jacobians, losses, softmax + CE gradient, 2-layer backprop, GD/momentum/Adam, BatchNorm/LayerNorm, conv arithmetic, RNN/LSTM, attention, positional encoding, initialization, KL and the VAE ELBO, GAN minimax. |
| [Must-Know Concepts](docs/MUST_KNOW_CONCEPTS.md) | 50 concepts as a checklist (40 core + 10 extras from the book notes), each with a formula or one-line explanation and a link to the math, diagram or code. |
| [Resources](docs/RESOURCES.md) | Free books, courses, explainers, key papers by roadmap phase, and free compute. |
| [DL Interview Questions](docs/DL_INTERVIEW_QUESTIONS.md) | 203 questions with answers: all 73 in the original bank, 60 new questions (basic to advanced) on initialization, schedules, normalization, architectures, generative models, metrics, debugging and deployment, and Part C (40) on math derivations, coding, debugging scenarios and recent topics (LoRA, RAG, quantization, mixed precision, KV cache), and Part D (30) from *Fundamentals of Deep Learning*. |
| [Gap Analysis](docs/GAP_ANALYSIS.md) | Coverage matrix against a full DL curriculum, run log for the concept scripts, bugs found in existing code (fixed in update 3) and a changelog. |
| [Reference Repo Map](docs/REFERENCE_REPO_MAP.md) | What lives in the reference repo's `DL/` folder, how Keras maps to PyTorch, notes on the reference notebooks, and how to run the apps. |

Existing deep-dive notes (all in [Krish_Naik_Bootcamp_DL](Krish_Naik_Bootcamp_DL/README.md)):

| Document | Description |
|---|---|
| [Most Important Concepts](Krish_Naik_Bootcamp_DL/MOST_IMPORTANT_CONCEPTS.md) | Highlighted must-master ideas and beginner mistakes |
| [Industry Practical Patterns](Krish_Naik_Bootcamp_DL/INDUSTRY_PRACTICAL_PATTERNS.md) | Common techniques and sensible defaults |
| [Interview Questions](Krish_Naik_Bootcamp_DL/INTERVIEW_QUESTIONS.md) | Questions with industrial relevance |
| [Transformers in Depth](Krish_Naik_Bootcamp_DL/TRANSFORMERS_IN_DEPTH.md) | Attention math, architecture, variants |
| [Fundamentals DL Summary](Krish_Naik_Bootcamp_DL/FUNDAMENTALS_DL_SUMMARY.md) | High-level book takeaways |
| [Foundations Supplement](Krish_Naik_Bootcamp_DL/FOUNDATIONS_SUPPLEMENT.md) | Entropy and KL, backprop intuition, mini-batch theory, linear algebra |
| [Expanded Concepts](Krish_Naik_Bootcamp_DL/BOOK_CONCEPTS_EXPANDED.md) | Optimizers, CNNs, autoencoders |
| [Generative and Interpretability](Krish_Naik_Bootcamp_DL/GENERATIVE_AND_INTERPRETABILITY.md) | GANs, VAEs, interpretability |
| [Reinforcement Learning](Krish_Naik_Bootcamp_DL/REINFORCEMENT_LEARNING_SUMMARY.md) | MDPs, policy gradients, DQN |
| [Notes](Krish_Naik_Bootcamp_DL/NOTES.md) | Structured concept summaries |

### How the pieces fit together

```mermaid
flowchart LR
    DATA["Data and preprocessing"] --> MODEL["Model: layers and activations"]
    MODEL --> LOSS["Loss function"]
    LOSS --> BP["Backpropagation"]
    BP --> OPT["Optimizer update"]
    OPT --> MODEL
    MODEL --> EVAL["Validation: curves and metrics"]
    EVAL --> REG["Regularization and tuning"]
    REG --> MODEL
    MODEL --> ARCH["Architectures: CNN, RNN/LSTM, Transformer"]
```

---

## Practice notebooks

```mermaid
graph LR
    A["Foundations"] --> B["Neural Nets"]
    B --> C["Optimizers"]
    C --> D["Regularization"]
    D --> E["Tuning"]
    E --> F["CNNs"]
    F --> G["Transfer Learning"]
    G --> H["Transformers"]

    style A fill:#bbdefb
    style H fill:#c8e6c9
```

| Topic | Clean solution notebook | Dataset |
|---|---|---|
| Neural networks | [Neural_Networks_PyTorch_Solutions_Clean.ipynb](NeuralNetworks_PyTorch_Exercise/Neural_Networks_PyTorch_Solutions_Clean.ipynb) | Habitat CSV (in folder) |
| Training algorithms | [Training_Algorithms_Solutions_Clean.ipynb](Model_Optimization_Training_Exercises/Training_Algorithms_Solutions_Clean.ipynb) | FashionMNIST (auto-download) |
| Regularization | [Regularization_Solutions_Clean.ipynb](Model_Optimization_Regularization_Exercise/Regularization_Solutions_Clean.ipynb) | AtliQ churn CSV (in folder) |
| Hyperparameter tuning | [Hyperparameter_Tuning_Solutions_Clean.ipynb](Model_Optimization_HyperparameterTuning_Exercise/Hyperparameter_Tuning_Solutions_Clean.ipynb) | FashionMNIST (auto-download) |
| CNNs | [CNNs_Solutions_Clean.ipynb](CNN_Exercise/CNNs_Solutions_Clean.ipynb) | FashionMNIST (auto-download) |
| Transfer learning | [Transfer_Learning_Solutions_Clean.ipynb](CNN_Exercise/Transfer_Learning_Solutions_Clean.ipynb) | Oxford Flowers102 (auto-download) |
| Transformers | [Transformers_Solutions_Clean.ipynb](Transformers_Exercise/Transformers_Solutions_Clean.ipynb) | COVID tweets CSV (in folder) |

Each exercise folder also holds the blank exercise notebook and the full solution notebook. [colab_solutions/](colab_solutions/README.md) has ten Colab-ready solved notebooks. Run once as written, change one thing, re-run, and note what changed.

Extra notebooks: [gpt2_next_word_prediction.ipynb](gpt2_next_word_prediction.ipynb) (GPT-2 next-token prediction) and [bert_spam_classification.ipynb](Download%20files/bert_spam_classification.ipynb) (frozen BERT plus a small head for SMS spam).

---

## Concept code

[concepts_code/](concepts_code/README.md) holds 16 small PyTorch scripts for concepts the course notebooks don't implement. Each runs on CPU in seconds with synthetic data:

| # | Script | Concept |
|---|---|---|
| 01 | [mlp_from_scratch_numpy](concepts_code/01_mlp_from_scratch_numpy.py) | Perceptron vs MLP, manual backprop, gradient check |
| 02 | [weight_init_and_gradient_flow](concepts_code/02_weight_init_and_gradient_flow.py) | Xavier/Kaiming, vanishing/exploding gradients, clipping |
| 03 | [optimizers_and_lr_schedules](concepts_code/03_optimizers_and_lr_schedules.py) | SGD to AdamW, StepLR, cosine, warmup, OneCycle, plateau |
| 04 | [batchnorm_layernorm_dropout](concepts_code/04_batchnorm_layernorm_dropout.py) | Normalization layers and train/eval behaviour |
| 05 | [cnn_shapes_and_resnet_block](concepts_code/05_cnn_shapes_and_resnet_block.py) | Conv math, receptive field, residual block |
| 06 | [rnn_lstm_gru_pytorch](concepts_code/06_rnn_lstm_gru_pytorch.py) | RNN vs LSTM vs GRU, gradient flow through time, packing |
| 07 | [seq2seq_attention](concepts_code/07_seq2seq_attention.py) | Encoder-decoder with additive attention |
| 08 | [transformer_from_scratch](concepts_code/08_transformer_from_scratch.py) | Attention, masks, multi-head, positional encoding |
| 09 | [autoencoder_and_vae](concepts_code/09_autoencoder_and_vae.py) | AE, denoising AE, VAE, anomaly detection |
| 10 | [gan_1d](concepts_code/10_gan_1d.py) | GAN training and mode collapse |
| 11 | [metrics_and_overfitting](concepts_code/11_metrics_and_overfitting.py) | Precision/recall/F1/AUC, thresholds, early stopping |
| 12 | [word_embeddings_skipgram](concepts_code/12_word_embeddings_skipgram.py) | word2vec skip-gram |
| 13 | [save_load_and_deploy_basics](concepts_code/13_save_load_and_deploy_basics.py) | Checkpoints, inference mode, export |

Bugs found in a few existing notebooks (softmax before `CrossEntropyLoss`, scaler leakage, IMDB app word ids) have been fixed; details and verification are in [docs/GAP_ANALYSIS.md](docs/GAP_ANALYSIS.md#bugs-and-quirks-found-in-existing-code).

---

## Streamlit apps

Three small apps in [Krish_Naik_Bootcamp_DL](Krish_Naik_Bootcamp_DL/README.md#practical-dl-projects-streamlit-apps-included). They use TensorFlow/Keras and need trained model files that are not stored in this repo (`*.h5` and `*.pkl` are git-ignored). Copy them from the reference repo as described in the [Reference Repo Map](docs/REFERENCE_REPO_MAP.md#running-the-streamlit-apps-from-this-repo).

| App | What it does | Concept |
|---|---|---|
| [ann_churn](Krish_Naik_Bootcamp_DL/ann_churn) | Predicts customer churn probability | Tabular ANN, encoders, scaler |
| [simple_rnn_imdb](Krish_Naik_Bootcamp_DL/simple_rnn_imdb) | Classifies IMDB review sentiment | Embedding plus SimpleRNN |
| [lstm_next_word](Krish_Naik_Bootcamp_DL/lstm_next_word) | Predicts the next word of Hamlet text | Embedding plus LSTM/GRU, softmax over vocabulary |

---

## Prerequisites and setup

**You should already know:** Python, NumPy, Pandas, basic supervised learning (train/validation/test, overfitting, metrics). The [ML quiz](Krish_Naik_Bootcamp_DL/ML_QUIZ.md) is a quick check.

**Easiest option:** open any notebook in [Google Colab](https://colab.research.google.com/) (File, then Upload notebook, or paste the raw GitHub URL) and use a GPU runtime for the CNN, transfer learning and Transformer notebooks.

**Local setup** (Python 3.10 or newer):

```bash
git clone https://github.com/yash9614/lear_deepintodl.git
cd lear_deepintodl
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install torch torchvision pandas numpy scikit-learn matplotlib seaborn optuna transformers datasets jupyter
# concept scripts only need: pip install -r concepts_code/requirements.txt
jupyter lab
```

For the Streamlit apps, use each app's own `requirements.txt` (it pins TensorFlow 2.15) in a separate environment.

---

## Repository structure

```text
lear_deepintodl/
├── README.md                              # you are here
├── ROADMAP.md                             # 11-phase study roadmap with checklists
├── docs/                                  # concepts, math, diagrams, interview answers, gap analysis
│   ├── DL_CONCEPTS_CHEATSHEET.md
│   ├── DL_DIAGRAMS.md
│   ├── DL_INTERVIEW_QUESTIONS.md
│   ├── DL_MATH.md
│   ├── MUST_KNOW_CONCEPTS.md
│   ├── RESOURCES.md
│   ├── pdf_notes/fundamentals_of_dl/      # chapter notes (ch. 1-11) + index
│   ├── GAP_ANALYSIS.md
│   └── REFERENCE_REPO_MAP.md
├── concepts_code/                         # 16 runnable PyTorch concept demos
├── Krish_Naik_Bootcamp_DL/                # roadmap, notes, quizzes, interview prep, apps
│   ├── DL_LEARNING_ROADMAP.md
│   ├── MOST_IMPORTANT_CONCEPTS.md ...     # concept notes (see tables above)
│   ├── QUIZ.md, ML_QUIZ.md
│   └── ann_churn/, simple_rnn_imdb/, lstm_next_word/   # Streamlit apps
├── PyTorch_Exercise/                      # Phase 1: tensors and PyTorch basics
├── NeuralNetworks_PyTorch_Exercise/       # Phase 1: first network (habitat data)
├── NeuralNetworks_Training_Exercise/      # Phase 1-2: training on agriculture data
├── Model_Optimization_Training_Exercises/       # Phase 2: optimizers
├── Model_Optimization_Regularization_Exercise/  # Phase 2: Dropout, L2, BatchNorm
├── Model_Optimization_HyperparameterTuning_Exercise/  # Phase 2: grid, random, Optuna
├── CNN_Exercise/                          # Phase 3: CNN and transfer learning
├── SelfStudy_IndustryCV_VisualSort/       # Phase 3: transfer-learning self-study
├── Transformers_Exercise/                 # Phase 5: BERT fine-tuning
├── gpt2_next_word_prediction.ipynb        # Phase 5: GPT-2 demo
├── Download files/                        # BERT spam classification + SMS spam data
├── colab_solutions/                       # 10 Colab-ready solved notebooks
├── cmqs of ld/                            # extra DL/PyTorch quiz answers
├── DL_Takeaways_CH7.pdf ... CH13.pdf      # Codebasics chapter takeaways
├── DeepLearning.docx                      # course notes document
├── ML_Quiz_Txt.txt                        # plain-text ML quiz
├── TELUSKO_Plan.txt, Telusko_Agentic_AI_Python_Playbook.pdf  # agentic AI material (outside the DL core)
└── random_files/                          # miscellaneous reference files
```

Codebasics chapter map: CH7 PyTorch neural networks, CH8 optimizers, CH9 regularization, CH10 hyperparameter tuning, CH11 CNNs, CH12 sequence models, CH13 Transformers.

---

## Reference repository

The Keras notebooks, datasets, trained models and PDF slides that this repo's notes were built from live in [Nrish_Karik_SataDience](https://github.com/yash9614/Nrish_Karik_SataDience/tree/main/DL). The [Reference Repo Map](docs/REFERENCE_REPO_MAP.md) lists each file, the concept it teaches, where it is covered here, and a Keras to PyTorch translation table.

---

## How to study with this repo

1. Read the matching section of the [Concepts Cheat Sheet](docs/DL_CONCEPTS_CHEATSHEET.md), look at its diagram, and run the matching [concept script](concepts_code/README.md) if there is one.
2. Follow the phase in the [Roadmap](ROADMAP.md) (or the original [Learning Roadmap](Krish_Naik_Bootcamp_DL/DL_LEARNING_ROADMAP.md)), check the derivation in [DL_MATH.md](docs/DL_MATH.md), and run the clean notebook.
3. Change one thing (learning rate, a layer, Dropout) and note the effect on train and validation loss.
4. Answer the matching [interview questions](Krish_Naik_Bootcamp_DL/INTERVIEW_QUESTIONS.md), then check yourself against the [answers](docs/DL_INTERVIEW_QUESTIONS.md).
5. Test yourself with the [DL quiz](Krish_Naik_Bootcamp_DL/QUIZ.md) and tick off the [must-know concepts](docs/MUST_KNOW_CONCEPTS.md).
6. After Phase 5, build a small end-to-end project from [MUST_DO_PROJECTS.md](Krish_Naik_Bootcamp_DL/MUST_DO_PROJECTS.md).

---

**Last updated**: 2026-12-14
