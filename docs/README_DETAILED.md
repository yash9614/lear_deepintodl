# lear_deepintodl: detailed guide

<!-- nav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · [Roadmap](../ROADMAP.md)
<!-- /nav -->

The full learning tracks, complete contents, notebooks and setup options. For a short introduction, see the [main README](../README.md).

## Contents

- [Start here](#start-here)
- [Contents](#contents)
- [Recommended learning tracks](#recommended-learning-tracks)
- [What is in this repo](#what-is-in-this-repo)
- [Learning path](#learning-path)
- [Docs map](#docs-map)
- [Practice notebooks](#practice-notebooks)
- [Concept code](#concept-code)
- [MLOps example](#mlops-example)
- [Streamlit apps](#streamlit-apps)
- [Setup](#setup)
- [Convenience commands](#convenience-commands)
- [How to use this repo](#how-to-use-this-repo)
- [Repository structure](#repository-structure)
- [Reference repository](#reference-repository)
- [Related repositories](#related-repositories)
- [Maintenance](#maintenance)

---

## Start here

1. **Pick your pace:** use a [compressed 2-, 4- or 8-week path](../START_HERE.md), or the full [ROADMAP](../ROADMAP.md): 11 phases, prerequisites to deployment and a capstone, 16 to 18 weeks at 1 to 2 hours a day (the sum of its phase estimates).
2. **Learn a phase:** read its [cheat sheet](../docs/DL_CONCEPTS_CHEATSHEET.md) sections, glance at the [diagram](../docs/DL_DIAGRAMS.md), run the matching [script](../concepts_code/README.md) and notebook.
3. **Check yourself:** tick the [must-know items](../docs/MUST_KNOW_CONCEPTS.md) and answer the [interview questions](../docs/DL_INTERVIEW_QUESTIONS.md) out loud.
4. **Choose a track:** for the full-length topics, see [Recommended learning tracks](#recommended-learning-tracks) instead of reading everything in order.
5. **Lost?** The [docs map](../docs/README.md) says which document answers which question.

In a hurry: cheat sheet → diagrams → roadmap, and run `python concepts_code/run_all.py` to see every concept in action (about a minute on a laptop CPU).

## Contents

- [Choose a time-boxed path](../README.md#choose-a-time-boxed-path)
- [Companion repositories](../README.md#companion-repositories)
- [Start here](#start-here)
- [Recommended learning tracks](#recommended-learning-tracks)
- [What is in this repo](#what-is-in-this-repo)
- [Learning path](#learning-path)
- [Docs map](#docs-map)
- [Practice notebooks](#practice-notebooks)
- [Concept code](#concept-code)
- [MLOps example](#mlops-example)
- [Streamlit apps](#streamlit-apps)
- [Setup](#setup)
- [How to use this repo](#how-to-use-this-repo)
- [Repository structure](#repository-structure)
- [Reference repository](#reference-repository)
- [Related repositories](#related-repositories)
- [Maintenance](#maintenance)

---

## Recommended learning tracks

The repo is large, so don't read it straight through. The tracks below are the full-length versions. If you have limited time, use [START_HERE.md](../START_HERE.md): the [4-week path](../START_HERE.md#4-week-core--one-track-40-hours) compresses Core into two weeks and adds two weeks on one chosen track. For the full tracks, do the **Core track** first; after that, each other track stands on its own. Details and a progress checklist are in the [ROADMAP](../ROADMAP.md#recommended-learning-tracks); the [How the pieces fit together](../docs/HOW_IT_FITS_TOGETHER.md) page shows how the tracks connect the notes, code and interview prep.

| Track | Phases | Scope (at 1–2 h/day) | Start here |
|---|---|---|---|
| **1. Core** | 0–3 + basic CNN | About 6–8 weeks | [Phase 0](../ROADMAP.md#phase-0-prerequisites-python-numpy-and-math) · [Phase 1](../ROADMAP.md#phase-1-neural-networks-ann) · scripts [01](../concepts_code/01_mlp_from_scratch_numpy.py)–[04](../concepts_code/04_batchnorm_layernorm_dropout.py) |
| **2. Vision** | 4–5 | About 3 weeks | [Phase 4](../ROADMAP.md#phase-4-convolutional-neural-networks) · [Phase 5](../ROADMAP.md#phase-5-transfer-learning) · [Modern vision](../docs/MODERN_VISION.md) |
| **3. Sequence / LLM** | 6–7 + LoRA/PEFT | About 4–5 weeks | [Phase 6](../ROADMAP.md#phase-6-sequence-models-rnn-lstm-gru) · [Phase 7](../ROADMAP.md#phase-7-attention-and-transformers) · [LoRA lab](../LLM_PEFT_Exercise/README.md) |
| **4. Generative** | 8 | About 1–2 weeks | [Phase 8](../ROADMAP.md#phase-8-generative-models) · [Diffusion models](../docs/DIFFUSION_MODELS.md) |
| **5. Production** | 9 + MLOps notes | About 1–2 weeks | [Phase 9](../ROADMAP.md#phase-9-evaluation-deployment-and-mlops-basics) · [Production checklist](../docs/PRODUCTION_CHECKLIST.md) · [Case studies](../docs/END_TO_END_CASE_STUDIES.md) · [MLOps example](../MLOps_End_to_End/README.md) |

**Interview prep, any track:** [2-week shortlist (50 questions)](../docs/INTERVIEW_2WEEK_SHORTLIST.md) · [4 timed mock interviews](../docs/MOCK_INTERVIEWS_30MIN.md) · [coding drills from scratch](../docs/CODING_DRILLS_FROM_SCRATCH.md). Phase 10 (capstone, 2–3 weeks) comes after the tracks you choose.

The full linear ROADMAP is **16–18 weeks**, adding up Phases 0–10. The tracks are not meant to be added together: Core already includes basic CNNs, which the Vision track covers again, and the track estimates include extras (LoRA/PEFT, diffusion or MLOps) beyond their phases. See [how START_HERE relates to the longer routes](../START_HERE.md#how-this-page-relates-to-the-roadmap-and-learning-tracks).

## What is in this repo

| Area | What you get | Open |
|---|---|---|
| Compressed paths | 2-, 4- and 8-week plans with minimum reading, code and questions | [START_HERE.md](../START_HERE.md) |
| Roadmap | 11 phases with goals, checklists, mini-projects and time estimates | [ROADMAP.md](../ROADMAP.md) |
| Concepts | 28-section formula-first cheat sheet with gotchas | [Cheat sheet](../docs/DL_CONCEPTS_CHEATSHEET.md) |
| Math | 20 sections of short derivations (backprop to score matching) | [Math for DL](../docs/DL_MATH.md) |
| Diagrams | 52 Mermaid diagrams: flows, architectures, "what to do when" trees | [Diagrams](../docs/DL_DIAGRAMS.md) |
| Checklist | 50 must-know concepts to tick off | [Must-know](../docs/MUST_KNOW_CONCEPTS.md) |
| Interview prep | 243 questions with spoken-length answers, in four parts plus Sections D6–D7 | [Interview Q&A](../docs/DL_INTERVIEW_QUESTIONS.md) |
| Code | 21 runnable CPU demos plus solved notebooks and one end-to-end MLOps example | [concepts_code](../concepts_code/README.md) · [notebooks](#practice-notebooks) |
| Book notes | Chapters 1–11 of *Fundamentals of Deep Learning*, mapped to the rest | [Book notes](../docs/pdf_notes/fundamentals_of_dl/README.md) |
| Course notes | Original Krish Naik notes, quizzes (32 DL + 40 ML MCQs), project ideas | [Krish_Naik_Bootcamp_DL](../Krish_Naik_Bootcamp_DL/README.md) |
| Resources | Free books, courses and papers (links checked) | [Resources](../docs/RESOURCES.md) |

---

## Learning path

The [ROADMAP](../ROADMAP.md) is the single source for the full path; this table only points into it. Vision (phases 4–5) and sequence (6–7) branches can be done in either order.

```mermaid
flowchart LR
    P0["0 Prerequisites"] --> P1["1 Neural networks"] --> P2["2 Optimization"] --> P3["3 Regularization<br/>and tuning"]
    P3 --> P4["4 CNNs"] --> P5["5 Transfer<br/>learning"]
    P3 --> P6["6 RNN, LSTM,<br/>GRU"] --> P7["7 Transformers"]
    P5 --> P8["8 Generative<br/>models"]
    P7 --> P8
    P8 --> P9["9 Deployment<br/>and MLOps"] --> P10["10 Capstone"]
```

| Phase | Focus | Practice in this repo |
|---|---|---|
| 0 | [Prerequisites](../ROADMAP.md#phase-0-prerequisites-python-numpy-and-math) | [ML quiz](../Krish_Naik_Bootcamp_DL/ML_QUIZ.md) as a self-check · [Math §1–3](../docs/DL_MATH.md#1-vectors-matrices-and-shapes) |
| 1 | [Neural networks](../ROADMAP.md#phase-1-neural-networks-ann) | [Neural networks notebook](../NeuralNetworks_PyTorch_Exercise/Neural_Networks_PyTorch_Solutions_Clean.ipynb) · script [01](../concepts_code/01_mlp_from_scratch_numpy.py) |
| 2 | [Optimization](../ROADMAP.md#phase-2-optimization) | [Training algorithms notebook](../Model_Optimization_Training_Exercises/Training_Algorithms_Solutions_Clean.ipynb) · scripts [02](../concepts_code/02_weight_init_and_gradient_flow.py), [03](../concepts_code/03_optimizers_and_lr_schedules.py), [14](../concepts_code/14_loss_landscape_and_momentum.py) |
| 3 | [Regularization and tuning](../ROADMAP.md#phase-3-regularization-and-tuning) | [Regularization](../Model_Optimization_Regularization_Exercise/Regularization_Solutions_Clean.ipynb) · [Hyperparameter tuning](../Model_Optimization_HyperparameterTuning_Exercise/Hyperparameter_Tuning_Solutions_Clean.ipynb) · script [04](../concepts_code/04_batchnorm_layernorm_dropout.py) |
| 4 | [Convolutional neural networks](../ROADMAP.md#phase-4-convolutional-neural-networks) | [CNN notebook](../CNN_Exercise/CNNs_Solutions_Clean.ipynb) · script [05](../concepts_code/05_cnn_shapes_and_resnet_block.py) |
| 5 | [Transfer learning](../ROADMAP.md#phase-5-transfer-learning) | [Transfer learning notebook](../CNN_Exercise/Transfer_Learning_Solutions_Clean.ipynb) · [Visual Sort self-study](../SelfStudy_IndustryCV_VisualSort/README.md) |
| 6 | [Sequence models](../ROADMAP.md#phase-6-sequence-models-rnn-lstm-gru) | [Streamlit apps](#streamlit-apps) · scripts [06](../concepts_code/06_rnn_lstm_gru_pytorch.py), [12](../concepts_code/12_word_embeddings_skipgram.py) |
| 7 | [Attention and Transformers](../ROADMAP.md#phase-7-attention-and-transformers) | [Transformers notebook](../Transformers_Exercise/Transformers_Solutions_Clean.ipynb) · [GPT-2 notebook](../gpt2_next_word_prediction.ipynb) · scripts [07](../concepts_code/07_seq2seq_attention.py), [08](../concepts_code/08_transformer_from_scratch.py) |
| 8 | [Generative models](../ROADMAP.md#phase-8-generative-models) | Scripts [09](../concepts_code/09_autoencoder_and_vae.py), [10](../concepts_code/10_gan_1d.py), [16](../concepts_code/16_score_matching_and_langevin.py) |
| 9 | [Evaluation, deployment and MLOps basics](../ROADMAP.md#phase-9-evaluation-deployment-and-mlops-basics) | Scripts [11](../concepts_code/11_metrics_and_overfitting.py), [13](../concepts_code/13_save_load_and_deploy_basics.py), [15](../concepts_code/15_interpretability_permutation_and_pdp.py) · [End-to-end MLOps example](../MLOps_End_to_End/README.md) |
| 10 | [Capstone and interview prep](../ROADMAP.md#phase-10-capstone-and-interview-prep) | [Must-do projects](../Krish_Naik_Bootcamp_DL/MUST_DO_PROJECTS.md) · [Interview Q&A](../docs/DL_INTERVIEW_QUESTIONS.md) |

The shorter, course-only version (7 phases, 4 to 8 weeks) is [DL_LEARNING_ROADMAP.md](../Krish_Naik_Bootcamp_DL/DL_LEARNING_ROADMAP.md).

---

## Docs map

Each document has one job; they link to each other instead of repeating. Full guide: [docs/README.md](../docs/README.md).

| Document | Role | Size |
|---|---|---|
| [Cheat sheet](../docs/DL_CONCEPTS_CHEATSHEET.md) | Quick reference: idea → formula → gotcha → where to practise | 28 sections |
| [Math for DL](../docs/DL_MATH.md) | Why the formulas hold (includes the [notation box](../docs/DL_MATH.md#notation-used-in-this-repo)) | 20 sections |
| [Diagrams](../docs/DL_DIAGRAMS.md) | Pictures of processes, architectures and decisions | 52 diagrams |
| [Must-know concepts](../docs/MUST_KNOW_CONCEPTS.md) | Self-test checklist, one line each | 50 items (40 core + 10 book extras) |
| [Interview Q&A](../docs/DL_INTERVIEW_QUESTIONS.md) | Practise answering out loud | 243 questions (A 73 · B 60 · C 40 · D 40 · D6 24 · D7 6) |
| [Interview Q&A, Section D6](../docs/DL_INTERVIEW_QUESTIONS.md#d6-from-a-2020-interview-qa-compilation) | Questions 214–237 from a 2020 interview compilation, with outdated claims corrected | 24 questions; diagrams 44–48; script 19 |
| [Experiment tracking](../docs/EXPERIMENT_TRACKING.md) | Log params, metrics, artifacts and models with local MLflow, and compare runs in the UI | Guide for phase 9 |
| [End-to-end MLOps example](../MLOps_End_to_End/README.md) | Early stopping, calibration, threshold tuning, simulated drift, saving and FastAPI serving | Phase 9 script, executed notebook and tests |
| [LoRA instruction-tuning lab](../LLM_PEFT_Exercise/README.md) | LoRA vs full fine-tuning on distilgpt2, with perplexity and exact match | Exercise + solution notebooks, script |
| [Capstone: SMS spam with LoRA](../Capstone_Spam_LoRA/README.md) | Baseline vs frozen DistilBERT vs LoRA, validation-tuned threshold, MLflow, Streamlit | Phase 10 project |
| [Large files](../docs/LARGE_FILES.md) | Large files moved to the GitHub Release, and files left in place | Inventory |
| [How the pieces fit together](../docs/HOW_IT_FITS_TOGETHER.md) | One-page diagram of the five tracks and the material each one uses | Overview |
| [2-week interview shortlist](../docs/INTERVIEW_2WEEK_SHORTLIST.md) | 50 must-answer questions from the 243, one day at a time, with recall cues | 14 days |
| [Mock interviews](../docs/MOCK_INTERVIEWS_30MIN.md) | Four timed 30-minute sets with answer keys and a scoring rubric | 4 × 30 min |
| [Coding drills from scratch](../docs/CODING_DRILLS_FROM_SCRATCH.md) | Attention, LayerNorm, training loop, LoRA, backprop, schedules, calibration, focal loss | 10 drills, script 21 |
| [Production checklist](../docs/PRODUCTION_CHECKLIST.md) | What breaks in production: drift, monitoring, serving trade-offs, cost, rollout and rollback | Checklist |
| [Evaluation beyond accuracy](../docs/EVALUATION_BEYOND_ACCURACY.md) | Calibration, robustness, fairness and slices, cost-sensitive thresholds | Guide |
| [End-to-end case studies](../docs/END_TO_END_CASE_STUDIES.md) | Defect classifier, LLM fine-tuning and serving, post-launch distribution shift | 3 case studies |
| [Advanced topics overview](../docs/ADVANCED_TOPICS_OVERVIEW.md) | Distributed training (DDP, FSDP, ZeRO, TP, PP), RLHF and DPO, multimodal models | Overview |
| [Classical ML vs deep learning](../docs/CLASSICAL_ML_VS_DL.md) | How AI, ML and deep learning relate; when to choose classical ML, deep learning or a hybrid, with links to ml-core-notes | Decision guide |
| [Book notes](../docs/pdf_notes/fundamentals_of_dl/README.md) | Chapter-level depth, each linked back to the sections above | 11 chapters |
| [Resources](../docs/RESOURCES.md) | Free books, courses, papers, compute | checked links |
| [Gap analysis](../docs/GAP_ANALYSIS.md) · [CHANGELOG](../CHANGELOG.md) | What is covered, bugs found and fixed, history of each update | |
| [Reference repo map](../docs/REFERENCE_REPO_MAP.md) | Keras → PyTorch table for the source repo | |
| [Reference course worked examples](../docs/REFERENCE_COURSE_WORKED_EXAMPLES.md) | The reference slides' hand calculations redone step by step | 17 sections, checked by script 17 |
| [Reference notebooks deep dive](../docs/REFERENCE_NOTEBOOKS_DEEP_DIVE.md) | Exact param counts, leakage/memory fixes, decoding, Streamlit & PyTorch versions | checked by script 18 |

Original course notes (all in [Krish_Naik_Bootcamp_DL](../Krish_Naik_Bootcamp_DL/README.md)):

| Document | Description |
|---|---|
| [Most Important Concepts](../Krish_Naik_Bootcamp_DL/MOST_IMPORTANT_CONCEPTS.md) | Highlighted must-master ideas and beginner mistakes |
| [Industry Practical Patterns](../Krish_Naik_Bootcamp_DL/INDUSTRY_PRACTICAL_PATTERNS.md) | Common techniques and sensible defaults |
| [Interview Questions](../Krish_Naik_Bootcamp_DL/INTERVIEW_QUESTIONS.md) | The original 73-question list (answers are in Interview Q&A, Part A) |
| [Transformers in Depth](../Krish_Naik_Bootcamp_DL/TRANSFORMERS_IN_DEPTH.md) | Attention math, architecture, variants |
| [Fundamentals DL Summary](../Krish_Naik_Bootcamp_DL/FUNDAMENTALS_DL_SUMMARY.md) | High-level book takeaways |
| [Foundations Supplement](../Krish_Naik_Bootcamp_DL/FOUNDATIONS_SUPPLEMENT.md) | Entropy and KL, backprop intuition, minibatch theory, linear algebra |
| [Expanded Concepts](../Krish_Naik_Bootcamp_DL/BOOK_CONCEPTS_EXPANDED.md) | Optimizers, CNNs, autoencoders |
| [Generative and Interpretability](../Krish_Naik_Bootcamp_DL/GENERATIVE_AND_INTERPRETABILITY.md) | GANs, VAEs, interpretability |
| [Reinforcement Learning](../Krish_Naik_Bootcamp_DL/REINFORCEMENT_LEARNING_SUMMARY.md) | MDPs, policy gradients, DQN |
| [Notes](../Krish_Naik_Bootcamp_DL/NOTES.md) | Structured concept summaries |

### How the pieces fit together

```mermaid
flowchart LR
    DATA["Data and<br/>preprocessing"] --> MODEL["Model:<br/>layers and activations"]
    MODEL --> LOSS["Loss function"]
    LOSS --> BP["Backpropagation"]
    BP --> OPT["Optimizer update"]
    OPT --> MODEL
    MODEL --> EVAL["Validation:<br/>curves and metrics"]
    EVAL --> REG["Regularization<br/>and tuning"]
    REG --> MODEL
    MODEL --> ARCH["Architectures:<br/>CNN, RNN/LSTM, Transformer"]
```

---

## Practice notebooks

| Topic | Clean solution notebook | Dataset |
|---|---|---|
| Neural networks | [Neural_Networks_PyTorch_Solutions_Clean.ipynb](../NeuralNetworks_PyTorch_Exercise/Neural_Networks_PyTorch_Solutions_Clean.ipynb) | Habitat CSV (in folder) |
| Training algorithms | [Training_Algorithms_Solutions_Clean.ipynb](../Model_Optimization_Training_Exercises/Training_Algorithms_Solutions_Clean.ipynb) | FashionMNIST (auto-download) |
| Regularization | [Regularization_Solutions_Clean.ipynb](../Model_Optimization_Regularization_Exercise/Regularization_Solutions_Clean.ipynb) | AtliQ churn CSV (in folder) |
| Hyperparameter tuning | [Hyperparameter_Tuning_Solutions_Clean.ipynb](../Model_Optimization_HyperparameterTuning_Exercise/Hyperparameter_Tuning_Solutions_Clean.ipynb) | FashionMNIST (auto-download) |
| CNNs | [CNNs_Solutions_Clean.ipynb](../CNN_Exercise/CNNs_Solutions_Clean.ipynb) | FashionMNIST (auto-download) |
| Transfer learning | [Transfer_Learning_Solutions_Clean.ipynb](../CNN_Exercise/Transfer_Learning_Solutions_Clean.ipynb) | Oxford Flowers102 (auto-download) |
| Transformers | [Transformers_Solutions_Clean.ipynb](../Transformers_Exercise/Transformers_Solutions_Clean.ipynb) | COVID tweets CSV (in folder) |
| LoRA instruction tuning | [LoRA_Instruction_Tuning_Solutions.ipynb](../LLM_PEFT_Exercise/LoRA_Instruction_Tuning_Solutions.ipynb) | Template-generated instructions (no download except the model) |
| Production / MLOps | [MLOps_End_to_End.ipynb](../MLOps_End_to_End/MLOps_End_to_End.ipynb) | scikit-learn breast cancer (built in) |

Each exercise folder also holds the blank exercise notebook and the full solution notebook. [colab_solutions/](../colab_solutions/README.md) has ten Colab-ready solved notebooks. Run once as written, change one thing, re-run, and note what changed.

Extra notebooks: [gpt2_next_word_prediction.ipynb](../gpt2_next_word_prediction.ipynb) (GPT-2 next-token prediction) and [bert_spam_classification.ipynb](../Download%20files/bert_spam_classification.ipynb) (frozen BERT plus a small head for SMS spam).

Bugs found in a few existing notebooks (softmax before `CrossEntropyLoss`, scaler leakage, IMDB app word ids) have been fixed; details and verification are in [GAP_ANALYSIS](../docs/GAP_ANALYSIS.md#bugs-and-quirks-found-in-existing-code).

---

## Concept code

[concepts_code/](../concepts_code/README.md) holds 21 small scripts for concepts the course notebooks don't implement. Each runs on CPU in seconds on synthetic data, prints what it measured, and its docstring says what to expect and which doc sections it supports.

| # | Script | Concept |
|---|---|---|
| 01 | [mlp_from_scratch_numpy](../concepts_code/01_mlp_from_scratch_numpy.py) | Perceptron vs MLP, manual backprop, gradient check |
| 02 | [weight_init_and_gradient_flow](../concepts_code/02_weight_init_and_gradient_flow.py) | Xavier/Kaiming, vanishing/exploding gradients, clipping |
| 03 | [optimizers_and_lr_schedules](../concepts_code/03_optimizers_and_lr_schedules.py) | SGD to AdamW, StepLR, cosine, warmup, OneCycle, plateau |
| 04 | [batchnorm_layernorm_dropout](../concepts_code/04_batchnorm_layernorm_dropout.py) | Normalization layers and train/eval behaviour |
| 05 | [cnn_shapes_and_resnet_block](../concepts_code/05_cnn_shapes_and_resnet_block.py) | Conv math, receptive field, residual block |
| 06 | [rnn_lstm_gru_pytorch](../concepts_code/06_rnn_lstm_gru_pytorch.py) | RNN vs LSTM vs GRU, gradient flow through time, packing |
| 07 | [seq2seq_attention](../concepts_code/07_seq2seq_attention.py) | Encoder-decoder with additive attention |
| 08 | [transformer_from_scratch](../concepts_code/08_transformer_from_scratch.py) | Attention, masks, multi-head, positional encoding |
| 09 | [autoencoder_and_vae](../concepts_code/09_autoencoder_and_vae.py) | AE, denoising AE, VAE, anomaly detection |
| 10 | [gan_1d](../concepts_code/10_gan_1d.py) | GAN training and mode collapse |
| 11 | [metrics_and_overfitting](../concepts_code/11_metrics_and_overfitting.py) | Precision/recall/F1/AUC, thresholds, early stopping |
| 12 | [word_embeddings_skipgram](../concepts_code/12_word_embeddings_skipgram.py) | word2vec skip-gram |
| 13 | [save_load_and_deploy_basics](../concepts_code/13_save_load_and_deploy_basics.py) | Checkpoints, inference mode, export |
| 14 | [loss_landscape_and_momentum](../concepts_code/14_loss_landscape_and_momentum.py) | Identifiability, saddles, ill-conditioning vs momentum |
| 15 | [interpretability_permutation_and_pdp](../concepts_code/15_interpretability_permutation_and_pdp.py) | Permutation importance, partial dependence, correlated features |
| 16 | [score_matching_and_langevin](../concepts_code/16_score_matching_and_langevin.py) | Score function, Langevin dynamics, denoising score matching |
| 17 | [reference_course_worked_examples](../concepts_code/17_reference_course_worked_examples.py) | Reference-course hand calculations (forward pass, LSTM gates, self-attention, PE, LayerNorm, masks) |
| 18 | [book_and_ref_notebooks_verified](../concepts_code/18_book_and_ref_notebooks_verified.py) | Reference-notebook param counts, sparse CE, IMDB fix, top-k, Delta Rule, GroupNorm, sparse KL, GAN/VAE math |
| 19 | [interview_qa_pdf_verified](../concepts_code/19_interview_qa_pdf_verified.py) | Checks for Interview Q&A D6: sigmoid vs ReLU gradients, identical init, conv/LSTM/GRU parameter counts, padding, dropout scaling, softmax + CE gradient |
| 20 | [ddpm_toy](../concepts_code/20_ddpm_toy.py) | Tiny DDPM: forward noising, noise-prediction loss, ancestral sampling |
| 21 | [from_scratch_interview_drills](../concepts_code/21_from_scratch_interview_drills.py) | Ten from-scratch interview coding drills in NumPy, each checked by assertions |

```bash
pip install -r concepts_code/requirements.txt
python concepts_code/run_all.py            # all 21, pass/fail table
python concepts_code/run_all.py 03 08      # just these
```

---

## MLOps example

[MLOps_End_to_End/](../MLOps_End_to_End/README.md) is one end-to-end production example for Phase 9: training with early stopping and the best checkpoint, calibration and threshold tuning, monitoring a simulated distribution shift, saving a complete model bundle, and serving it with FastAPI. It runs on CPU and is separate from the 21 concept scripts. Run `python MLOps_End_to_End/pipeline.py` after installing its dependencies, or read the [executed notebook](../MLOps_End_to_End/MLOps_End_to_End.ipynb).

## Streamlit apps

Three small apps in [Krish_Naik_Bootcamp_DL](../Krish_Naik_Bootcamp_DL/README.md#practical-dl-projects-streamlit-apps-included). They use TensorFlow/Keras and need trained model files that are not stored in this repo (`*.h5` and `*.pkl` are git-ignored). Copy them from the reference repo as described in the [Reference Repo Map](../docs/REFERENCE_REPO_MAP.md#running-the-streamlit-apps-from-this-repo).

| App | What it does | Concept |
|---|---|---|
| [ann_churn](../Krish_Naik_Bootcamp_DL/ann_churn) | Predicts customer churn probability | Tabular ANN, encoders, scaler |
| [simple_rnn_imdb](../Krish_Naik_Bootcamp_DL/simple_rnn_imdb) | Classifies IMDB review sentiment | Embedding plus SimpleRNN |
| [lstm_next_word](../Krish_Naik_Bootcamp_DL/lstm_next_word) | Predicts the next word of Hamlet text | Embedding plus LSTM/GRU, softmax over vocabulary |

---

## Setup

**You should already know:** Python, NumPy, Pandas, basic supervised learning (train/validation/test, overfitting, metrics). The [ML quiz](../Krish_Naik_Bootcamp_DL/ML_QUIZ.md) is a quick check.

**Easiest option:** open any notebook in [Google Colab](https://colab.research.google.com/) (File, then Upload notebook, or paste the raw GitHub URL) and use a GPU runtime for the CNN, transfer learning and Transformer notebooks.

**With uv and the root environment file** (Python 3.12 or newer; `pyproject.toml` + `uv.lock`, torch locked to the CPU build):

The default `uv sync` installs only the concept-script dependencies: torch, NumPy and scikit-learn. Every extra below includes those three. Combine extras with additional `--extra` options.

| Extra or group | Installs | Use it for |
|---|---|---|
| `concepts` | torch, NumPy, scikit-learn (same as the default) | The 21 concept scripts |
| `notebooks` | pandas, Matplotlib, seaborn, joblib, torchvision, Optuna, tqdm, JupyterLab, IPykernel, nbformat, nbclient | PyTorch notebooks, including vision and hyperparameter tuning |
| `transformers` or `llm` | Transformers, PEFT, Datasets, Accelerate | Transformer notebooks, LoRA lab and spam capstone |
| `tracking` | MLflow | Local experiment tracking |
| `apps` | Streamlit | Streamlit demo for the spam capstone |
| `mlops` | Matplotlib, SciPy, safetensors, FastAPI, Pydantic, Uvicorn, pytest, HTTPX2 | End-to-end MLOps example and its tests |
| `--group dev` | MLOps packages, Jupyter kernel and notebook execution tools | Contributor tests; not installed by default |
| `all` | All of the above | Every current part of the repo, except the separate legacy Keras apps |

```bash
uv sync                                                # concept scripts
uv sync --extra notebooks                              # + running notebooks
uv sync --extra notebooks --extra transformers --extra tracking      # + LoRA lab and capstone
uv sync --extra transformers --extra tracking --extra apps           # + capstone Streamlit demo
uv sync --extra notebooks --extra mlops                # + end-to-end MLOps example
uv sync --group dev                                    # + contributor tests
uv run python concepts_code/run_all.py
uv run --extra notebooks jupyter lab
```

Pass the same `--extra` options to `uv run` when the command needs them. The previous extra names still work: `core` now installs `notebooks`, and `nlp` is an alias for `transformers`.

Torchvision is pinned to 0.29.1, the newest CPU build on the PyTorch CPU index; PyPI also has 0.29.2. For a CUDA build of torch, install it from the PyTorch CUDA index (for example `https://download.pytorch.org/whl/cu126`) instead of the locked CPU wheel. The per-folder `requirements.txt` files are kept.

**Local setup with pip** (Python 3.10 or newer for the concept scripts; use Python 3.12 or newer for the pinned notebook packages):

```bash
git clone https://github.com/yash9614/lear_deepintodl.git
cd lear_deepintodl
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r concepts_code/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
# optional: add the packages for notebooks and Transformers
python -m pip install -r requirements-notebooks.txt --extra-index-url https://download.pytorch.org/whl/cpu
jupyter lab
```

On macOS, leave out `--extra-index-url https://download.pytorch.org/whl/cpu`; pip then installs PyTorch from PyPI.

For the legacy Keras Streamlit apps, use each app's own `requirements.txt` in a separate environment. These files retain the original TensorFlow 2.15 pin for the saved `.h5` models and tokenizers from the reference course; they are not part of the root environment.

---

## Convenience commands

If you have GNU Make and uv, run `make help` for the available shortcuts. Without make, including on Windows PowerShell, use the plain commands:

| Make | Equivalent command |
|---|---|
| `make setup` | `uv sync --locked` |
| `make run-concepts` | `uv run --locked python concepts_code/run_all.py` |
| `make run-concepts-subset SCRIPTS="03 08"` | `uv run --locked python concepts_code/run_all.py 03 08` |
| `make links` | `python tools/check_links.py` and `python tools/check_math.py` |
| `make test` | Run the checks above and the MLOps tests; see [Makefile](../Makefile) |

With pip, activate your virtual environment and run `python concepts_code/run_all.py`, optionally adding script numbers or names.

---

## How to use this repo

**The study loop** (per roadmap phase):

1. Read the matching [cheat sheet](../docs/DL_CONCEPTS_CHEATSHEET.md) section and look at its [diagram](../docs/DL_DIAGRAMS.md).
2. Run the matching [concept script](../concepts_code/README.md) and the clean notebook.
3. Change one thing (learning rate, a layer, Dropout) and note the effect on train and validation loss.
4. Check the derivation in [Math for DL](../docs/DL_MATH.md) when a formula feels like magic.
5. Answer the matching [interview questions](../Krish_Naik_Bootcamp_DL/INTERVIEW_QUESTIONS.md) out loud, then compare with the [answers](../docs/DL_INTERVIEW_QUESTIONS.md).
6. Tick the [must-know items](../docs/MUST_KNOW_CONCEPTS.md); test yourself with the [DL quiz](../Krish_Naik_Bootcamp_DL/QUIZ.md).
7. After phase 7, build a project from [MUST_DO_PROJECTS.md](../Krish_Naik_Bootcamp_DL/MUST_DO_PROJECTS.md).

**Where the newer pieces fit**

- Phase 7 (Transformers): the [LoRA instruction-tuning lab](../LLM_PEFT_Exercise/README.md).
- Phase 8 (Generative models): [script 20, tiny DDPM](../concepts_code/20_ddpm_toy.py) and the [diffusion notes](../docs/DIFFUSION_MODELS.md#hands-on-train-a-tiny-ddpm-on-2-d-data).
- Phase 9 (Deployment and MLOps): [experiment tracking with MLflow](../docs/EXPERIMENT_TRACKING.md); the neural networks clean solution ends with tracked runs.
- Phase 10 (Capstone): the [SMS spam capstone](../Capstone_Spam_LoRA/README.md).
- Interview practice: [Section D7](../docs/DL_INTERVIEW_QUESTIONS.md#d7-diffusion-training-lorapeft-and-experiment-tracking) (questions 238–243).

**Other ways in**

| If you want to… | Go to |
|---|---|
| Prepare for interviews in a week | [Docs map: reading orders](../docs/README.md#suggested-reading-orders) |
| Read the book alongside | [Book notes](../docs/pdf_notes/fundamentals_of_dl/README.md), then the roadmap's [companion reading](../ROADMAP.md#companion-reading-fundamentals-of-deep-learning) |
| Look up one formula | [Cheat sheet](../docs/DL_CONCEPTS_CHEATSHEET.md), then [Math](../docs/DL_MATH.md) for the derivation |
| Understand notation | [Notation box](../docs/DL_MATH.md#notation-used-in-this-repo) |

---

## Repository structure

```text
lear_deepintodl/
├── README.md                              # overview and quick start
├── START_HERE.md                          # 2-, 4- and 8-week compressed paths
├── Makefile                               # shortcuts for setup, concept scripts and tests
├── pyproject.toml, uv.lock                # dependency groups and locked versions
├── requirements-notebooks.txt             # pip alternative for notebooks and Transformers
├── ROADMAP.md                             # 11-phase study roadmap with checklists
├── CHANGELOG.md, CONTRIBUTING.md          # update history; conventions, checks, cleanup candidates
├── docs/                                  # concepts, math, diagrams, interview answers (start at docs/README.md)
│   ├── README.md                          # docs map
│   ├── README_DETAILED.md                 # you are here: full tracks, contents and setup
│   ├── DL_CONCEPTS_CHEATSHEET.md, DL_MATH.md, DL_DIAGRAMS.md
│   ├── MUST_KNOW_CONCEPTS.md, DL_INTERVIEW_QUESTIONS.md
│   ├── RESOURCES.md, GAP_ANALYSIS.md, REFERENCE_REPO_MAP.md
│   ├── REFERENCE_COURSE_WORKED_EXAMPLES.md, REFERENCE_NOTEBOOKS_DEEP_DIVE.md
│   └── pdf_notes/fundamentals_of_dl/      # chapter notes (ch. 1-11) + index
├── concepts_code/                         # 21 runnable concept demos, run_all.py, requirements.txt
├── MLOps_End_to_End/                      # Phase 9: 1 end-to-end MLOps script, executed notebook and tests
├── tools/                                 # doc checks (links, math, Mermaid) and a ready-to-enable CI workflow
├── Krish_Naik_Bootcamp_DL/                # original notes, quizzes, interview prep, Streamlit apps
├── PyTorch_Exercise/                      # Phase 1: tensors and PyTorch basics
├── NeuralNetworks_PyTorch_Exercise/       # Phase 1: first network (habitat data)
├── NeuralNetworks_Training_Exercise/      # Phases 1-2: training on agriculture data
├── Model_Optimization_Training_Exercises/       # Phase 2: optimizers
├── Model_Optimization_Regularization_Exercise/  # Phase 3: Dropout, L2, BatchNorm
├── Model_Optimization_HyperparameterTuning_Exercise/  # Phase 3: grid, random, Optuna
├── CNN_Exercise/                          # Phases 4-5: CNN and transfer learning
├── SelfStudy_IndustryCV_VisualSort/       # Phase 5: transfer-learning self-study
├── Transformers_Exercise/                 # Phase 7: BERT fine-tuning
├── gpt2_next_word_prediction.ipynb        # Phase 7: GPT-2 demo
├── Download files/                        # BERT spam classification + SMS spam data
├── colab_solutions/                       # 10 Colab-ready solved notebooks
├── cmqs of ld/                            # extra DL/PyTorch quiz answers
├── ML_Quiz_Txt.txt                        # plain-text ML quiz
├── TELUSKO_Plan.txt, Telusko_Agentic_AI_Python_Playbook.pdf  # agentic AI material (outside the DL core)
└── random_files/                          # miscellaneous reference files
```

Large course files now live in the [Course assets release](https://github.com/yash9614/lear_deepintodl/releases/tag/assets-v1) instead of the repository tree: Codebasics takeaways [CH7](https://github.com/yash9614/lear_deepintodl/releases/download/assets-v1/DL_Takeaways_CH7.pdf), [CH8](https://github.com/yash9614/lear_deepintodl/releases/download/assets-v1/DL_Takeaways_CH8.pdf), [CH9](https://github.com/yash9614/lear_deepintodl/releases/download/assets-v1/DL_Takeaways_CH9.pdf), [CH10](https://github.com/yash9614/lear_deepintodl/releases/download/assets-v1/DL_Takeaways_CH10.pdf), [CH11](https://github.com/yash9614/lear_deepintodl/releases/download/assets-v1/DL_Takeaways_CH11.pdf), [CH12](https://github.com/yash9614/lear_deepintodl/releases/download/assets-v1/DL_Takeaways_CH12.pdf), [CH13](https://github.com/yash9614/lear_deepintodl/releases/download/assets-v1/DL_Takeaways_CH13.pdf); course notes [DeepLearning.docx](https://github.com/yash9614/lear_deepintodl/releases/download/assets-v1/DeepLearning.docx); [document.pdf](https://github.com/yash9614/lear_deepintodl/releases/download/assets-v1/document.pdf) and [machine-learning-crash-course.zip](https://github.com/yash9614/lear_deepintodl/releases/download/assets-v1/machine-learning-crash-course.zip) (formerly in `random_files/`).

Codebasics chapter map: CH7 PyTorch neural networks, CH8 optimizers, CH9 regularization, CH10 hyperparameter tuning, CH11 CNNs, CH12 sequence models, CH13 Transformers.

---

## Reference repository

The Keras notebooks, datasets, trained models and PDF slides that this repo's notes were built from live in [Nrish_Karik_SataDience](https://github.com/yash9614/Nrish_Karik_SataDience/tree/main/DL). The [Reference Repo Map](../docs/REFERENCE_REPO_MAP.md) lists each file, the concept it teaches, where it is covered here, and a Keras to PyTorch translation table.

## Related repositories

The companion repositories are listed near the top of the main README: [Companion repositories](../README.md#companion-repositories). The reference repository this repo's notes were built from is described under [Reference repository](#reference-repository).

## Maintenance

Conventions, the checks to run before committing (`tools/check_links.py`, `tools/check_math.py`, `tools/check_mermaid.mjs`, `concepts_code/run_all.py`), how to enable CI, and a list of cleanup candidates are in [CONTRIBUTING.md](../CONTRIBUTING.md). History of every update: [CHANGELOG.md](../CHANGELOG.md).

---

<!-- footnav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · [Roadmap](../ROADMAP.md)
<!-- /footnav -->
