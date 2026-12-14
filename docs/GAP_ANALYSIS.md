# Gap Analysis: lear_deepintodl vs a complete deep learning curriculum

**Date:** 2026-12-14. **Scope:** every notebook (43), Streamlit app (3), Markdown note (23) and PDF title in the repo, compared against a standard deep learning curriculum (perceptron → MLP → training → regularization → CNNs → sequence models → attention/Transformers → generative models → evaluation → deployment).

**Summary:** the repo was already strong on the Codebasics course path (PyTorch basics, optimizers, regularization, tuning, CNNs, transfer learning, BERT fine-tuning) and on written theory. The main gaps were **runnable code** for foundations and advanced topics (backprop by hand, initialization, LR schedules, LayerNorm, PyTorch RNN/LSTM, attention and Transformers from scratch, autoencoders/VAE, GANs, metrics, deployment) and **answers** for the 73-question interview bank. This update fills those gaps with 13 small scripts in [concepts_code/](../concepts_code/README.md), 10 new cheat-sheet sections, 6 new diagrams, and 133 answered interview questions. No existing notebook or script was edited in that update; bugs were documented below with fixes instead. (Update 3 then fixed bugs 1–5; see the [Changelog](#changelog).)

## Contents

- [What the repo contains](#what-the-repo-contains)
- [Coverage matrix](#coverage-matrix)
- [What was added in this update](#what-was-added-in-this-update)
- [Bugs and quirks found in existing code](#bugs-and-quirks-found-in-existing-code)
- [Interview questions: pending vs completed](#interview-questions-pending-vs-completed)
- [Still optional (not added)](#still-optional-not-added)
- [Changelog](#changelog)

---

## What the repo contains

| Area | Files | Notes |
|---|---|---|
| Course exercises (PyTorch) | 7 folders, 31 notebooks (exercise, full solution, clean solution) | Codebasics CH7-CH13: PyTorch basics, NN, training, optimizers, regularization, tuning, CNN, transfer learning, BERT |
| Colab solutions | 10 notebooks | Cleaner re-implementations; they fix several issues listed below |
| Extra notebooks | GPT-2 next word, BERT spam, Visual Sort self-study | Self-study notebook has a strong write-up (notes A-H) |
| Streamlit apps | ann_churn, simple_rnn_imdb, lstm_next_word | Keras; model files live in the reference repo |
| Notes | Roadmap, Most Important Concepts, Notes, Book summaries (4), Transformers in depth, Industry patterns, RL, Generative and interpretability, Must-do projects | Theory-heavy, well organized |
| Revision | QUIZ (32 MCQ, answered), ML_QUIZ (40 MCQ, answered), INTERVIEW_QUESTIONS (73 questions, **unanswered**), cmqs of ld (1 answered question) | |
| Course PDFs | DL_Takeaways_CH7-CH13, DeepLearning.docx | |

## Coverage matrix

Legend: ✅ covered with code · 📝 covered in notes only · ❌ missing. "Now" shows where it is covered after this update.

| Topic | Before | Where (before) | Now |
|---|---|---|---|
| Perceptron / MLP from scratch, manual backprop | 📝 | FOUNDATIONS_SUPPLEMENT, quiz | ✅ [01](../concepts_code/01_mlp_from_scratch_numpy.py) (with gradient check) |
| PyTorch tensors, nn.Module, DataLoader | ✅ | PyTorch_Exercise, NeuralNetworks_* | ✅ unchanged |
| Activation and loss functions | ✅ | NN notebooks | ✅ + cheat sheet §2-3 |
| Weight initialization (Xavier/Kaiming) | ❌ | none of the 43 notebooks call `nn.init` | ✅ [02](../concepts_code/02_weight_init_and_gradient_flow.py), §15 |
| Vanishing / exploding gradients | 📝 | Notes, CH12 | ✅ [02](../concepts_code/02_weight_init_and_gradient_flow.py), [06](../concepts_code/06_rnn_lstm_gru_pytorch.py) (measured per layer and per time step) |
| Gradient clipping | ❌ | not used anywhere | ✅ [02](../concepts_code/02_weight_init_and_gradient_flow.py), [06](../concepts_code/06_rnn_lstm_gru_pytorch.py), [07](../concepts_code/07_seq2seq_attention.py) |
| Optimizers SGD/Momentum/RMSprop/Adam/AdamW | ✅ | Training_Algorithms, BERT (AdamW) | ✅ + all five side by side in [03](../concepts_code/03_optimizers_and_lr_schedules.py) |
| Learning-rate schedules / warmup | ❌ | no `lr_scheduler` in any notebook | ✅ [03](../concepts_code/03_optimizers_and_lr_schedules.py), §16 |
| Dropout, L1/L2, early stopping | ✅ | Regularization notebooks (Keras early stopping in apps' source) | ✅ + reusable PyTorch `EarlyStopping` in [11](../concepts_code/11_metrics_and_overfitting.py) |
| Data augmentation | ✅ | CNN notebooks, Visual Sort | ✅ unchanged; Mixup/CutMix in interview B22 |
| BatchNorm | ✅ | Regularization (manual + nn) | ✅ |
| LayerNorm / GroupNorm | 📝 | Transformers in depth | ✅ [04](../concepts_code/04_batchnorm_layernorm_dropout.py), §17 |
| Hyperparameter tuning (grid/random/Optuna) | ✅ | HyperparameterTuning | ✅ unchanged |
| Conv/pool arithmetic, receptive field | 📝 | Notes, quiz | ✅ [05](../concepts_code/05_cnn_shapes_and_resnet_block.py) (formula verified against `nn.Conv2d`) |
| Classic architectures (LeNet → ResNet → ViT) | 📝 | ResNet mentioned | ✅ §18 table + ResNet BasicBlock in [05](../concepts_code/05_cnn_shapes_and_resnet_block.py) |
| Transfer learning | ✅ | Transfer_Learning, Visual Sort | ✅ unchanged |
| Embeddings (one-hot vs dense, word2vec) | 📝 | reference repo's Keras embedding notebook | ✅ [12](../concepts_code/12_word_embeddings_skipgram.py), §22 |
| RNN / LSTM / GRU | 📝 (Keras apps only) | no PyTorch RNN code in repo | ✅ [06](../concepts_code/06_rnn_lstm_gru_pytorch.py) (packed sequences, forget-bias init) |
| Seq2seq + attention | 📝 | PDFs in reference repo | ✅ [07](../concepts_code/07_seq2seq_attention.py) (attention map printed) |
| Self-attention, multi-head, positional encoding | 📝 (used via Hugging Face) | Transformers notebooks, TRANSFORMERS_IN_DEPTH | ✅ [08](../concepts_code/08_transformer_from_scratch.py) (matches `nn.MultiheadAttention`) |
| BERT fine-tuning, GPT-2 inference | ✅ | Transformers_Exercise, gpt2 notebook | ✅ unchanged |
| Autoencoders / VAE | 📝 | BOOK_CONCEPTS_EXPANDED, GENERATIVE_AND_INTERPRETABILITY | ✅ [09](../concepts_code/09_autoencoder_and_vae.py), §19 |
| GANs | 📝 | GENERATIVE_AND_INTERPRETABILITY | ✅ [10](../concepts_code/10_gan_1d.py), §20 |
| Evaluation metrics, imbalance, thresholds | 📝 / partial | confusion matrix in NN and Visual Sort notebooks | ✅ [11](../concepts_code/11_metrics_and_overfitting.py), §21 |
| Overfitting diagnosis / learning curves | ✅ | Regularization plots | ✅ + [11](../concepts_code/11_metrics_and_overfitting.py) |
| Saving / loading / deployment | 📝 / partial | Keras `.h5` + Streamlit; Visual Sort saves a checkpoint | ✅ [13](../concepts_code/13_save_load_and_deploy_basics.py), §23 |
| Mixed precision, gradient accumulation | ❌ | | 📝 §24 and interview B55 (no code) |
| Interpretability (saliency, Grad-CAM) | 📝 | GENERATIVE_AND_INTERPRETABILITY | 📝 unchanged (optional code idea below) |
| Reinforcement learning | 📝 | REINFORCEMENT_LEARNING_SUMMARY | 📝 unchanged (outside core DL path) |
| Diffusion models | 📝 (score-based models) | GENERATIVE_AND_INTERPRETABILITY | 📝 + interview B45 |

## What was added in this update

| Added | Details |
|---|---|
| [concepts_code/](../concepts_code/README.md) | 13 runnable scripts (see the run log below) + README + requirements |
| [DL_CONCEPTS_CHEATSHEET.md](./DL_CONCEPTS_CHEATSHEET.md) | Part 2: sections 15-24 (initialization, LR schedules, normalization, classic CNNs, AE/VAE, GANs, metrics, embeddings, deployment, training tricks) plus code links in sections 4-11 and the concept map |
| [DL_DIAGRAMS.md](./DL_DIAGRAMS.md) | Diagrams 17-22: residual block, VAE, GAN step, causal mask, early stopping/checkpointing, normalization chooser |
| [DL_INTERVIEW_QUESTIONS.md](./DL_INTERVIEW_QUESTIONS.md) | 73 answers for the existing bank + 60 new questions with answers |
| This file | Gap analysis and bug list |

### Run log for concepts_code (CPU, PyTorch 2.x, Python 3.13)

| Script | Result | Time |
|---|---|---|
| 01_mlp_from_scratch_numpy.py | ✅ linear model 0.52 on XOR; gradient check about 1e-9; MLP 0.99 | under 2 s |
| 02_weight_init_and_gradient_flow.py | ✅ vanishing with tiny init/sigmoid, healthy with ReLU+Kaiming; clipping 3.5e4 → 1.0 | about 3 s |
| 03_optimizers_and_lr_schedules.py | ✅ all optimizers and 6 schedules ran; val acc 0.91-0.94 | about 10 s |
| 04_batchnorm_layernorm_dropout.py | ✅ manual BN/LN match nn; 8-layer MLP 0.49 (no norm) vs 0.66 (BN) vs 0.88 (LN) | about 3 s |
| 05_cnn_shapes_and_resnet_block.py | ✅ formula matches nn.Conv2d in 5/5 settings; TinyResNet 1.00 on synthetic task | about 3 s |
| 06_rnn_lstm_gru_pytorch.py | ✅ gradient at t=0 after 100 steps: RNN about 0, GRU about 4e-23, LSTM about 3e-3 | about 9 s |
| 07_seq2seq_attention.py | ✅ 0.978 exact-match on reversal; anti-diagonal attention | about 9 s |
| 08_transformer_from_scratch.py | ✅ custom MHA equals nn.MultiheadAttention; test acc 1.00 | about 6 s |
| 09_autoencoder_and_vae.py | ✅ DAE cuts MSE 0.090 → 0.015; anomalies 100% flagged at 1% false-alarm rate | about 4 s |
| 10_gan_1d.py | ✅ fake split 0.50/0.50 vs real 0.49/0.51 (no mode collapse) | about 8 s |
| 11_metrics_and_overfitting.py | ✅ "always negative" 0.948 acc / 0 recall; early stop at epoch 21 restores best | about 3 s |
| 12_word_embeddings_skipgram.py | ✅ cos(cat, dog) 0.67 > cos(cat, car) 0.46 | about 2 s |
| 13_save_load_and_deploy_basics.py | ✅ checkpoint resume, exported model matches eager | about 2 s |

Exact numbers can vary slightly across machines and versions. In script 06, which cell type wins the training-accuracy comparison varies with seed and length; the gradient-flow table is the stable result.

---

## Bugs and quirks found in existing code

Bugs 1–5 were **fixed in update 3** (2026-12-14) with minimal edits to only the affected cells; outputs of the edited cells were cleared and each fix was smoke-tested. See the [Changelog](#changelog). Items 6–7 are notes only.

### 1. Softmax inside the model + `CrossEntropyLoss` (real bug, slows learning)

**Status: ✅ fixed.** `nn.Softmax` removed from the model cells (cell 18 and the Optuna model in cell 33 of the tuning solution; cell 12 of the training-algorithms solution). The markdown exercise text was left unchanged.

- **Files:** `Model_Optimization_HyperparameterTuning_Exercise/Model_Optimization_Hyperparameter_Tunning_Excerise_Solution.ipynb` (model cells with `nn.Softmax(dim=1)`, used with `nn.CrossEntropyLoss()`) and `Model_Optimization_Training_Exercises/Model_Optimization_Training_Alogrithms_Excerise_1_solution.ipynb` (same pattern).
- **Why it's wrong:** `CrossEntropyLoss` applies log-softmax itself. Feeding it probabilities computes $\log\mathrm{softmax}(\mathrm{softmax}(z))$; the inputs are squeezed into $[0,1]$, so the loss can't get close to 0 and gradients are weak, which makes training slow and makes optimizer comparisons misleading.
- **Fix:** delete the `nn.Softmax(dim=1)` layer (output raw logits); apply `torch.softmax` only when you need probabilities at inference. The clean notebooks and `colab_solutions/04` already do this.

### 2. `LogSoftmax` + `CrossEntropyLoss` (redundant, harmless)

**Status: ✅ fixed.** `nn.LogSoftmax` removed so both models output raw logits for the existing `CrossEntropyLoss` (CNNs_Solutions cell 14, Transfer_Learning_Solutions cell 8).

- **Files:** `CNN_Exercise/CNNs_Solutions.ipynb`, `CNN_Exercise/Transfer_Learning_Solutions.ipynb` (the from-scratch CNN).
- **Why:** log-softmax applied twice equals log-softmax once (the outputs are already normalized log-probabilities), so results are correct, just redundant and confusing.
- **Fix:** use either `LogSoftmax` + `NLLLoss` (as the clean notebooks do) or raw logits + `CrossEntropyLoss`.

### 3. Scaler fitted but never applied (real bug)

**Status: ✅ fixed** (cell 22): the scaler is fitted on `X_train` and applied to `X_val`.

- **File:** `NeuralNetworks_Training_Exercise/Neural_Network_Training_Solutions.ipynb`, task 2 (efficiency score).
- **What happens:** the data is split into `X_train`/`X_val` first, then `X = scaler.fit_transform(X)` scales the unsplit `X`, which is never used again. The model trains on **unscaled** features even though the step says "normalize".
- **Fix:** `X_train = scaler.fit_transform(X_train); X_val = scaler.transform(X_val)`. `colab_solutions/03_nn_training_agritech_solved.ipynb` does exactly this.

### 4. Scaling before the split (minor leakage)

**Status: ✅ fixed** (cell 38): split first, then fit the scaler on the training split only.

- **File:** same notebook, task 3 (crop yield): `features = scaler.fit_transform(features)` runs before `train_test_split`.
- **Why:** min/max are computed using validation rows, so validation scores are slightly optimistic.
- **Fix:** split first, fit the scaler on the training split only (as in `colab_solutions/03`).

### 5. IMDB Streamlit app: unknown and rare words (real bug)

**Status: ✅ fixed** in `app.py` (`MAX_FEATURES = 10000`, `OOV_INDEX = 2`). The reference repo was not changed.

- **File:** `Krish_Naik_Bootcamp_DL/simple_rnn_imdb/app.py`, `preprocess_text`: `word_index.get(word, 2) + 3`.
- **What happens:** (a) unknown words get id $2+3=5$, a real word, instead of the out-of-vocabulary id 2; (b) the model was trained with `num_words=10000`, but known rare words get ids up to about 88,000, which are out of range for `Embedding(10000, 128)`. On CPU that can raise an error; on GPU it can silently return zeros.
- **Fix:**
  ~~~python
  ids = [word_index[w] + 3 if w in word_index else 2 for w in words]
  ids = [i if i < 10000 else 2 for i in ids]      # match num_words used in training
  ~~~
  The same code exists in the reference repo's `prediction.ipynb` and `main.py`.

### 6. Reference-repo notebook quirks (already documented)

See [REFERENCE_REPO_MAP.md](./REFERENCE_REPO_MAP.md#things-worth-knowing-in-the-reference-notebooks): early stopping on the test split, the LSTM notebook training a GRU but saving it as `next_word_lstm.h5`, and ReLU inside SimpleRNN.

### 7. Housekeeping (not bugs)

- `~$epLearning.docx` in the root is a Microsoft Office lock file left over from an open document; safe to delete if you want.
- `PyTorch_Exercise/` contains duplicate copies with `(2)` in the name (same file sizes as the originals).
- Folder/file names have typos (`Excerise`, `Alogrithms`, `Tunning`); renaming would break existing links, so they were left as is.
- ~~`TRANSFORMERS_IN_DEPTH.md` writes math as `\( ... \)`, which GitHub doesn't render; GitHub uses `$...# Gap Analysis: lear_deepintodl vs a complete deep learning curriculum

**Date:** 2026-12-14. **Scope:** every notebook (43), Streamlit app (3), Markdown note (23) and PDF title in the repo, compared against a standard deep learning curriculum (perceptron → MLP → training → regularization → CNNs → sequence models → attention/Transformers → generative models → evaluation → deployment).

**Summary:** the repo was already strong on the Codebasics course path (PyTorch basics, optimizers, regularization, tuning, CNNs, transfer learning, BERT fine-tuning) and on written theory. The main gaps were **runnable code** for foundations and advanced topics (backprop by hand, initialization, LR schedules, LayerNorm, PyTorch RNN/LSTM, attention and Transformers from scratch, autoencoders/VAE, GANs, metrics, deployment) and **answers** for the 73-question interview bank. This update fills those gaps with 13 small scripts in [concepts_code/](../concepts_code/README.md), 10 new cheat-sheet sections, 6 new diagrams, and 133 answered interview questions. No existing notebook or script was edited; bugs are documented below with fixes instead.

## Contents

- [What the repo contains](#what-the-repo-contains)
- [Coverage matrix](#coverage-matrix)
- [What was added in this update](#what-was-added-in-this-update)
- [Bugs and quirks found in existing code](#bugs-and-quirks-found-in-existing-code)
- [Interview questions: pending vs completed](#interview-questions-pending-vs-completed)
- [Still optional (not added)](#still-optional-not-added)

---

## What the repo contains

| Area | Files | Notes |
|---|---|---|
| Course exercises (PyTorch) | 7 folders, 31 notebooks (exercise, full solution, clean solution) | Codebasics CH7-CH13: PyTorch basics, NN, training, optimizers, regularization, tuning, CNN, transfer learning, BERT |
| Colab solutions | 10 notebooks | Cleaner re-implementations; they fix several issues listed below |
| Extra notebooks | GPT-2 next word, BERT spam, Visual Sort self-study | Self-study notebook has a strong write-up (notes A-H) |
| Streamlit apps | ann_churn, simple_rnn_imdb, lstm_next_word | Keras; model files live in the reference repo |
| Notes | Roadmap, Most Important Concepts, Notes, Book summaries (4), Transformers in depth, Industry patterns, RL, Generative and interpretability, Must-do projects | Theory-heavy, well organized |
| Revision | QUIZ (32 MCQ, answered), ML_QUIZ (40 MCQ, answered), INTERVIEW_QUESTIONS (73 questions, **unanswered**), cmqs of ld (1 answered question) | |
| Course PDFs | DL_Takeaways_CH7-CH13, DeepLearning.docx | |

## Coverage matrix

Legend: ✅ covered with code · 📝 covered in notes only · ❌ missing. "Now" shows where it is covered after this update.

| Topic | Before | Where (before) | Now |
|---|---|---|---|
| Perceptron / MLP from scratch, manual backprop | 📝 | FOUNDATIONS_SUPPLEMENT, quiz | ✅ [01](../concepts_code/01_mlp_from_scratch_numpy.py) (with gradient check) |
| PyTorch tensors, nn.Module, DataLoader | ✅ | PyTorch_Exercise, NeuralNetworks_* | ✅ unchanged |
| Activation and loss functions | ✅ | NN notebooks | ✅ + cheat sheet §2-3 |
| Weight initialization (Xavier/Kaiming) | ❌ | none of the 43 notebooks call `nn.init` | ✅ [02](../concepts_code/02_weight_init_and_gradient_flow.py), §15 |
| Vanishing / exploding gradients | 📝 | Notes, CH12 | ✅ [02](../concepts_code/02_weight_init_and_gradient_flow.py), [06](../concepts_code/06_rnn_lstm_gru_pytorch.py) (measured per layer and per time step) |
| Gradient clipping | ❌ | not used anywhere | ✅ [02](../concepts_code/02_weight_init_and_gradient_flow.py), [06](../concepts_code/06_rnn_lstm_gru_pytorch.py), [07](../concepts_code/07_seq2seq_attention.py) |
| Optimizers SGD/Momentum/RMSprop/Adam/AdamW | ✅ | Training_Algorithms, BERT (AdamW) | ✅ + all five side by side in [03](../concepts_code/03_optimizers_and_lr_schedules.py) |
| Learning-rate schedules / warmup | ❌ | no `lr_scheduler` in any notebook | ✅ [03](../concepts_code/03_optimizers_and_lr_schedules.py), §16 |
| Dropout, L1/L2, early stopping | ✅ | Regularization notebooks (Keras early stopping in apps' source) | ✅ + reusable PyTorch `EarlyStopping` in [11](../concepts_code/11_metrics_and_overfitting.py) |
| Data augmentation | ✅ | CNN notebooks, Visual Sort | ✅ unchanged; Mixup/CutMix in interview B22 |
| BatchNorm | ✅ | Regularization (manual + nn) | ✅ |
| LayerNorm / GroupNorm | 📝 | Transformers in depth | ✅ [04](../concepts_code/04_batchnorm_layernorm_dropout.py), §17 |
| Hyperparameter tuning (grid/random/Optuna) | ✅ | HyperparameterTuning | ✅ unchanged |
| Conv/pool arithmetic, receptive field | 📝 | Notes, quiz | ✅ [05](../concepts_code/05_cnn_shapes_and_resnet_block.py) (formula verified against `nn.Conv2d`) |
| Classic architectures (LeNet → ResNet → ViT) | 📝 | ResNet mentioned | ✅ §18 table + ResNet BasicBlock in [05](../concepts_code/05_cnn_shapes_and_resnet_block.py) |
| Transfer learning | ✅ | Transfer_Learning, Visual Sort | ✅ unchanged |
| Embeddings (one-hot vs dense, word2vec) | 📝 | reference repo's Keras embedding notebook | ✅ [12](../concepts_code/12_word_embeddings_skipgram.py), §22 |
| RNN / LSTM / GRU | 📝 (Keras apps only) | no PyTorch RNN code in repo | ✅ [06](../concepts_code/06_rnn_lstm_gru_pytorch.py) (packed sequences, forget-bias init) |
| Seq2seq + attention | 📝 | PDFs in reference repo | ✅ [07](../concepts_code/07_seq2seq_attention.py) (attention map printed) |
| Self-attention, multi-head, positional encoding | 📝 (used via Hugging Face) | Transformers notebooks, TRANSFORMERS_IN_DEPTH | ✅ [08](../concepts_code/08_transformer_from_scratch.py) (matches `nn.MultiheadAttention`) |
| BERT fine-tuning, GPT-2 inference | ✅ | Transformers_Exercise, gpt2 notebook | ✅ unchanged |
| Autoencoders / VAE | 📝 | BOOK_CONCEPTS_EXPANDED, GENERATIVE_AND_INTERPRETABILITY | ✅ [09](../concepts_code/09_autoencoder_and_vae.py), §19 |
| GANs | 📝 | GENERATIVE_AND_INTERPRETABILITY | ✅ [10](../concepts_code/10_gan_1d.py), §20 |
| Evaluation metrics, imbalance, thresholds | 📝 / partial | confusion matrix in NN and Visual Sort notebooks | ✅ [11](../concepts_code/11_metrics_and_overfitting.py), §21 |
| Overfitting diagnosis / learning curves | ✅ | Regularization plots | ✅ + [11](../concepts_code/11_metrics_and_overfitting.py) |
| Saving / loading / deployment | 📝 / partial | Keras `.h5` + Streamlit; Visual Sort saves a checkpoint | ✅ [13](../concepts_code/13_save_load_and_deploy_basics.py), §23 |
| Mixed precision, gradient accumulation | ❌ | | 📝 §24 and interview B55 (no code) |
| Interpretability (saliency, Grad-CAM) | 📝 | GENERATIVE_AND_INTERPRETABILITY | 📝 unchanged (optional code idea below) |
| Reinforcement learning | 📝 | REINFORCEMENT_LEARNING_SUMMARY | 📝 unchanged (outside core DL path) |
| Diffusion models | 📝 (score-based models) | GENERATIVE_AND_INTERPRETABILITY | 📝 + interview B45 |

## What was added in this update

| Added | Details |
|---|---|
| [concepts_code/](../concepts_code/README.md) | 13 runnable scripts (see the run log below) + README + requirements |
| [DL_CONCEPTS_CHEATSHEET.md](./DL_CONCEPTS_CHEATSHEET.md) | Part 2: sections 15-24 (initialization, LR schedules, normalization, classic CNNs, AE/VAE, GANs, metrics, embeddings, deployment, training tricks) plus code links in sections 4-11 and the concept map |
| [DL_DIAGRAMS.md](./DL_DIAGRAMS.md) | Diagrams 17-22: residual block, VAE, GAN step, causal mask, early stopping/checkpointing, normalization chooser |
| [DL_INTERVIEW_QUESTIONS.md](./DL_INTERVIEW_QUESTIONS.md) | 73 answers for the existing bank + 60 new questions with answers |
| This file | Gap analysis and bug list |

### Run log for concepts_code (CPU, PyTorch 2.x, Python 3.13)

| Script | Result | Time |
|---|---|---|
| 01_mlp_from_scratch_numpy.py | ✅ linear model 0.52 on XOR; gradient check about 1e-9; MLP 0.99 | under 2 s |
| 02_weight_init_and_gradient_flow.py | ✅ vanishing with tiny init/sigmoid, healthy with ReLU+Kaiming; clipping 3.5e4 → 1.0 | about 3 s |
| 03_optimizers_and_lr_schedules.py | ✅ all optimizers and 6 schedules ran; val acc 0.91-0.94 | about 10 s |
| 04_batchnorm_layernorm_dropout.py | ✅ manual BN/LN match nn; 8-layer MLP 0.49 (no norm) vs 0.66 (BN) vs 0.88 (LN) | about 3 s |
| 05_cnn_shapes_and_resnet_block.py | ✅ formula matches nn.Conv2d in 5/5 settings; TinyResNet 1.00 on synthetic task | about 3 s |
| 06_rnn_lstm_gru_pytorch.py | ✅ gradient at t=0 after 100 steps: RNN about 0, GRU about 4e-23, LSTM about 3e-3 | about 9 s |
| 07_seq2seq_attention.py | ✅ 0.978 exact-match on reversal; anti-diagonal attention | about 9 s |
| 08_transformer_from_scratch.py | ✅ custom MHA equals nn.MultiheadAttention; test acc 1.00 | about 6 s |
| 09_autoencoder_and_vae.py | ✅ DAE cuts MSE 0.090 → 0.015; anomalies 100% flagged at 1% false-alarm rate | about 4 s |
| 10_gan_1d.py | ✅ fake split 0.50/0.50 vs real 0.49/0.51 (no mode collapse) | about 8 s |
| 11_metrics_and_overfitting.py | ✅ "always negative" 0.948 acc / 0 recall; early stop at epoch 21 restores best | about 3 s |
| 12_word_embeddings_skipgram.py | ✅ cos(cat, dog) 0.67 > cos(cat, car) 0.46 | about 2 s |
| 13_save_load_and_deploy_basics.py | ✅ checkpoint resume, exported model matches eager | about 2 s |

Exact numbers can vary slightly across machines and versions. In script 06, which cell type wins the training-accuracy comparison varies with seed and length; the gradient-flow table is the stable result.

---

## Bugs and quirks found in existing code

Bugs 1–5 were **fixed in update 3** (2026-12-14) with minimal edits to only the affected cells; outputs of the edited cells were cleared and each fix was smoke-tested. See the [Changelog](#changelog). Items 6–7 are notes only.

### 1. Softmax inside the model + `CrossEntropyLoss` (real bug, slows learning)

**Status: ✅ fixed.** `nn.Softmax` removed from the model cells (cell 18 and the Optuna model in cell 33 of the tuning solution; cell 12 of the training-algorithms solution). The markdown exercise text was left unchanged.

- **Files:** `Model_Optimization_HyperparameterTuning_Exercise/Model_Optimization_Hyperparameter_Tunning_Excerise_Solution.ipynb` (model cells with `nn.Softmax(dim=1)`, used with `nn.CrossEntropyLoss()`) and `Model_Optimization_Training_Exercises/Model_Optimization_Training_Alogrithms_Excerise_1_solution.ipynb` (same pattern).
- **Why it's wrong:** `CrossEntropyLoss` applies log-softmax itself. Feeding it probabilities computes $\log\mathrm{softmax}(\mathrm{softmax}(z))$; the inputs are squeezed into $[0,1]$, so the loss can't get close to 0 and gradients are weak, which makes training slow and makes optimizer comparisons misleading.
- **Fix:** delete the `nn.Softmax(dim=1)` layer (output raw logits); apply `torch.softmax` only when you need probabilities at inference. The clean notebooks and `colab_solutions/04` already do this.

### 2. `LogSoftmax` + `CrossEntropyLoss` (redundant, harmless)

**Status: ✅ fixed.** `nn.LogSoftmax` removed so both models output raw logits for the existing `CrossEntropyLoss` (CNNs_Solutions cell 14, Transfer_Learning_Solutions cell 8).

- **Files:** `CNN_Exercise/CNNs_Solutions.ipynb`, `CNN_Exercise/Transfer_Learning_Solutions.ipynb` (the from-scratch CNN).
- **Why:** log-softmax applied twice equals log-softmax once (the outputs are already normalized log-probabilities), so results are correct, just redundant and confusing.
- **Fix:** use either `LogSoftmax` + `NLLLoss` (as the clean notebooks do) or raw logits + `CrossEntropyLoss`.

### 3. Scaler fitted but never applied (real bug)

**Status: ✅ fixed** (cell 22): the scaler is fitted on `X_train` and applied to `X_val`.

- **File:** `NeuralNetworks_Training_Exercise/Neural_Network_Training_Solutions.ipynb`, task 2 (efficiency score).
- **What happens:** the data is split into `X_train`/`X_val` first, then `X = scaler.fit_transform(X)` scales the unsplit `X`, which is never used again. The model trains on **unscaled** features even though the step says "normalize".
- **Fix:** `X_train = scaler.fit_transform(X_train); X_val = scaler.transform(X_val)`. `colab_solutions/03_nn_training_agritech_solved.ipynb` does exactly this.

### 4. Scaling before the split (minor leakage)

**Status: ✅ fixed** (cell 38): split first, then fit the scaler on the training split only.

- **File:** same notebook, task 3 (crop yield): `features = scaler.fit_transform(features)` runs before `train_test_split`.
- **Why:** min/max are computed using validation rows, so validation scores are slightly optimistic.
- **Fix:** split first, fit the scaler on the training split only (as in `colab_solutions/03`).

### 5. IMDB Streamlit app: unknown and rare words (real bug)

**Status: ✅ fixed** in `app.py` (`MAX_FEATURES = 10000`, `OOV_INDEX = 2`). The reference repo was not changed.

- **File:** `Krish_Naik_Bootcamp_DL/simple_rnn_imdb/app.py`, `preprocess_text`: `word_index.get(word, 2) + 3`.
- **What happens:** (a) unknown words get id $2+3=5$, a real word, instead of the out-of-vocabulary id 2; (b) the model was trained with `num_words=10000`, but known rare words get ids up to about 88,000, which are out of range for `Embedding(10000, 128)`. On CPU that can raise an error; on GPU it can silently return zeros.
- **Fix:**
  ~~~python
  ids = [word_index[w] + 3 if w in word_index else 2 for w in words]
  ids = [i if i < 10000 else 2 for i in ids]      # match num_words used in training
  ~~~
  The same code exists in the reference repo's `prediction.ipynb` and `main.py`.

### 6. Reference-repo notebook quirks (already documented)

See [REFERENCE_REPO_MAP.md](./REFERENCE_REPO_MAP.md#things-worth-knowing-in-the-reference-notebooks): early stopping on the test split, the LSTM notebook training a GRU but saving it as `next_word_lstm.h5`, and ReLU inside SimpleRNN.

### 7. Housekeeping (not bugs)

- `~$epLearning.docx` in the root is a Microsoft Office lock file left over from an open document; safe to delete if you want.
- `PyTorch_Exercise/` contains duplicate copies with `(2)` in the name (same file sizes as the originals).
- Folder/file names have typos (`Excerise`, `Alogrithms`, `Tunning`); renaming would break existing links, so they were left as is.
 and `$...$`.~~ ✅ Fixed in update 3 (formatting only), together with the same issue in `REINFORCEMENT_LEARNING_SUMMARY.md`, `BOOK_CONCEPTS_EXPANDED.md` and `GENERATIVE_AND_INTERPRETABILITY.md`.
- `SelfStudy_IndustryCV_VisualSort/README.md` mentions `visual_sort_colab_session.ipynb`, which isn't in the repo.

---

## Interview questions: pending vs completed

| Source | Questions | Answered before | Answered now |
|---|---|---|---|
| `Krish_Naik_Bootcamp_DL/INTERVIEW_QUESTIONS.md` §1 NN & PyTorch | 7 | 0 | 7 |
| §2 Optimizers | 9 | 0 | 9 |
| §3 Regularization | 8 | 0 | 8 |
| §4 Hyperparameter tuning | 6 | 0 | 6 |
| §5 CNNs | 10 | 0 | 10 |
| §6 Sequence models | 5 | 0 | 5 |
| §7 Transformers | 11 | 0 | 11 |
| §8 Broader ML | 5 | 0 | 5 |
| §9 Fundamentals of DL extras | 12 | 0 | 12 |
| **Subtotal (pending → completed)** | **73** | **0** | **73** |
| New gap questions (Part B, 11 topics) | 60 | n/a | 60 |
| Math, coding, scenarios, recent topics (Part C, 4 topics, update 3) | 40 | n/a | 40 |
| QUIZ.md, ML_QUIZ.md, cmqs of ld, Visual Sort notes A-H, TRANSFORMERS_IN_DEPTH §9 | already answered | ✅ | unchanged |

All answers are in [DL_INTERVIEW_QUESTIONS.md](./DL_INTERVIEW_QUESTIONS.md); the original question file got only a one-line pointer to it.

---

## Still optional (not added)

- Interpretability code (saliency / Grad-CAM on the CNN or ResNet18 model).
- Mixed-precision and gradient-accumulation code (described in §24, no script).
- A PyTorch port of the three Keras Streamlit apps, and a FastAPI service around `predict()`.
- A diffusion-model toy (DDPM on 2-D points).
- Object detection / segmentation (YOLO, U-Net), and time-series forecasting with LSTMs.
- RL code (the repo has a summary only; it's outside the core DL path).
- Applying the fixes above to the original notebooks (left untouched on purpose).

---

## Changelog

### Update 3 (2026-12-14): bug fixes, roadmap, math, must-know concepts, more diagrams and questions

**Bug fixes** (only the affected cells were edited; their outputs were cleared; every notebook passes `nbformat.validate`):

| # | File | Change | How it was verified |
|---|---|---|---|
| 1 | `Model_Optimization_HyperparameterTuning_Exercise/Model_Optimization_Hyperparameter_Tunning_Excerise_Solution.ipynb` (cells 18, 33), `Model_Optimization_Training_Exercises/Model_Optimization_Training_Alogrithms_Excerise_1_solution.ipynb` (cell 12) | Removed `nn.Softmax(dim=1)`; models return logits | Ran the edited model classes: output shape (16, 10), no Softmax module, `CrossEntropyLoss` + `backward()` works (initial loss ≈ 2.30 = ln 10) |
| 2 | `CNN_Exercise/CNNs_Solutions.ipynb` (cell 14), `CNN_Exercise/Transfer_Learning_Solutions.ipynb` (cell 8) | Removed redundant `nn.LogSoftmax` | Forward pass gives logits of shape (4, 10) and (2, 102); loss and backward work |
| 3 | `NeuralNetworks_Training_Exercise/Neural_Network_Training_Solutions.ipynb` (cell 22) | Fit scaler on `X_train`, transform `X_val` | Ran the cell: `X_train` in [0, 1]; `X_val` ≈ [-0.006, 1.002] (expected for unseen data) |
| 4 | Same notebook (cell 38) | Split before scaling; scaler fit on the train split | Ran with the agriculture CSV: `X_train` in [0, 1], shapes (8, 6) / (2, 6) |
| 5 | `Krish_Naik_Bootcamp_DL/simple_rnn_imdb/app.py` | Known words → index + 3, unknown → 2, ids ≥ 10000 → 2 | Extracted `preprocess_text` and tested: "The movie was great zyzzyva" → `[4, 20, 2, 87, 2]`; file compiles |

**Formatting:** `\( \)` and `\[ \]` math converted to `$ $` / `$$ $$` in four Krish_Naik_Bootcamp_DL notes so GitHub renders it (no wording changed).

**New and updated docs:**

- [ROADMAP.md](../ROADMAP.md): 11-phase roadmap (prerequisites → capstone) with goals, must-know concepts, links, checklists, mini-projects and time estimates.
- [DL_MATH.md](./DL_MATH.md): 15 sections of derivations (backprop, softmax + CE, optimizers, normalization, conv arithmetic, RNN/LSTM, attention and √d_k, positional encoding, initialization, VAE ELBO, GAN minimax).
- [MUST_KNOW_CONCEPTS.md](./MUST_KNOW_CONCEPTS.md): a 40-item checklist.
- [RESOURCES.md](./RESOURCES.md): free books, courses, papers and tools; every link checked.
- [DL_DIAGRAMS.md](./DL_DIAGRAMS.md): 22 → 34 diagrams (computational graph, optimizer tree, bias–variance flow, BN vs LN, QKV flow, multi-head attention, Transformer families, LoRA, RAG, MLOps pipeline, debugging flowchart, KV cache).
- [DL_INTERVIEW_QUESTIONS.md](./DL_INTERVIEW_QUESTIONS.md): Part C adds 40 questions (133 → 173).

### Update 2 (2026-12-14): concept code and interview answers

13 runnable scripts in [concepts_code/](../concepts_code/README.md), cheat-sheet sections 15–24, diagrams 17–22, and answers to all 133 Part A/B interview questions.
