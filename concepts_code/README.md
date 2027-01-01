# concepts_code: small runnable PyTorch demos

**[← Back to README](../README.md)** · [Docs map](../docs/README.md) · [Roadmap](../ROADMAP.md)

Self-contained scripts for the deep learning concepts the course notebooks don't cover in code (or only mention). Each file:

- runs on a laptop CPU in a few seconds (about 10 s at most; all 21 take about a minute),
- uses synthetic data (no downloads, nothing written to the repo),
- prints what it measured so you can see the concept, not just read about it,
- is heavily commented, and its docstring has the same four lines: the concept, `Run:`, `Expect:` and `Docs:` (the cheat-sheet, math and diagram sections it supports; see the [docs map](../docs/README.md)),
- starts with three header comments, `# Demonstrates:`, `# Related note:` and `# Related interview Qs:`, that point back to the notes and to the interview question IDs in [Interview Q&A](../docs/DL_INTERVIEW_QUESTIONS.md).

## Setup

~~~bash
pip install -r requirements.txt     # torch + numpy (CPU build is enough); scikit-learn only for script 15
python 01_mlp_from_scratch_numpy.py # one script
python run_all.py                   # all 21 with a pass/fail table (python run_all.py 03 08 for a subset)
~~~

From the repository root, use `uv sync` (Python 3.12+), or install the same three packages with pip. For the smaller CPU-only PyTorch wheel on Linux and Windows, add `--extra-index-url https://download.pytorch.org/whl/cpu` to the pip command. On macOS, omit that option.

## Files

| # | File | Concepts | What you should see |
|---|---|---|---|
| 01 | [01_mlp_from_scratch_numpy.py](01_mlp_from_scratch_numpy.py) | Perceptron vs MLP, manual backprop, gradient checking | Linear model stuck near 50% on XOR; analytic vs numeric gradients agree to about 1e-9; MLP reaches about 99% |
| 02 | [02_weight_init_and_gradient_flow.py](02_weight_init_and_gradient_flow.py) | Xavier vs Kaiming init, vanishing/exploding gradients, gradient clipping | Per-layer gradient norms collapse with tiny weights or sigmoid; ReLU + Kaiming stays healthy; clipping rescales the norm to 1 |
| 03 | [03_optimizers_and_lr_schedules.py](03_optimizers_and_lr_schedules.py) | SGD, Momentum, RMSprop, Adam, AdamW; StepLR, Cosine, warmup, OneCycle, ReduceLROnPlateau | Side-by-side validation accuracy and the learning-rate trace for each schedule |
| 04 | [04_batchnorm_layernorm_dropout.py](04_batchnorm_layernorm_dropout.py) | BatchNorm vs LayerNorm (manual vs nn), running stats, train/eval behaviour, inverted dropout | Manual formulas match `nn` modules; an 8-layer MLP trains far better with normalization |
| 05 | [05_cnn_shapes_and_resnet_block.py](05_cnn_shapes_and_resnet_block.py) | Conv output-size formula, parameter counts, receptive field, residual block, global average pooling | Formula matches `nn.Conv2d` for each setting; a tiny ResNet learns a synthetic image task |
| 06 | [06_rnn_lstm_gru_pytorch.py](06_rnn_lstm_gru_pytorch.py) | `nn.RNN` / `nn.LSTM` / `nn.GRU`, forget-gate bias, gradient flow through time, packed sequences | Gradient reaching t=0 is about 0 (RNN) and 1e-23 (GRU) but about 1e-3 for the LSTM with forget-bias 1 |
| 07 | [07_seq2seq_attention.py](07_seq2seq_attention.py) | Encoder-decoder, additive attention, teacher forcing, greedy decoding | About 98% exact-match on sequence reversal and a readable anti-diagonal attention map |
| 08 | [08_transformer_from_scratch.py](08_transformer_from_scratch.py) | Scaled dot-product attention, causal mask, multi-head attention, sinusoidal PE, pre-norm encoder block | Our MHA equals `nn.MultiheadAttention` numerically; a tiny Transformer solves a first-vs-last-token task |
| 09 | [09_autoencoder_and_vae.py](09_autoencoder_and_vae.py) | Autoencoder, denoising AE, VAE (reparameterization, KL, ELBO), AE anomaly detection | Denoising cuts MSE about 6x; VAE samples look like the data; anomalies get flagged |
| 10 | [10_gan_1d.py](10_gan_1d.py) | GAN training loop, non-saturating loss, `detach()`, mode collapse check | Generated samples match the two real modes (about 50/50 split) |
| 11 | [11_metrics_and_overfitting.py](11_metrics_and_overfitting.py) | Precision, recall, F1, ROC-AUC, PR-AUC from scratch; threshold tuning; `pos_weight`; EarlyStopping helper | "Always negative" gets 95% accuracy and 0 recall; learning curves show overfitting and early stopping restores the best epoch |
| 12 | [12_word_embeddings_skipgram.py](12_word_embeddings_skipgram.py) | One-hot vs embeddings, skip-gram with negative sampling, cosine similarity | Animals cluster with animals and vehicles with vehicles |
| 13 | [13_save_load_and_deploy_basics.py](13_save_load_and_deploy_basics.py) | state_dict, checkpoints for resuming, `map_location`, `inference_mode`, `torch.export`, seeds, a `predict()` handler | Exported model matches eager output; deployment checklist |
| 14 | [14_loss_landscape_and_momentum.py](14_loss_landscape_and_momentum.py) | Model identifiability (permuting units, ReLU rescaling), init-to-solution interpolation, saddle point, ill-conditioning vs momentum | Output changes about 1e-8 under permutation/rescaling; loss falls smoothly along the interpolation line; GD needs 240 steps vs 95 with momentum on a condition-number-50 quadratic |
| 15 | [15_interpretability_permutation_and_pdp.py](15_interpretability_permutation_and_pdp.py) | Permutation importance, partial dependence, the correlated-feature pitfall (needs scikit-learn) | One sensor of six: MSE rise about 39; all six together: about 1,400 |
| 16 | [16_score_matching_and_langevin.py](16_score_matching_and_langevin.py) | Score function, Langevin dynamics, denoising score matching in 1-D | Both modes (-2, 2) are found with the exact and the learned score; mode weights are not recovered (known Langevin limitation) |
| 17 | [17_reference_course_worked_examples.py](17_reference_course_worked_examples.py) | Reference-course hand calculations: forward pass, sigmoid/BPTT vanishing products, LSTM forget gate, "The cat sat" self-attention, sqrt(d_k) scaling, sinusoidal PE, LayerNorm, look-ahead mask | Every asserted value matches [Reference course worked examples](../docs/REFERENCE_COURSE_WORKED_EXAMPLES.md) (NumPy only) |
| 18 | [18_book_and_ref_notebooks_verified.py](18_book_and_ref_notebooks_verified.py) | Reference-notebook param counts (ANN, IMDB RNN, Hamlet LSTM/GRU), sparse CE vs one-hot memory, IMDB `+3` fix, temperature/top-k, Fast-Food Delta Rule, GroupNorm at N=1, sparse autoencoder KL, GAN $D^*$ and VAE closed-form KL | All 8 sections pass assertions against [Reference notebooks deep dive](../docs/REFERENCE_NOTEBOOKS_DEEP_DIVE.md) and book notes 04/07/08/10 |
| 19 | [19_interview_qa_pdf_verified.py](19_interview_qa_pdf_verified.py) | D6 checks: sigmoid vs ReLU gradient flow, identical initialization, conv/LSTM/GRU parameter counts, valid vs same padding, inverted dropout, softmax + CE gradient, dying ReLU, translation equivariance, perplexity, GAN generator gradients, LSTM h = o·tanh(c) | All 11 sections pass assertions against [Interview Q&A D6](../docs/DL_INTERVIEW_QUESTIONS.md#d6-from-a-2020-interview-qa-compilation) |
| 20 | [20_ddpm_toy.py](20_ddpm_toy.py) | Tiny DDPM on a ring of 8 Gaussians: forward noising, noise-prediction loss, ancestral sampling | Loss falls during training; samples land on the ring and cover all 8 modes |
| 21 | [21_from_scratch_interview_drills.py](21_from_scratch_interview_drills.py) | Ten from-scratch interview coding drills in NumPy: attention with causal mask, multi-head attention, LayerNorm, training loop, LoRA, MLP backprop, cosine LR with warmup, temperature scaling and ECE, focal loss, stable softmax | Every drill prints PASS and the script ends with "all 10 drills passed"; guide: [Coding drills](../docs/CODING_DRILLS_FROM_SCRATCH.md) |

Numbers vary a little between machines and PyTorch versions. All 16 scripts were re-run end to end on CPU with `run_all.py` in update 5 (script 15 also needs scikit-learn); the run log with timings is in [GAP_ANALYSIS](../docs/GAP_ANALYSIS.md#run-log-for-concepts_code-cpu-pytorch-2x-python-313-re-run-in-update-5). Scripts 14–16 accompany the notes on *Fundamentals of Deep Learning* in [docs/pdf_notes/fundamentals_of_dl/](../docs/pdf_notes/fundamentals_of_dl/README.md).

## Suggested order

Follow the roadmap phases: 01 → 02 → 03 → 04 (phases 1–3), 05 (phases 4–5), 06 → 12 → 07 → 08 (phases 6–7), then 09, 10 (generative models), 11, 13 (evaluation and deployment). Scripts 14–16 go with the *Fundamentals of Deep Learning* notes: 14 after phase 2 (optimization), 15 after phase 9 (interpretability), 16 alongside generative models.
