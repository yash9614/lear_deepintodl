# Notes from *Fundamentals of Deep Learning* (2nd edition)

<!-- nav -->
**[← Back to README](../../../README.md)** · [Docs map](../../README.md) · Start: [Ch. 01](./01_linear_algebra.md) →
<!-- /nav -->

Section-wise study notes extracted from the PDF you shared and mapped onto this repo.

| | |
|---|---|
| **Book** | *Fundamentals of Deep Learning: Designing Next-Generation Machine Intelligence Algorithms*, 2nd ed. |
| **Authors** | Nithin Buduma, Nikhil Buduma and Joe Papa, with contributions by Nicholas Locascio |
| **Publisher** | O'Reilly Media, May 2022 (ISBN 978-1-492-08218-7) |
| **Supplied PDF** | 299 pages, text-based (no OCR needed). It contains the front matter and **chapters 1 to 11**; it is cut off in the middle of chapter 11 (Interpretability), so **chapters 12 (Memory-augmented networks) and 13 (Deep reinforcement learning) and the index are not in it**. |

**How these notes were made.** Each chapter was read and rewritten in compact form: key ideas, formulas, intuition, gotchas and interview angles, plus pointers to the runnable code in this repo. They are paraphrased study notes, not a copy of the book; buy or borrow the book for the full text, figures and code listings. The PDF itself is **not** stored in the repo.

**Relation to older notes.** [BOOK_CONCEPTS_EXPANDED.md](../../../Krish_Naik_Bootcamp_DL/BOOK_CONCEPTS_EXPANDED.md), [GENERATIVE_AND_INTERPRETABILITY.md](../../../Krish_Naik_Bootcamp_DL/GENERATIVE_AND_INTERPRETABILITY.md) and [REINFORCEMENT_LEARNING_SUMMARY.md](../../../Krish_Naik_Bootcamp_DL/REINFORCEMENT_LEARNING_SUMMARY.md) are short summaries of the same book. The notes here go deeper chapter by chapter and are linked to the math, diagrams, interview bank and code. Chapters 12 and 13 stay covered by the older summaries only.

## Chapter → repo map

| Ch. | Book chapter | Notes | Main repo sections | Practice (notebooks / scripts) |
|---|---|---|---|---|
| 1 | Linear algebra | [01](./01_linear_algebra.md) | [DL_MATH §1, §3, §19](../../DL_MATH.md#19-eigenvectors-pca-and-the-svd) · [Cheatsheet §28](../../DL_CONCEPTS_CHEATSHEET.md#28-linear-algebra-probability-and-information-refresher) | numpy; [01](../../../concepts_code/01_mlp_from_scratch_numpy.py) |
| 2 | Probability | [02](./02_probability.md) | [DL_MATH §4, §17](../../DL_MATH.md#17-information-theory-and-bayes-in-one-page) · [Cheatsheet §3, §28](../../DL_CONCEPTS_CHEATSHEET.md#3-loss-functions) | [11](../../../concepts_code/11_metrics_and_overfitting.py) |
| 3 | The neural network | [03](./03_neural_network.md) | [Cheatsheet §1–2](../../DL_CONCEPTS_CHEATSHEET.md#1-neuron-layer-network) · ROADMAP phase 1 | `NeuralNetworks_PyTorch_Exercise/` |
| 4 | Training feed-forward nets | [04](./04_training_feedforward_networks.md) | [DL_MATH §4–7](../../DL_MATH.md#6-backpropagation-for-a-2-layer-network) · [Diagrams 2, 3, 6, 23](../../DL_DIAGRAMS.md#23-computational-graph-and-backprop-for-a-2-layer-net) | `NeuralNetworks_Training_Exercise/`; [01](../../../concepts_code/01_mlp_from_scratch_numpy.py) |
| 5 | PyTorch | [05](./05_pytorch.md) | [Cheatsheet §23](../../DL_CONCEPTS_CHEATSHEET.md#23-saving-loading-and-deployment-basics) | `PyTorch_Exercise/`; [13](../../../concepts_code/13_save_load_and_deploy_basics.py) |
| 6 | Beyond gradient descent | [06](./06_beyond_gradient_descent.md) | [DL_MATH §7, §16](../../DL_MATH.md#16-curvature-the-hessian-and-why-plain-gradient-descent-struggles) · [Cheatsheet §25](../../DL_CONCEPTS_CHEATSHEET.md#25-the-optimization-landscape-saddles-conditioning-and-optimizers) · [Diagrams 24, 35](../../DL_DIAGRAMS.md#35-why-training-is-hard-and-what-fixes-it) | `Model_Optimization_Training_Exercises/`; [03](../../../concepts_code/03_optimizers_and_lr_schedules.py), [14](../../../concepts_code/14_loss_landscape_and_momentum.py) |
| 7 | Convolutional networks | [07](./07_convolutional_neural_networks.md) | [DL_MATH §8–9, §18](../../DL_MATH.md#18-gram-matrices-and-neural-style-transfer) · [Cheatsheet §8, §17–18](../../DL_CONCEPTS_CHEATSHEET.md#8-convolutional-networks-and-transfer-learning) · [Diagrams 7, 17, 26, 36](../../DL_DIAGRAMS.md#36-neural-style-transfer-gram-matrix-losses) | `CNN_Exercise/`; [04](../../../concepts_code/04_batchnorm_layernorm_dropout.py), [05](../../../concepts_code/05_cnn_shapes_and_resnet_block.py) |
| 8 | Embeddings and representation learning | [08](./08_embeddings_and_representation_learning.md) | [Cheatsheet §19, §22](../../DL_CONCEPTS_CHEATSHEET.md#22-word-embeddings) · [Diagrams 37, 38](../../DL_DIAGRAMS.md#37-pca-vs-autoencoder-vs-denoising-and-sparse-autoencoders) | [09](../../../concepts_code/09_autoencoder_and_vae.py), [12](../../../concepts_code/12_word_embeddings_skipgram.py) |
| 9 | Models for sequence analysis | [09](./09_models_for_sequence_analysis.md) | [DL_MATH §10–12](../../DL_MATH.md#10-rnn-and-lstm-equations) · [Cheatsheet §9–11](../../DL_CONCEPTS_CHEATSHEET.md#9-embeddings-and-sequence-models-rnn-lstm-gru) · [Diagrams 12, 27, 39](../../DL_DIAGRAMS.md#39-beam-search-expand-and-prune) | `Transformers_Exercise/`; [06](../../../concepts_code/06_rnn_lstm_gru_pytorch.py), [07](../../../concepts_code/07_seq2seq_attention.py), [08](../../../concepts_code/08_transformer_from_scratch.py) |
| 10 | Generative models | [10](./10_generative_models.md) | [DL_MATH §14–15, §20](../../DL_MATH.md#20-score-functions-langevin-dynamics-and-denoising-score-matching) · [Cheatsheet §19–20, §27](../../DL_CONCEPTS_CHEATSHEET.md#27-score-based-generative-models-and-langevin-dynamics) · [Diagram 40](../../DL_DIAGRAMS.md#40-three-families-of-generative-models) | [09](../../../concepts_code/09_autoencoder_and_vae.py), [10](../../../concepts_code/10_gan_1d.py), [16](../../../concepts_code/16_score_matching_and_langevin.py) |
| 11 | Interpretability (partial) | [11](./11_interpretability.md) | [Cheatsheet §26](../../DL_CONCEPTS_CHEATSHEET.md#26-interpretability-methods) · [Diagram 41](../../DL_DIAGRAMS.md#41-choosing-an-interpretability-method) | [15](../../../concepts_code/15_interpretability_permutation_and_pdp.py) |
| 12–13 | Memory-augmented nets; deep RL | not in the PDF | [REINFORCEMENT_LEARNING_SUMMARY.md](../../../Krish_Naik_Bootcamp_DL/REINFORCEMENT_LEARNING_SUMMARY.md) | n/a |

## What else this extraction added to the repo

- [DL_MATH.md](../../DL_MATH.md) §16–20: Hessian and curvature, information theory and Bayes, Gram matrices, eigenvectors/PCA/SVD, score matching and Langevin dynamics.
- [DL_DIAGRAMS.md](../../DL_DIAGRAMS.md) diagrams 35–41.
- [MUST_KNOW_CONCEPTS.md](../../MUST_KNOW_CONCEPTS.md) extras 41–50.
- [DL_INTERVIEW_QUESTIONS.md](../../DL_INTERVIEW_QUESTIONS.md) Part D (30 questions).
- [Cheat sheet](../../DL_CONCEPTS_CHEATSHEET.md) sections 25–28.
- Three runnable scripts: [14](../../../concepts_code/14_loss_landscape_and_momentum.py), [15](../../../concepts_code/15_interpretability_permutation_and_pdp.py), [16](../../../concepts_code/16_score_matching_and_langevin.py).
- [ROADMAP.md](../../../ROADMAP.md): a chapter-to-phase table at the end.

## Skipped on purpose

Long code listings and figures (reproduced would be copying; the repo has its own runnable versions), exercises and the book's TensorFlow-era historical asides, and everything in chapters 12–13 (absent from the PDF).

---

<!-- footnav -->
**[← Back to README](../../../README.md)** · [Docs map](../../README.md) · Start: [Ch. 01](./01_linear_algebra.md) →
<!-- /footnav -->
