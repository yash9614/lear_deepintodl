# Changelog

All rounds of updates to this repo, newest first. Each round was a pull request; counts are as of that round. Navigation: [README](./README.md) · [Docs map](./docs/README.md) · [Gap analysis](./docs/GAP_ANALYSIS.md) (coverage matrix and bug list).

### Update 16 (2027-01-02): shorter README, corrected notebook names and simpler setup

- Shortened the [README](./README.md) and added a five-minute Quick Start. The full learning tracks, contents and setup options moved to the [detailed guide](./docs/README_DETAILED.md).
- Corrected spelling in six optimization notebook filenames (`Tunning`, `Alogrithms` and `Excerise`) and updated references. The two `(2)` duplicate notebooks and historical changelog entries are unchanged.
- Made `uv sync` install the minimal concept-script dependencies by default, organized other packages into optional extras and a development group, and added [requirements-notebooks.txt](./requirements-notebooks.txt) for pip users.
- Added a [Makefile](./Makefile) with setup, run and test shortcuts, support for selecting concept scripts by name, and consistency guidance in [CONTRIBUTING](./CONTRIBUTING.md#keeping-notes-concept-scripts-and-verification-scripts-consistent). Corrected stale counts in the docs map and contributing notes. No educational content was removed.

### Update 15 (2027-01-02): end-to-end production MLOps example

- New [MLOps_End_to_End/](./MLOps_End_to_End/README.md): a CPU script, an executed notebook and pytest tests covering early stopping and best-checkpoint restoration, temperature scaling, validation-based threshold tuning, monitoring of a simulated distribution shift, safetensors saving and FastAPI serving.
- Linked from [Roadmap Phase 9](./ROADMAP.md#phase-9-evaluation-deployment-and-mlops-basics), [START_HERE](./START_HERE.md), the production checklist and case studies, and the README. Added the `mlops` dependency extra and updated NumPy to 2.6.0.
- Corrected the README repository tree, which said 18 concept scripts, to 21. The number of concept scripts is unchanged; the MLOps script is counted separately as one additional example.

### Update 14 (2027-01-02): GitHub math formatting

- Converted 12 inline expressions in [Zero-to-Hero quiz](./docs/DL_ZERO_TO_HERO_QUIZ.md) and 2 in the model optimization exercises, solution 2 notebook, to dollar-delimited math so GitHub renders them. No wording or formulas changed.

### Update 13 (2027-01-02): compressed time-boxed study paths

- New [START_HERE.md](./START_HERE.md): a 2-week core interview sprint (28 h), a 4-week core + one track path (40 h, five track choices) and an 8-week fuller path (64 h), each with minimum reading, code to run and a question set.
- Linked from the top of the [README](./README.md) and from the [ROADMAP](./ROADMAP.md); moved the README's last-updated note to the top.
- Reconciled the full ROADMAP estimate to 16–18 weeks, the sum of its phase estimates, and corrected the [2-week interview shortlist](./docs/INTERVIEW_2WEEK_SHORTLIST.md) introduction to 50 questions, matching its table.

### Update 12 (2027-01-01): deep-learning notes from an ML interview Q&A PDF

Source: the user-supplied *100 Machine Learning Interview Questions and Answers* (24 pages, 100 questions). Only the deep-learning content was used, and the PDF itself was not committed.

- [Classical ML vs deep learning](./docs/CLASSICAL_ML_VS_DL.md#how-ai-machine-learning-and-deep-learning-relate): how AI, ML and DL relate.
- [Interview Q&A](./docs/DL_INTERVIEW_QUESTIONS.md#b1-foundations): added the perceptron learning rule to B1.1 and compared MLPs with Boltzmann machines in [214](./docs/DL_INTERVIEW_QUESTIONS.md#d6-from-a-2020-interview-qa-compilation).
- [Cheat sheet](./docs/DL_CONCEPTS_CHEATSHEET.md#9-embeddings-and-sequence-models-rnn-lstm-gru): added sequence learning tasks and the relation to sliding windows and older sequence labellers; added a note on historical remedies for vanishing gradients in [§4](./docs/DL_CONCEPTS_CHEATSHEET.md#4-forward-pass-backpropagation-gradient-descent).
- No new questions, sections or diagrams, so counts are unchanged. Fixed two broken links at the top of the [Zero-to-Hero quiz](./docs/DL_ZERO_TO_HERO_QUIZ.md).

### Update 11 (2026-12-28): polish (distributed training and preference optimization depth, inline diagrams, companion repositories)

- **Deeper advanced topics:** [Advanced topics overview](./docs/ADVANCED_TOPICS_OVERVIEW.md) now covers mixed-precision Adam memory (about 16 bytes per parameter), ZeRO-1/2/3 and FSDP memory and communication, DDP bucketing and batch/LR scaling, Megatron-style tensor parallelism, GPipe vs 1F1B and the pipeline bubble fraction, activation checkpointing and FlashAttention, a "which parallelism when" table, the three-stage RLHF pipeline with the PPO clipped objective, DPO's implicit reward and pitfalls, a comparison of PPO, DPO, GRPO, ORPO, SimPO and RLAIF, reward hacking and evaluation pitfalls, and 10 collapsible interview Q&As. Two new diagrams.
- **Inline diagrams:** 9 inline Mermaid diagrams added to topic notes that had none: book notes chapters 03 (neurons), 04 (backprop), 06 (optimizers), 07 (residual block), 09 (self-attention) and 10 (generative families), plus [Diffusion models](./docs/DIFFUSION_MODELS.md), [Large-scale training](./docs/LARGE_SCALE_TRAINING.md) and [Production MLOps](./docs/PRODUCTION_MLOPS.md). The repo now has 80 Mermaid diagrams; the central [diagrams file](./docs/DL_DIAGRAMS.md) still has 52.
- **Companion repositories:** a [Companion repositories](./README.md#companion-repositories) section near the top of the README links `st_aats1` and `ml-core-notes` (before this repo) and the generative and agentic AI learning paths (after it). The bottom "Related repositories" section now points to it.

### Update 10 (2026-12-28): evaluation feedback (learning tracks, interview shortlist, mocks, production, drills)

Implements the 11 suggestions from the repository evaluation.

- **Learning tracks:** [Recommended learning tracks](./docs/README_DETAILED.md#recommended-learning-tracks) in the README and [ROADMAP](./ROADMAP.md#recommended-learning-tracks) (Core, Vision, Sequence / LLM, Generative, Production), plus a [progress checklist](./ROADMAP.md#progress-checklist) near the top of the roadmap.
- **Interview prep:** [2-week shortlist](./docs/INTERVIEW_2WEEK_SHORTLIST.md) of 50 questions drawn from the 243, by day with tags and recall cues; [four timed 30-minute mock interviews](./docs/MOCK_INTERVIEWS_30MIN.md) with answer keys and a scoring rubric.
- **Production and evaluation:** [Production checklist](./docs/PRODUCTION_CHECKLIST.md) (drift and label delay, monitoring, serving trade-offs, cost vs latency, rollout and rollback), [Evaluation beyond accuracy](./docs/EVALUATION_BEYOND_ACCURACY.md), and three [end-to-end case studies](./docs/END_TO_END_CASE_STUDIES.md) with illustrative numbers.
- **Coding drills:** [Coding drills from scratch](./docs/CODING_DRILLS_FROM_SCRATCH.md) and new [concepts_code/21_from_scratch_interview_drills.py](./concepts_code/21_from_scratch_interview_drills.py) with 10 NumPy drills (21 scripts total).
- **Lighter areas:** [Advanced topics overview](./docs/ADVANCED_TOPICS_OVERVIEW.md) on distributed training, RLHF/DPO and multimodal models.
- **Navigation:** [How the pieces fit together](./docs/HOW_IT_FITS_TOGETHER.md) (tracks diagram), [Classical ML vs deep learning](./docs/CLASSICAL_ML_VS_DL.md), and Related repositories sections in the README and roadmap.
- **Script headers:** every script in `concepts_code/` now starts with `# Demonstrates:`, `# Related note:` and `# Related interview Qs:` comments.

### Update 9 (2026-12-25): review suggestions (diffusion demo, LoRA lab, MLflow tracking, root environment, capstone, housekeeping)

- New [concepts_code/20_ddpm_toy.py](./concepts_code/20_ddpm_toy.py): tiny DDPM on a ring of 8 Gaussians, with a hands-on section in [Diffusion Models](./docs/DIFFUSION_MODELS.md#hands-on-train-a-tiny-ddpm-on-2-d-data).
- New [LoRA instruction-tuning lab](./LLM_PEFT_Exercise/README.md): exercise and solution notebooks plus a script, comparing LoRA with full fine-tuning on distilgpt2.
- Experiment tracking with local MLflow (SQLite): cells appended to the [neural networks clean solution](./NeuralNetworks_PyTorch_Exercise/Neural_Networks_PyTorch_Solutions_Clean.ipynb), logging in the LoRA lab and the capstone, and the guide [EXPERIMENT_TRACKING.md](./docs/EXPERIMENT_TRACKING.md).
- Root [pyproject.toml](./pyproject.toml) with extras `core`, `notebooks`, `nlp`, `tracking`, `apps`, and [uv.lock](./uv.lock).
- New [capstone](./Capstone_Spam_LoRA/README.md): SMS spam classifier, TF-IDF baseline vs frozen DistilBERT vs DistilBERT + LoRA, validation-tuned threshold, MLflow, Streamlit app.
- Removed the Office lock file `~$epLearning.docx`. Large files are listed with options in [LARGE_FILES.md](./docs/LARGE_FILES.md); none were moved or deleted.
- Added [Diagrams 49–52](./docs/DL_DIAGRAMS.md#49-ddpm-forward-noising-training-and-ancestral-sampling) and [Interview Q&A D7](./docs/DL_INTERVIEW_QUESTIONS.md#d7-diffusion-training-lorapeft-and-experiment-tracking) (questions 238–243). Counts updated to 243 questions, 52 diagrams and 20 scripts.

### Update 8 (2026-12-25): interview Q&A from a 2020 compilation (DL only)

Source: a 2020 data-science interview Q&A compilation. Only the Deep Learning section and the deep-learning questions in Miscellaneous were used. No PDF or extracted text was committed.

- Added [Interview Q&A D6](./docs/DL_INTERVIEW_QUESTIONS.md#d6-from-a-2020-interview-qa-compilation): questions 214–237 (24 questions; 237 in the file). Topics already answered elsewhere were not repeated.
- Added [Diagrams 44–48](./docs/DL_DIAGRAMS.md#44-valid-vs-same-padding-and-a-filter-larger-than-the-input): padding, LSTM cell vs hidden state, hard vs soft parameter sharing, static vs contextual embeddings, GAN variants.
- New [concepts_code/19_interview_qa_pdf_verified.py](./concepts_code/19_interview_qa_pdf_verified.py) checks the D6 claims (19 scripts total).

### Update 7 (2026-12-18): book depth (*Fundamentals of Deep Learning*) & reference-notebooks deep dive

Sources: *Fundamentals of Deep Learning* (2nd ed., chapters 4, 7, 8, 10) and the 7 Keras notebooks + 3 Streamlit apps in `Nrish_Karik_SataDience/DL/`. No PDFs or extracted text were committed.

- New [Reference notebooks deep dive](./docs/REFERENCE_NOTEBOOKS_DEEP_DIVE.md): exact architecture & parameter-count tables (ANN 2,945; IMDB SimpleRNN 1,313,025; Hamlet LSTM 1,219,418 vs GRU 1,157,418), train/test & CV leakage fixes, `to_categorical` (472.9 MB) vs sparse CE (0.20 MB), IMDB `+3` OOV/vocab-overflow fix, temperature & top-k decoding, Streamlit `@st.cache_resource` checklist, and clean PyTorch equivalents.
- Enriched book chapter notes: Ch. 04 (Fast-Food Problem & Delta Rule), Ch. 07 (GroupNorm math & CNN visualization), Ch. 08 (sparse autoencoder Bernoulli KL penalty), Ch. 10 (optimal GAN discriminator $D^*$, VAE closed-form Gaussian KL, multi-scale score matching).
- Added [Diagrams 42–43](./docs/DL_DIAGRAMS.md#42-reference-notebook-artifact-and-leakage-checklist) (43 diagrams total) and [Interview Q&A D5](./docs/DL_INTERVIEW_QUESTIONS.md#d5-reference-notebooks-and-book-depth) (10 new questions, 213 total).
- New [concepts_code/18_book_and_ref_notebooks_verified.py](./concepts_code/18_book_and_ref_notebooks_verified.py) verifies every new calculation, shape, and parameter count (18 scripts total).

### Update 6 (2026-12-18): reference-course worked examples (Nrish_Karik_SataDience)

Source: the reference repo's DL folder (slide decks and Keras notebooks) and the deep-learning deck in its Stats folder (5-8). No PDFs or extracted text were committed.

- New [Reference course worked examples](./docs/REFERENCE_COURSE_WORKED_EXAMPLES.md): 17 sections redoing the slides' hand calculations (forward pass, loss and gradient sign, multi-path chain rule, sigmoid and BPTT vanishing products, RNN patterns, LSTM forget gate and variants, GRU, encoder-decoder and attention, "The cat sat" self-attention, $\sqrt{d_k}$ scaling, positional encoding, LayerNorm, masks), plus notebook patterns, a corrections table and 14 interview questions, with 1 Mermaid diagram.
- New [concepts_code/17_reference_course_worked_examples.py](./concepts_code/17_reference_course_worked_examples.py) (NumPy only) asserts every worked value.
- [Reference repo map](./docs/REFERENCE_REPO_MAP.md): notes that the slides' examples are now worked out here, and three more notebook observations.
- "See also" links in cheat sheet §4, §9 and §10; index links in README, docs map and concepts_code README.

### Update 5 (2026-12-14): polish pass (this release)

No new topics; the focus is consistency, navigation and checks.

**Navigation**
- New [README](./README.md) with a "Start here" path, table of contents, docs map and "how to use this repo".
- New [docs/README.md](./docs/README.md): which doc to open for which question, how the docs avoid repeating each other, reading orders and conventions.
- Every doc now has the same `← Back to README · Docs map · ← Prev · Next →` bar at the top and bottom; the 11 book-note chapters link to their neighbours.
- Cheat sheet, diagrams and math each have explicit Part banners with section ranges.

**Consolidation (cross-links instead of duplicates)**
- Each doc has a one-line "Where this fits" role statement pointing to the doc that owns the detail.
- "See also" lines (append-only) added to seven of the original `Krish_Naik_Bootcamp_DL/` notes.
- Update history moved here from GAP_ANALYSIS.md (single source).

**Fixes**
- Notation: one convention (`DL_MATH` notation box). Learning rate is $\eta$ everywhere (§16 used the book's $\varepsilon$); the PyTorch and book momentum forms are both stated and shown to be equivalent.
- Convolution output size is written the same way in the cheat sheet and DL_MATH: $\lfloor (n+2p-k)/s\rfloor+1$.
- DL_MATH §9: "multiply-adds per output map" corrected to "for the whole layer".
- Cheat sheet §25 momentum now uses the same form as §5.
- Stale counts: cheat sheet is 28 sections (README said 24), concept code is 16 scripts (README table listed 13), interview bank is 203 questions in four parts (Krish README omitted Part D), must-know is 50 items.
- Script 06 expected-output text corrected (RNN gradient at t=0 is exactly ~0, GRU about 4e-23).

**Diagrams**
- Diagram 1 now shows the 11-phase roadmap (it was the older 7-phase path); diagrams 16 and 35 redrawn.
- Long labels wrapped, decision nodes share one style, all 48 Mermaid diagrams in the repo parse with Mermaid 10.

**Code**
- Every script has the same docstring header: concept, `Run:`, `Expect:`, `Docs:`.
- New `concepts_code/run_all.py` runs all 16 and prints a pass/fail table; requirements annotated.

**Housekeeping**
- New CHANGELOG.md (this file) and CONTRIBUTING.md; broader .gitignore.
- New `tools/`: `check_links.py` (links and anchors), `check_math.py` (GitHub math lint), `check_mermaid.mjs` (real Mermaid parser) and a ready-to-enable CI workflow `tools/ci/checks.yml`.
- Recommended deletions (not done): see CONTRIBUTING.md and the PR description.

### Update 4 (2026-12-14): content extracted from *Fundamentals of Deep Learning* (2nd ed.)

Source: the PDF you supplied (299 pages, text-based; chapters 1 to 11, ending partway through chapter 11; chapters 12 and 13 are not in it). Only paraphrased notes were added; the PDF is not stored in the repo.

- [docs/pdf_notes/fundamentals_of_dl/](./docs/pdf_notes/fundamentals_of_dl/README.md): index plus 11 chapter notes mapped to the repo.
- [DL_MATH.md](./docs/DL_MATH.md): sections 16–20 (Hessian and curvature, information theory and Bayes, Gram matrices, eigenvectors/PCA/SVD, score matching and Langevin dynamics).
- [DL_DIAGRAMS.md](./docs/DL_DIAGRAMS.md): 34 → 41 diagrams.
- [MUST_KNOW_CONCEPTS.md](./docs/MUST_KNOW_CONCEPTS.md): 40 → 50 items.
- [DL_INTERVIEW_QUESTIONS.md](./docs/DL_INTERVIEW_QUESTIONS.md): Part D adds 30 questions (173 → 203).
- [DL_CONCEPTS_CHEATSHEET.md](./docs/DL_CONCEPTS_CHEATSHEET.md): sections 25–28.
- [concepts_code/](./concepts_code/README.md): scripts 14–16, all run on CPU (loss landscape and momentum; permutation importance and PDP; score matching and Langevin).
- [ROADMAP.md](./ROADMAP.md): a "Companion reading" table mapping book chapters to phases.
- **Fixed a documentation corruption from update 3:** an earlier edit of this file had accidentally inserted a second copy of the document into the "Bugs and quirks" section (a replacement-string slip). The duplicate was removed; nothing else changed.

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

- [ROADMAP.md](./ROADMAP.md): 11-phase roadmap (prerequisites → capstone) with goals, must-know concepts, links, checklists, mini-projects and time estimates.
- [DL_MATH.md](./docs/DL_MATH.md): 15 sections of derivations (backprop, softmax + CE, optimizers, normalization, conv arithmetic, RNN/LSTM, attention and √d_k, positional encoding, initialization, VAE ELBO, GAN minimax).
- [MUST_KNOW_CONCEPTS.md](./docs/MUST_KNOW_CONCEPTS.md): a 40-item checklist.
- [RESOURCES.md](./docs/RESOURCES.md): free books, courses, papers and tools; every link checked.
- [DL_DIAGRAMS.md](./docs/DL_DIAGRAMS.md): 22 → 34 diagrams (computational graph, optimizer tree, bias–variance flow, BN vs LN, QKV flow, multi-head attention, Transformer families, LoRA, RAG, MLOps pipeline, debugging flowchart, KV cache).
- [DL_INTERVIEW_QUESTIONS.md](./docs/DL_INTERVIEW_QUESTIONS.md): Part C adds 40 questions (133 → 173).

### Update 2 (2026-12-14): concept code and interview answers

13 runnable scripts in [concepts_code/](./concepts_code/README.md), cheat-sheet sections 15–24, diagrams 17–22, and answers to all 133 Part A/B interview questions.

### Update 1 (2026-12-14): first documentation layer

[Concepts cheat sheet](./docs/DL_CONCEPTS_CHEATSHEET.md) (sections 1–14), the first 16 [diagrams](./docs/DL_DIAGRAMS.md), the [reference-repo map](./docs/REFERENCE_REPO_MAP.md) and a refreshed README.

*Before this: the original course notebooks, Krish Naik notes, quizzes and Streamlit apps (2026-11-30 and earlier).*
