# Docs map

<!-- nav -->
**[← Back to README](../README.md)** · [Roadmap](../ROADMAP.md) · Start with: [Must-know concepts](./MUST_KNOW_CONCEPTS.md) →
<!-- /nav -->

Everything under `docs/`, with one job per file so nothing is explained twice. If you only remember one rule: **the cheat sheet says what, the math says why, the checklist says whether you know it.**

## Which doc do I need?

| I want to… | Open | Why this one |
|---|---|---|
| Follow a study plan, phase by phase | [ROADMAP](../ROADMAP.md) | 11 phases with checklists, mini-projects and time estimates |
| **Set up quickly or see the full learning tracks** | [Detailed guide](./README_DETAILED.md) | Complete contents, learning tracks, notebooks and setup |
| **See a visual overview of 8 network types** | [8 Types of Neural Networks](./EIGHT_TYPES_OF_NEURAL_NETWORKS.md) | Intuitive infographic + one-line summary of each architecture |
| Look up an idea, its formula and its usual bug | [Cheat sheet](./DL_CONCEPTS_CHEATSHEET.md) | 28 short sections: idea → formula → gotchas → where to practice |
| See *why* a formula is true | [Math for DL](./DL_MATH.md) | 20 sections of short derivations (backprop, softmax + CE, Adam, attention, ELBO, Hessian, score matching) |
| Test myself on the essentials | [Must-know concepts](./MUST_KNOW_CONCEPTS.md) | 50-item tick-box list; each item is one line plus a link to the explanation |
| **Rapid self-test with 127 quiz questions** | [Zero-to-Hero Quiz Bank](./DL_ZERO_TO_HERO_QUIZ.md) | Krish-style multiple-choice practice covering foundations through CNNs |
| See a picture of a process or a decision | [Diagrams](./DL_DIAGRAMS.md) | 52 Mermaid diagrams (flows, architectures, "what to do when" trees) |
| Practise answering questions | [Interview Q&A](./DL_INTERVIEW_QUESTIONS.md) | 243 questions in four parts plus Sections D6–D7, with short spoken-length answers |
| Read one book chapter in depth | [Book notes](./pdf_notes/fundamentals_of_dl/README.md) | Chapters 1–11 of *Fundamentals of Deep Learning*, each mapped back to the sections above |
| Run something and watch it work | [concepts_code](../concepts_code/README.md) | 20 CPU-only PyTorch/NumPy scripts, one concept each |
| Find a free book, course or paper | [Resources](./RESOURCES.md) | Checked links, grouped by roadmap phase |
| Understand what was added and what was fixed | [Gap analysis](./GAP_ANALYSIS.md) · [CHANGELOG](../CHANGELOG.md) | Coverage matrix, bugs found in notebooks, per-round change history |
| Map this repo to the source repo of the notes | [Reference repo map](./REFERENCE_REPO_MAP.md) | Keras → PyTorch table and how to run the Streamlit apps |
| Redo the reference course's hand calculations | [Reference course worked examples](./REFERENCE_COURSE_WORKED_EXAMPLES.md) | 17 sections: forward pass, backprop, BPTT, LSTM gates, self-attention, positional encoding, LayerNorm, masks, with script 17 |
| Inspect the reference notebooks' param counts, bugs & PyTorch versions | [Reference notebooks deep dive](./REFERENCE_NOTEBOOKS_DEEP_DIVE.md) | Shape/param tables, `to_categorical` vs sparse CE, IMDB `+3` fix, temperature/top-k, Streamlit caching, PyTorch equivalents, script 18 |
| Review interview questions from a 2020 Q&A compilation | [Interview Q&A, Section D6](./DL_INTERVIEW_QUESTIONS.md#d6-from-a-2020-interview-qa-compilation) | Questions 214–237, with corrections to outdated 2020 answers; [Diagrams 44–48](./DL_DIAGRAMS.md#44-valid-vs-same-padding-and-a-filter-larger-than-the-input) and script 19 |
| **Modern vision (detection, segmentation, ViT)** | [Modern Vision](./MODERN_VISION.md) | Object detection, segmentation, Vision Transformers beyond basic CNNs |
| **Deeper diffusion models** | [Diffusion Models](./DIFFUSION_MODELS.md) | DDPM, score-based, latent diffusion, classifier-free guidance |
| **Large-scale training systems** | [Large-Scale Training](./LARGE_SCALE_TRAINING.md) | Mixed precision, gradient accumulation, DDP, FSDP |
| **Production MLOps** | [Production MLOps](./PRODUCTION_MLOPS.md) | Serving, monitoring, drift, reproducibility, feature stores |
| Track experiments | [Experiment tracking](./EXPERIMENT_TRACKING.md) | Local MLflow with SQLite: params, metrics, artifacts, models, `mlflow ui` |
| Practise LoRA fine-tuning | [LoRA lab](../LLM_PEFT_Exercise/README.md) | Instruction tuning on distilgpt2, trainable-parameter comparison, perplexity and exact match |
| Do the capstone | [SMS spam capstone](../Capstone_Spam_LoRA/README.md) | Spec, success criteria, measured results, Streamlit demo |
| Decide what to do with large files | [Large files](./LARGE_FILES.md) | Which large files moved to the GitHub Release, and what was left in place |
| **Choose a learning track** | [Recommended learning tracks](../ROADMAP.md#recommended-learning-tracks) · [How the pieces fit together](./HOW_IT_FITS_TOGETHER.md) | Core, Vision, Sequence / LLM, Generative and Production tracks, each independent after Core |
| **Revise for interviews in 2 weeks** | [2-week interview shortlist](./INTERVIEW_2WEEK_SHORTLIST.md) | 50 must-answer questions from the 243, by day, with recall cues and links to the full answers |
| **Rehearse a timed interview** | [Mock interviews](./MOCK_INTERVIEWS_30MIN.md) | Four 30-minute sets (core, vision, Transformers/LLMs, production) with answer keys and a rubric |
| **Practise coding from scratch** | [Coding drills](./CODING_DRILLS_FROM_SCRATCH.md) | 10 drills: attention, LayerNorm, training loop, LoRA, backprop, schedules, calibration, focal loss; script 21 |
| **Prepare a model for production** | [Production checklist](./PRODUCTION_CHECKLIST.md) | What breaks in production: drift, label delay, monitoring, serving trade-offs, cost, rollout and rollback |
| **Run a complete production pipeline** | [End-to-end MLOps example](../MLOps_End_to_End/README.md) | Training, calibration, simulated drift monitoring, saving and FastAPI serving |
| **Evaluate beyond accuracy** | [Evaluation beyond accuracy](./EVALUATION_BEYOND_ACCURACY.md) | Calibration, robustness and OOD, fairness and slices, cost-sensitive thresholds |
| **See an end-to-end project story** | [End-to-end case studies](./END_TO_END_CASE_STUDIES.md) | Defect classifier, LLM LoRA/QLoRA serving, post-launch distribution shift (illustrative numbers) |
| **Fill advanced gaps** | [Advanced topics overview](./ADVANCED_TOPICS_OVERVIEW.md) | Distributed training (DDP, FSDP, ZeRO, TP, PP), RLHF and DPO, multimodal models |
| **Decide between classical ML and DL** | [Classical ML vs deep learning](./CLASSICAL_ML_VS_DL.md) | AI vs ML vs DL, tabular vs unstructured data, data size, latency, cost, interpretability, hybrid pipelines |

## How the docs fit together

```mermaid
flowchart LR
    R["ROADMAP<br/>what to study, in order"] --> C["Cheat sheet<br/>idea, formula, gotcha"]
    C --> M["Math for DL<br/>derivations"]
    C --> D["Diagrams<br/>pictures of the same ideas"]
    C --> K["concepts_code<br/>run it"]
    B["Book notes<br/>chapter depth"] --> C
    C --> N["Must-know checklist<br/>can I explain it?"]
    N --> Q["Interview Q&A<br/>say it out loud"]
    R --> ADV["Advanced notes<br/>vision, diffusion, systems, MLOps"]
    R --> TYPES["8 Types overview<br/>visual map"]
    N --> QUIZ["Zero-to-Hero Quiz<br/>127 MCQs"]
```

Cross-links go **down the page, not sideways**: a doc links to the doc that owns the detail instead of repeating it. For example, the cheat sheet states the Adam update in one line and links to [DL_MATH §7](./DL_MATH.md#7-gradient-descent-momentum-and-adam) for the bias-correction argument.

## Suggested reading orders

| Goal | Order |
|---|---|
| **Learn from scratch** | ROADMAP → (per phase) cheat sheet section → run the matching notebook or script → tick the Must-know items |
| **Interview in a week** | Must-know (find the gaps) → cheat sheet for each gap → Interview Q&A parts A–C → Diagrams 25, 33 (debugging) |
| **Theory first** | Math notation box → Math §1–15 → book notes 01–06 → Math §16–20 |
| **Just the book** | [Book notes index](./pdf_notes/fundamentals_of_dl/README.md); every chapter ends with links to the cheat sheet, math, diagrams, code and questions |
| **Close industry gaps** | After Phase 5: [Modern Vision](./MODERN_VISION.md) · After Phase 8: [Diffusion Models](./DIFFUSION_MODELS.md) · After Phase 2/9: [Large-Scale Training](./LARGE_SCALE_TRAINING.md) and [Production MLOps](./PRODUCTION_MLOPS.md) |
| **Quick visual orientation** | [8 Types of Neural Networks](./EIGHT_TYPES_OF_NEURAL_NETWORKS.md) |
| **Rapid quiz practice** | [Zero-to-Hero Quiz Bank](./DL_ZERO_TO_HERO_QUIZ.md) |

## Conventions (the same everywhere)

- **Notation** is defined once, in the [DL_MATH notation box](./DL_MATH.md#notation-used-in-this-repo): $\eta$ learning rate, $\beta$ momentum, $p$ dropout *drop* probability, $\epsilon$ small constant.
- **Math** uses GitHub-rendered `$...$` and `$$...$$` only.
- **Diagrams** are Mermaid; yellow diamonds are decisions, dotted arrows point to where to practise.
- **Numbering:** cheat sheet §1–28, math §1–20, diagrams 1–52, must-know 1–50, interview questions A/B/C/D. Links use these numbers, so they are stable; new material is appended, not renumbered.
- **Code pointers** always name the file (for example `14_loss_landscape_and_momentum.py`), and each script's docstring links back to the doc section it supports.

---

Contributing or checking the repo? See [CONTRIBUTING](../CONTRIBUTING.md). The doc checks (links, anchors, Mermaid, math) and a CI workflow are in [`tools/`](../tools/).

---

<!-- footnav -->
**[← Back to README](../README.md)** · [Roadmap](../ROADMAP.md) · Start with: [Must-know concepts](./MUST_KNOW_CONCEPTS.md) →
<!-- /footnav -->
