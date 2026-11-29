# lear_deepintodl

Deep Learning learning repository with structured notes, practice notebooks, quizzes, and industry patterns.  
Built from Krish Naik bootcamp materials, Codebasics takeaways, exercise solutions, and foundational concepts.

---

## 🚀 Start Here

**New to Deep Learning (but know ML)?**  
Follow the structured roadmap:

👉 **[DL Learning Roadmap](Krish_Naik_Bootcamp_DL/DL_LEARNING_ROADMAP.md)**

It sequences concepts → notes → practice notebooks with checkpoints.

---

## Learning Roadmap Overview

```mermaid
flowchart TD
    A[Phase 0: Prerequisites] --> B[Phase 1: Neural Networks]
    B --> C[Phase 2: Training & Regularization]
    C --> D[Phase 3: CNNs & Transfer Learning]
    D --> E[Phase 4: Sequence Models]
    E --> F[Phase 5: Transformers]
    F --> G[Phase 6: Consolidation & Projects]
    
    style A fill:#e1f5fe
    style B fill:#fff3e0
    style C fill:#fff3e0
    style D fill:#e8f5e9
    style E fill:#e8f5e9
    style F fill:#f3e5f5
    style G fill:#fce4ec
```

| Phase | Focus | Key Practice |
|-------|-------|--------------|
| 0 | Prerequisites | ML fundamentals refresh |
| 1 | Neural Networks | [Neural Networks Clean Notebook](NeuralNetworks_PyTorch_Exercise/Neural_Networks_PyTorch_Solutions_Clean.ipynb) |
| 2 | Training & Regularization | [Training Algorithms](Model_Optimization_Training_Exercises/Training_Algorithms_Solutions_Clean.ipynb) · [Regularization](Model_Optimization_Regularization_Exercise/Regularization_Solutions_Clean.ipynb) |
| 3 | CNNs | [CNN Notebook](CNN_Exercise/CNNs_Solutions_Clean.ipynb) · [Transfer Learning](CNN_Exercise/Transfer_Learning_Solutions_Clean.ipynb) |
| 4 | Sequence Models | Streamlit apps in `Krish_Naik_Bootcamp_DL/` |
| 5 | Transformers | [Transformers Notebook](Transformers_Exercise/Transformers_Solutions_Clean.ipynb) |
| 6 | Consolidation | Quizzes + small project |

---

## Key Materials

### Core Learning Path
| Document | Description |
|----------|-------------|
| **[DL Learning Roadmap](Krish_Naik_Bootcamp_DL/DL_LEARNING_ROADMAP.md)** | Step-by-step path with practice |
| **[Most Important Concepts](Krish_Naik_Bootcamp_DL/MOST_IMPORTANT_CONCEPTS.md)** | Highlighted must-master ideas |
| **[Industry Practical Patterns](Krish_Naik_Bootcamp_DL/INDUSTRY_PRACTICAL_PATTERNS.md)** | Commonly used techniques & defaults |
| **[Interview Questions](Krish_Naik_Bootcamp_DL/INTERVIEW_QUESTIONS.md)** | Questions + industrial relevance |

### Deeper Notes
| Document | Description |
|----------|-------------|
| **[Transformers in Depth](Krish_Naik_Bootcamp_DL/TRANSFORMERS_IN_DEPTH.md)** | Attention math, architecture, variants |
| **[Fundamentals DL Summary](Krish_Naik_Bootcamp_DL/FUNDAMENTALS_DL_SUMMARY.md)** | High-level book takeaways |
| **[Expanded Concepts](Krish_Naik_Bootcamp_DL/BOOK_CONCEPTS_EXPANDED.md)** | Optimizers, CNNs, autoencoders |
| **[Generative & Interpretability](Krish_Naik_Bootcamp_DL/GENERATIVE_AND_INTERPRETABILITY.md)** | GANs, VAEs, interpretability |
| **[Reinforcement Learning](Krish_Naik_Bootcamp_DL/REINFORCEMENT_LEARNING_SUMMARY.md)** | MDPs, policy gradients, DQN |

### Quizzes
- **[Deep Learning Quiz](Krish_Naik_Bootcamp_DL/QUIZ.md)** — 32 MCQs
- **[Machine Learning Quiz](Krish_Naik_Bootcamp_DL/ML_QUIZ.md)** — 40 MCQs

---

## Practice Notebooks

```mermaid
graph LR
    A[Foundations] --> B[Neural Nets]
    B --> C[Optimizers]
    C --> D[Regularization]
    D --> E[CNNs]
    E --> F[Transfer Learning]
    F --> G[Transformers]
    
    style A fill:#bbdefb
    style G fill:#c8e6c9
```

| Topic | Clean Solution Notebook |
|-------|-------------------------|
| Neural Networks | [Neural_Networks_PyTorch_Solutions_Clean.ipynb](NeuralNetworks_PyTorch_Exercise/Neural_Networks_PyTorch_Solutions_Clean.ipynb) |
| Training Algorithms | [Training_Algorithms_Solutions_Clean.ipynb](Model_Optimization_Training_Exercises/Training_Algorithms_Solutions_Clean.ipynb) |
| Regularization | [Regularization_Solutions_Clean.ipynb](Model_Optimization_Regularization_Exercise/Regularization_Solutions_Clean.ipynb) |
| Hyperparameter Tuning | [Hyperparameter_Tuning_Solutions_Clean.ipynb](Model_Optimization_HyperparameterTuning_Exercise/Hyperparameter_Tuning_Solutions_Clean.ipynb) |
| CNNs | [CNNs_Solutions_Clean.ipynb](CNN_Exercise/CNNs_Solutions_Clean.ipynb) |
| Transfer Learning | [Transfer_Learning_Solutions_Clean.ipynb](CNN_Exercise/Transfer_Learning_Solutions_Clean.ipynb) |
| Transformers | [Transformers_Solutions_Clean.ipynb](Transformers_Exercise/Transformers_Solutions_Clean.ipynb) |

---

## Repository Structure

```
lear_deepintodl/
├── Krish_Naik_Bootcamp_DL/          # Notes, roadmap, quizzes, summaries
├── NeuralNetworks_PyTorch_Exercise/ # Phase 1 practice
├── Model_Optimization_*/            # Phase 2 practice
├── CNN_Exercise/                    # Phase 3 practice
├── Transformers_Exercise/           # Phase 5 practice
├── DL_Takeaways_CH*.pdf             # Codebasics takeaway PDFs
└── colab_solutions/                 # Additional solutions
```

---

## Quick Links

- **[Full Learning Roadmap](Krish_Naik_Bootcamp_DL/DL_LEARNING_ROADMAP.md)**
- **[Most Important Concepts](Krish_Naik_Bootcamp_DL/MOST_IMPORTANT_CONCEPTS.md)**
- **[Interview Questions](Krish_Naik_Bootcamp_DL/INTERVIEW_QUESTIONS.md)**
- **[Industry Patterns](Krish_Naik_Bootcamp_DL/INDUSTRY_PRACTICAL_PATTERNS.md)**

---

## How to Use

1. Open the **[Roadmap](Krish_Naik_Bootcamp_DL/DL_LEARNING_ROADMAP.md)** and follow the phases.
2. Read the suggested notes for each phase.
3. Run and modify the clean solution notebooks.
4. Answer the related interview questions.
5. Test yourself with the quizzes.
6. Build a small end-to-end project after Phase 5.

---

**Last updated**: 2026-11-30