# Krish Naik Bootcamp Materials (ML + Deep Learning)

This folder organizes and extracts key materials from Krish Naik's bootcamp + Codebasics Deep Learning Takeaways + Exercise Solutions + foundational DL concepts, sourced from:
- **Deep Learning**: [Nrish_Karik_SataDience/DL](https://github.com/yash9614/Nrish_Karik_SataDience/tree/main/DL)
- **Machine Learning**: [Nrish_Karik_SataDience/ML](https://github.com/yash9614/Nrish_Karik_SataDience/tree/main/ML)
- **Codebasics Takeaways**: `DL_Takeaways_CH7.pdf` – `CH13.pdf`, now in the [Course assets release](https://github.com/yash9614/lear_deepintodl/releases/tag/assets-v1): [CH7](https://github.com/yash9614/lear_deepintodl/releases/download/assets-v1/DL_Takeaways_CH7.pdf), [CH8](https://github.com/yash9614/lear_deepintodl/releases/download/assets-v1/DL_Takeaways_CH8.pdf), [CH9](https://github.com/yash9614/lear_deepintodl/releases/download/assets-v1/DL_Takeaways_CH9.pdf), [CH10](https://github.com/yash9614/lear_deepintodl/releases/download/assets-v1/DL_Takeaways_CH10.pdf), [CH11](https://github.com/yash9614/lear_deepintodl/releases/download/assets-v1/DL_Takeaways_CH11.pdf), [CH12](https://github.com/yash9614/lear_deepintodl/releases/download/assets-v1/DL_Takeaways_CH12.pdf), [CH13](https://github.com/yash9614/lear_deepintodl/releases/download/assets-v1/DL_Takeaways_CH13.pdf)
- **Exercise Solutions**: PyTorch, CNN, Regularization, Hyperparameter Tuning, Transformers notebooks
- **Fundamentals**: High-level synthesis and expanded concepts from *Fundamentals of Deep Learning* (Buduma et al.)

### 🚀 Start Here
**New to Deep Learning?** Follow the structured path in **[DL_LEARNING_ROADMAP.md](./DL_LEARNING_ROADMAP.md)** — it sequences concepts, notes, and practice notebooks for a beginner who already knows ML.

### Key Documents
| File | Purpose |
|------|---------|
| **[../docs/DL_CONCEPTS_CHEATSHEET.md](../docs/DL_CONCEPTS_CHEATSHEET.md)** | Formula-first concept cheat sheet with gotchas and notebook pointers |
| **[../ROADMAP.md](../ROADMAP.md)** | 11-phase roadmap (prerequisites → deployment/MLOps → capstone) with checklists, mini-projects and time estimates |
| **[../docs/DL_MATH.md](../docs/DL_MATH.md)** | Math for DL: derivations of backprop, softmax + CE, Adam, normalization, conv arithmetic, LSTM, attention, VAE ELBO, GAN |
| **[../docs/MUST_KNOW_CONCEPTS.md](../docs/MUST_KNOW_CONCEPTS.md)** | 50 must-know concepts as a checklist |
| **[../docs/pdf_notes/fundamentals_of_dl/](../docs/pdf_notes/fundamentals_of_dl/README.md)** | Chapter-by-chapter notes on *Fundamentals of Deep Learning* (chapters 1-11), the book behind BOOK_CONCEPTS_EXPANDED.md |
| **[../docs/DL_DIAGRAMS.md](../docs/DL_DIAGRAMS.md)** | 52 Mermaid diagrams: training loop, backprop graph, CNN, ResNet block, LSTM, attention, multi-head attention, Transformer families, BERT, VAE, GAN, LoRA, RAG, KV cache, MLOps |
| **[../docs/RESOURCES.md](../docs/RESOURCES.md)** | Free books, courses, key papers and free compute |
| **[../docs/DL_INTERVIEW_QUESTIONS.md](../docs/DL_INTERVIEW_QUESTIONS.md)** | 243 answered questions: all 73 in INTERVIEW_QUESTIONS.md, 60 gap questions, 40 on math, coding, debugging and recent topics, 40 from the book and reference notebooks, 24 from a 2020 interview compilation, and 6 on diffusion, LoRA and tracking |
| **[../docs/GAP_ANALYSIS.md](../docs/GAP_ANALYSIS.md)** | Coverage matrix, bugs found in existing notebooks (now fixed), changelog, optional next topics |
| **[../concepts_code/](../concepts_code/README.md)** | 20 runnable PyTorch demos for concepts not covered in the course notebooks |
| **[../docs/REFERENCE_REPO_MAP.md](../docs/REFERENCE_REPO_MAP.md)** | Map of the reference repo's DL folder, Keras to PyTorch table |
| **DL_LEARNING_ROADMAP.md** | 🚀 Structured learning path with practice steps (recommended start) |
| **MUST_DO_PROJECTS.md** | Krish Naik-style project ideas with diagrams |
| **MOST_IMPORTANT_CONCEPTS.md** | 🔴 Highlighted must-master concepts |
| **INDUSTRY_PRACTICAL_PATTERNS.md** | Commonly used industry techniques and defaults |
| **TRANSFORMERS_IN_DEPTH.md** | Deep dive into attention, architecture, and variants |
| **FUNDAMENTALS_DL_SUMMARY.md** | High-level key takeaways from foundational DL book |
| **FOUNDATIONS_SUPPLEMENT.md** | Entropy/KL, backprop intuition, mini-batch theory, linear algebra reminders |
| **BOOK_CONCEPTS_EXPANDED.md** | Expanded concepts: optimizers, CNNs, autoencoders, sequence models |
| **GENERATIVE_AND_INTERPRETABILITY.md** | GANs, VAEs, score-based models, and interpretability methods |
| **REINFORCEMENT_LEARNING_SUMMARY.md** | Core RL concepts: MDPs, policy gradients, DQN, explore vs exploit |
| **NOTES.md** | Structured concept summaries, algorithms, learning path |
| **INTERVIEW_QUESTIONS.md** | Interview questions + industrial relevance (by topic) |
| **QUIZ.md** | 32 MCQs for quick self-review of core **Deep Learning** concepts |
| **ML_QUIZ.md** | 40 MCQs for quick self-review of core **Machine Learning** concepts |

---

## Deep Learning Topics
- PyTorch Neural Networks (CH7)
- Optimizers: Momentum, RMSProp, Adam, AdamW (CH8) — see expanded optimizer challenges in BOOK_CONCEPTS_EXPANDED.md
- Regularization: Dropout, L1/L2, BatchNorm, Early Stopping (CH9)
- Hyperparameter Tuning: Grid/Random Search, Optuna (CH10)
- CNNs: Kernels, Pooling, Hierarchical features, Transfer Learning (CH11) — residual networks and more in BOOK_CONCEPTS_EXPANDED.md
- Sequence Models: RNN types, Vanishing Gradients, LSTM, GRU (CH12)
- Transformers: Attention, Multi-head, Encoder-Decoder, BERT fine-tuning (CH13) — see **TRANSFORMERS_IN_DEPTH.md** for a deeper treatment
- Generative Models & Interpretability — see **GENERATIVE_AND_INTERPRETABILITY.md**
- Reinforcement Learning — see **REINFORCEMENT_LEARNING_SUMMARY.md**
- Industry practical patterns — see **INDUSTRY_PRACTICAL_PATTERNS.md**
- Foundations supplement — see **FOUNDATIONS_SUPPLEMENT.md**
- Must-do projects — see **MUST_DO_PROJECTS.md**
- Plus Krish materials: Simple RNN, LSTM/GRU, Attention, Transformers PDFs

### Practical DL Projects (Streamlit apps included)
| Project | App Path | What it does |
|---------|----------|--------------|
| Simple RNN IMDB | `simple_rnn_imdb/app.py` | Sentiment analysis |
| ANN Customer Churn | `ann_churn/app.py` | Churn probability prediction |
| LSTM Next Word | `lstm_next_word/app.py` | Next-word prediction (Hamlet) |

Model files (`.h5`, `.pkl`) and full notebooks are in the source `DL/` folder.

---

## Machine Learning Topics (from Krish)
- Linear / Multiple / Polynomial Regression + Ridge/Lasso/ElasticNet
- Logistic Regression
- KNN (Classifier & Regressor) + KD/Ball Tree
- Naive Bayes (and variants)
- SVM / SVC / SVR + Kernels
- Decision Trees, Random Forest, AdaBoost, Gradient Boosting, XGBoost
- Clustering: K-Means, Hierarchical, DBSCAN
- Anomaly Detection: Isolation Forest, LOF
- PCA
- Performance Metrics, Overfitting/Underfitting, Cross-Validation
- End-to-end project structure (`NETWORKsecurity`) + MLflow/Dagshub

Full notebooks, datasets, and PDFs are in the source `ML/` folder.

---

## How to Use
1. **Follow [DL_LEARNING_ROADMAP.md](./DL_LEARNING_ROADMAP.md)** — structured phases with reading + practice.
2. Use **MOST_IMPORTANT_CONCEPTS.md** as the concept reference for each phase.
3. Build projects from **[MUST_DO_PROJECTS.md](./MUST_DO_PROJECTS.md)** after the relevant phases.
4. Review **INDUSTRY_PRACTICAL_PATTERNS.md** for commonly used defaults and techniques.
5. For Transformers specifically, read **TRANSFORMERS_IN_DEPTH.md** after the high-level overview.
6. Review the other summary documents for deeper book-level takeaways as needed.
7. Practice with **INTERVIEW_QUESTIONS.md** (questions + industrial relevance).
8. Test yourself with **QUIZ.md** (32 Deep Learning MCQs) and **ML_QUIZ.md** (40 Machine Learning MCQs).
9. Study the takeaway PDFs in the repo root and the exercise notebooks for hands-on coding.
10. Run the included Streamlit apps after placing model files:
    ```bash
    pip install -r requirements.txt
    streamlit run app.py
    ```
11. Combine with existing exercises in this repo for a complete portfolio.

Last updated: 2026-11-30