# Deep Learning Learning Roadmap (Beginner → Practical)

Structured path for someone who knows ML basics and wants to become comfortable with Deep Learning through practice.  
Uses the materials already in this repository.

**How to use this roadmap**
- Follow the phases in order.
- For each phase: read → run/modify notebooks → answer interview questions.
- Spend more time practicing than reading.
- Goal: independently build, train, and debug basic models.

**Estimated time**: 4–8 weeks (1–2 hours/day)

---

## Progress Tracker

| Phase | Topic | Status | Date Completed |
|-------|-------|--------|----------------|
| 0 | Prerequisites | ⬜ | |
| 1 | Neural Networks | ⬜ | |
| 2 | Training & Regularization | ⬜ | |
| 3 | CNNs & Transfer Learning | ⬜ | |
| 4 | Sequence Models | ⬜ | |
| 5 | Transformers | ⬜ | |
| 6 | Consolidation | ⬜ | |

---

## Phase 0: Prerequisites Check (1–2 days)

**Goal**: Confirm ML foundations are solid.

### Check you are comfortable with
- Supervised learning (regression & classification)
- Train / validation / test splits
- Overfitting vs underfitting
- Basic metrics (accuracy, precision, recall, MSE, confusion matrix)
- Python, NumPy, Pandas

### Action
- Skim `NOTES.md` section 1 if anything feels rusty.
- Optional: complete `ML_QUIZ.md` as a quick self-check.

**Checkpoint**: You can explain bias-variance tradeoff and why we use a validation set.

---

## Phase 1: Neural Network Foundations (3–5 days)

**Goal**: Understand what a neural network is and how training works.

### Concepts to master
- Neuron, layers, feed-forward networks
- Activations: ReLU (hidden), Softmax (multi-class output)
- Loss functions: CrossEntropyLoss, BCEWithLogitsLoss
- Gradient descent & backpropagation (high-level intuition)
- Standard training loop in PyTorch

### Materials (in order)
1. `MOST_IMPORTANT_CONCEPTS.md` → sections 1 & 2
2. `FUNDAMENTALS_DL_SUMMARY.md` → sections 2 & 3
3. `NOTES.md` → Neural Networks in PyTorch section

### Practice
1. Open and run:  
   `NeuralNetworks_PyTorch_Exercise/Neural_Networks_PyTorch_Solutions_Clean.ipynb`
2. Experiments:
   - Change the number of hidden layers
   - Try a different learning rate (0.01 vs 0.001)
   - Replace ReLU with another activation and observe
3. Answer questions in `INTERVIEW_QUESTIONS.md` (section 1)

**Checkpoint**: Can you write a simple training loop from memory and explain why we use ReLU + CrossEntropy?

---

## Phase 2: Training, Optimizers & Regularization (4–6 days)

**Goal**: Train models properly and prevent overfitting.

### Concepts to master
- Optimizers: SGD, Momentum, Adam, AdamW
- Learning rate as the most sensitive hyperparameter
- Dropout, BatchNorm, Weight Decay, Early Stopping
- Reading train vs validation loss curves

### Materials
1. `MOST_IMPORTANT_CONCEPTS.md` → sections 2 & 3
2. `BOOK_CONCEPTS_EXPANDED.md` → section 1
3. `INDUSTRY_PRACTICAL_PATTERNS.md` → sections 1 & 2

### Practice
1. Run: `Model_Optimization_Training_Exercises/Training_Algorithms_Solutions_Clean.ipynb`
2. Run: `Model_Optimization_Regularization_Exercise/Regularization_Solutions_Clean.ipynb`
3. Experiments:
   - Remove Dropout and watch validation loss
   - Increase weight decay too much and observe divergence
   - Compare SGD vs Adam on the same model
4. Answer questions in `INTERVIEW_QUESTIONS.md` (sections 2 & 3)

**Checkpoint**: Can you diagnose overfitting from a loss curve and apply at least two regularization techniques?

---

## Phase 3: Convolutional Neural Networks (4–6 days)

**Goal**: Work confidently with image data.

### Concepts to master
- Convolutional layers, kernels, feature maps
- Pooling and spatial reduction
- Hierarchical features (edges → textures → objects)
- Transfer learning (freeze backbone, train head)
- Data augmentation

### Materials
1. `MOST_IMPORTANT_CONCEPTS.md` → section 4
2. `BOOK_CONCEPTS_EXPANDED.md` → section 2
3. `INDUSTRY_PRACTICAL_PATTERNS.md` → section 3

### Practice
1. Run: `CNN_Exercise/CNNs_Solutions_Clean.ipynb`
2. Run: `CNN_Exercise/Transfer_Learning_Solutions_Clean.ipynb`
3. Experiments:
   - Change number of filters
   - Add or remove data augmentation
   - Freeze vs unfreeze more layers in transfer learning
4. Answer questions in `INTERVIEW_QUESTIONS.md` (section 5)

**Checkpoint**: Can you explain why transfer learning works and build a simple CNN pipeline?

---

## Phase 4: Sequence Models (2–3 days)

**Goal**: Understand sequential data before Transformers.

### Concepts to master
- RNN limitations (vanishing gradients)
- LSTM gates and GRU
- When sequence models are still useful

### Materials
1. `MOST_IMPORTANT_CONCEPTS.md` → section 7
2. `BOOK_CONCEPTS_EXPANDED.md` → section 4
3. `NOTES.md` → Sequence Models section

### Practice
- Explore Streamlit apps: `simple_rnn_imdb/` and `lstm_next_word/`
- Answer questions in `INTERVIEW_QUESTIONS.md` (section 6)

**Checkpoint**: Can you explain why LSTMs help with vanishing gradients?

---

## Phase 5: Transformers (5–7 days)

**Goal**: Understand modern sequence modeling and fine-tuning.

### Concepts to master
- Self-attention (Query, Key, Value)
- Multi-head attention
- Positional encodings
- Encoder-only vs Decoder-only
- Fine-tuning a pre-trained model (BERT)

### Materials
1. `MOST_IMPORTANT_CONCEPTS.md` → section 5
2. `TRANSFORMERS_IN_DEPTH.md` (full document)
3. `NOTES.md` → Transformers section

### Practice
1. Run: `Transformers_Exercise/Transformers_Solutions_Clean.ipynb`
2. Experiments:
   - Change `max_length`
   - Try a slightly different learning rate
   - Observe how long fine-tuning takes
3. Answer questions in `INTERVIEW_QUESTIONS.md` (section 7)

**Checkpoint**: Can you explain self-attention and fine-tune a BERT model for classification?

---

## Phase 6: Consolidation & Next Steps (ongoing)

### Consolidation
1. Re-read `MOST_IMPORTANT_CONCEPTS.md` end-to-end
2. Complete `QUIZ.md` and `ML_QUIZ.md`
3. Review `INDUSTRY_PRACTICAL_PATTERNS.md` and note which techniques you have used

### Optional deeper topics
- Generative models: `GENERATIVE_AND_INTERPRETABILITY.md`
- Reinforcement Learning: `REINFORCEMENT_LEARNING_SUMMARY.md`
- Hyperparameter tuning notebook

### Project ideas (pick one)
- Image classifier with transfer learning + Streamlit app
- Text classifier with BERT fine-tuning
- Simple customer churn model with the techniques from Phase 1–2

---

## Recommended Weekly Rhythm

| Day | Activity |
|-----|----------|
| Day 1–2 | Read concepts for the current phase |
| Day 3–4 | Run and modify the practice notebooks |
| Day 5 | Answer interview questions + review mistakes |
| Weekend | Light review or small experiment |

---

## Success Criteria (You are ready when…)

- You can write a basic PyTorch training loop from memory
- You can diagnose overfitting from train/validation curves
- You have fine-tuned at least one pre-trained model (CNN or BERT)
- You can explain self-attention at a high level
- You have completed both quizzes with reasonable scores

---

## Key Files Quick Reference

| Priority | File | Purpose |
|----------|------|---------|
| 1 | `MOST_IMPORTANT_CONCEPTS.md` | Concept reference for every phase |
| 2 | `*_Solutions_Clean.ipynb` notebooks | Hands-on practice |
| 3 | `INTERVIEW_QUESTIONS.md` | Active recall |
| 4 | `INDUSTRY_PRACTICAL_PATTERNS.md` | What is actually used |
| 5 | Deeper notes | When you want more depth |

---

## Final Advice

- Modify the notebooks — don’t just run them.
- Always look at train vs validation metrics.
- Foundations in Phase 1–2 pay off heavily later.
- After Phase 5 you have the core practical skills for most junior DL / GenAI roles.

Last updated: 2026-11-30