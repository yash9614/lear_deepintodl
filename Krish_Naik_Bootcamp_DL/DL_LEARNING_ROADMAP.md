# Deep Learning Learning Roadmap (Beginner → Practical)

Structured path for someone who knows ML basics and wants to become comfortable with Deep Learning through practice.  
Uses the materials already in this repository.

**How to use this roadmap**
- Follow the phases in order.
- For each phase: read the suggested notes → implement / run the exercises → answer the related interview questions.
- Spend more time on the practice notebooks than on passive reading.
- Goal: be able to build, train, and debug basic models independently.

Estimated time: 4–8 weeks depending on pace (1–2 hours/day).

---

## Phase 0: Prerequisites Check (1–2 days)

You already know ML. Confirm you are comfortable with:
- Supervised learning (regression & classification)
- Train/validation/test splits
- Overfitting vs underfitting
- Basic metrics (accuracy, precision, recall, MSE)
- Python + NumPy + Pandas

**Action**: Skim `NOTES.md` section 1 (Machine Learning Fundamentals) if anything feels rusty.

---

## Phase 1: Neural Network Foundations (Week 1)

**Goal**: Understand what a neural network is and how it is trained.

### Concepts to master
- Neuron, layers, feed-forward networks
- Activations (ReLU, Sigmoid, Softmax)
- Loss functions (CrossEntropy, BCE)
- Gradient descent & backpropagation (high-level)
- Train / validation / test splits

### Materials
1. Read: `MOST_IMPORTANT_CONCEPTS.md` → sections 1 & 2
2. Read: `FUNDAMENTALS_DL_SUMMARY.md` → sections 2 & 3
3. Read: `NOTES.md` → Neural Networks in PyTorch section

### Practice
- Open and run: `NeuralNetworks_PyTorch_Exercise/Neural_Networks_PyTorch_Solutions_Clean.ipynb`
- Modify: change number of layers, learning rate, or activation and observe the effect.
- Answer related questions in `INTERVIEW_QUESTIONS.md` (section 1).

**Checkpoint**: Can you explain why we use ReLU and CrossEntropyLoss, and write a simple training loop?

---

## Phase 2: Training, Optimizers & Regularization (Week 1–2)

**Goal**: Train models properly and prevent overfitting.

### Concepts to master
- Optimizers: SGD, Momentum, Adam, AdamW
- Learning rate sensitivity
- Dropout, BatchNorm, Weight Decay, Early Stopping
- Monitoring train vs validation loss

### Materials
1. Read: `MOST_IMPORTANT_CONCEPTS.md` → sections 2 & 3
2. Read: `BOOK_CONCEPTS_EXPANDED.md` → section 1 (Optimization)
3. Read: `INDUSTRY_PRACTICAL_PATTERNS.md` → sections 1 & 2

### Practice
- Run: `Model_Optimization_Training_Exercises/Training_Algorithms_Solutions_Clean.ipynb`
- Run: `Model_Optimization_Regularization_Exercise/Regularization_Solutions_Clean.ipynb`
- Experiment: remove Dropout or increase weight decay and observe overfitting.
- Answer questions in `INTERVIEW_QUESTIONS.md` (sections 2 & 3).

**Checkpoint**: Can you diagnose overfitting from a loss curve and apply at least two regularization techniques?

---

## Phase 3: Convolutional Neural Networks (Week 2–3)

**Goal**: Work with image data.

### Concepts to master
- Convolutional layers, kernels, feature maps
- Pooling
- Hierarchical features
- Transfer learning (freeze backbone, train head)
- Data augmentation

### Materials
1. Read: `MOST_IMPORTANT_CONCEPTS.md` → section 4
2. Read: `BOOK_CONCEPTS_EXPANDED.md` → section 2 (CNNs)
3. Read: `INDUSTRY_PRACTICAL_PATTERNS.md` → section 3

### Practice
- Run: `CNN_Exercise/CNNs_Solutions_Clean.ipynb` (FashionMNIST)
- Run: `CNN_Exercise/Transfer_Learning_Solutions_Clean.ipynb`
- Modify: change the number of filters or add more augmentation.
- Answer questions in `INTERVIEW_QUESTIONS.md` (section 5).

**Checkpoint**: Can you explain why we use transfer learning and build a simple CNN pipeline?

---

## Phase 4: Sequence Models (Week 3–4)

**Goal**: Handle sequential data before moving to Transformers.

### Concepts to master
- RNN limitations (vanishing gradients)
- LSTM gates & GRU
- When sequence models are still useful

### Materials
1. Read: `MOST_IMPORTANT_CONCEPTS.md` → section 7
2. Read: `BOOK_CONCEPTS_EXPANDED.md` → section 4
3. Read: `NOTES.md` → Sequence Models section

### Practice
- Explore the Streamlit apps: `simple_rnn_imdb/` and `lstm_next_word/`
- Answer questions in `INTERVIEW_QUESTIONS.md` (section 6).

**Checkpoint**: Can you explain why LSTMs help with vanishing gradients?

---

## Phase 5: Transformers (Week 4–5)

**Goal**: Understand modern sequence modeling.

### Concepts to master
- Self-attention (Q, K, V)
- Multi-head attention
- Positional encodings
- Encoder-only vs Decoder-only
- Fine-tuning BERT

### Materials
1. Read: `MOST_IMPORTANT_CONCEPTS.md` → section 5
2. Read: `TRANSFORMERS_IN_DEPTH.md` (full document)
3. Read: `NOTES.md` → Transformers section

### Practice
- Run: `Transformers_Exercise/Transformers_Solutions_Clean.ipynb`
- Modify: change max_length or learning rate and observe.
- Answer questions in `INTERVIEW_QUESTIONS.md` (section 7).

**Checkpoint**: Can you explain self-attention and fine-tune a BERT model for classification?

---

## Phase 6: Broader Topics & Consolidation (Week 5–6+)

### Optional deeper topics
- Generative models: `GENERATIVE_AND_INTERPRETABILITY.md`
- Reinforcement Learning: `REINFORCEMENT_LEARNING_SUMMARY.md`
- Hyperparameter tuning: `Model_Optimization_HyperparameterTuning_Exercise/`

### Consolidation practice
1. Re-read `MOST_IMPORTANT_CONCEPTS.md` end-to-end.
2. Complete both quizzes: `QUIZ.md` and `ML_QUIZ.md`.
3. Review `INDUSTRY_PRACTICAL_PATTERNS.md` and note which techniques you have now used.
4. Pick one small project idea and implement it end-to-end (e.g., simple image classifier with transfer learning or text classifier with BERT).

---

## Recommended Weekly Rhythm

| Day | Activity |
|-----|----------|
| Day 1–2 | Read concepts for the phase |
| Day 3–4 | Run and modify the practice notebooks |
| Day 5 | Answer interview questions + review mistakes |
| Weekend | Light review or small experiment |

---

## Key Files Quick Reference

| Priority | File | Purpose |
|----------|------|---------|
| 1 | `MOST_IMPORTANT_CONCEPTS.md` | Start here every phase |
| 2 | Practice notebooks (`*_Solutions_Clean.ipynb`) | Hands-on work |
| 3 | `INTERVIEW_QUESTIONS.md` | Active recall |
| 4 | `INDUSTRY_PRACTICAL_PATTERNS.md` | What is actually used |
| 5 | Deeper notes (`TRANSFORMERS_IN_DEPTH.md`, etc.) | When you want more depth |

---

## Final Advice

- Prefer modifying existing notebooks over only reading them.
- Always plot or print train vs validation metrics.
- It is normal to feel slow in the first two phases — foundations pay off later.
- Once you finish Phase 5, you have the core practical DL skills needed for most junior roles and further specialization (GenAI, vision, etc.).

Last updated: 2026-11-30