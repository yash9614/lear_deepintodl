# Most Important Deep Learning Concepts (Highlighted)

Synthesized from:
- Krish Naik bootcamp materials
- Codebasics exercises & takeaways
- *Fundamentals of Deep Learning* (Buduma et al.)

**Start here** for the highest-value concepts.

---

## Must-Do Notebooks (Priority Order)

| Priority | Notebook | Core Skill | Suggested Experiment |
|----------|----------|------------|----------------------|
| 1 | `NeuralNetworks_PyTorch_Exercise/Neural_Networks_PyTorch_Solutions_Clean.ipynb` | Training loop, loss, activations | Change layers or LR |
| 2 | `Model_Optimization_Training_Exercises/Training_Algorithms_Solutions_Clean.ipynb` | Optimizer behavior | Compare SGD vs Adam |
| 3 | `Model_Optimization_Regularization_Exercise/Regularization_Solutions_Clean.ipynb` | Dropout & weight decay | Remove Dropout and watch val loss |
| 4 | `CNN_Exercise/CNNs_Solutions_Clean.ipynb` | CNN blocks + augmentation | Add/remove augmentation |
| 5 | `CNN_Exercise/Transfer_Learning_Solutions_Clean.ipynb` | Freeze backbone, train head | Unfreeze more layers |
| 6 | `Transformers_Exercise/Transformers_Solutions_Clean.ipynb` | BERT fine-tuning | Change max_length or LR |
| 7 | `Model_Optimization_HyperparameterTuning_Exercise/Hyperparameter_Tuning_Solutions_Clean.ipynb` | Optuna / search | Tune one extra hyperparameter |

**How to use**: Run once as-is, then modify one thing and re-run. Focus on understanding the effect.

---

## 🔴 Critical Concepts (Must Master)

### 1. PyTorch Fundamentals
- `nn.Module` + `forward()`
- `nn.Sequential` for quick stacking
- DataLoader + custom Dataset
- Device handling
- Preferred losses: `CrossEntropyLoss`, `BCEWithLogitsLoss`

### 2. Optimizers & Training Loop
- Adam (default), AdamW (Transformers), SGD+Momentum
- Mini-batch gradient descent
- Always `optimizer.zero_grad()` before `loss.backward()`
- Book insight: plain GD struggles with flat regions and ill-conditioned surfaces → adaptive optimizers help

### 3. Regularization
- Dropout (p=0.2–0.5)
- BatchNorm
- Weight decay
- Early stopping
- Data augmentation (highest ROI for vision)

### 4. CNNs
- Conv → ReLU → Pool blocks
- Hierarchical features
- Residual connections for depth
- Transfer learning (freeze + replace head)
- Book insight: fully-connected nets ignore spatial structure → explode in parameters

### 5. Transformers & Fine-tuning
- Self-attention (Q, K, V), multi-head
- Positional encodings
- Encoder-only vs Decoder-only
- Fine-tuning recipe: low LR + AdamW
- Book insight: evolution from Bahdanau attention to scaled dot-product

### 6. Sequence Models
- Vanishing gradients
- LSTM (3 gates), GRU (2 gates)
- Still relevant for time-series

### 7. Additional High-Value Concepts (Book)
- Autoencoders & denoising autoencoders
- Word2Vec / Skip-Gram (context > isolated token)
- Discriminative vs generative models
- GANs and VAEs
- Interpretability (saliency, permutation importance)
- RL basics (MDP, explore/exploit, DQN, experience replay)

---

## 🟡 High-Value Practical Tips

- Use `model.train()` / `model.eval()` and `torch.no_grad()` correctly.
- Always monitor train **and** validation loss.
- Prefer fine-tuning over training from scratch.
- Normalize inputs.
- In transfer learning, pass only the new head to the optimizer.
- Data augmentation is often more effective than complex architecture changes.
- Aggressive weight decay can cause divergence.

---

## 🟢 Interview Quick Hits

- Why Adam? Adaptive rates + momentum.
- Why Dropout? Prevents co-adaptation.
- Why BatchNorm? Stabilizes training.
- Why Transformers? Parallel + long-range.
- Why freeze in transfer learning? Preserve useful features.
- Healthy curve: both losses decrease; validation does not rise while train falls.

---

## Related Documents

- Roadmap: `DL_LEARNING_ROADMAP.md`
- Industry patterns: `INDUSTRY_PRACTICAL_PATTERNS.md`
- Transformers: `TRANSFORMERS_IN_DEPTH.md`
- Book notes: `BOOK_CONCEPTS_EXPANDED.md`, `GENERATIVE_AND_INTERPRETABILITY.md`, `REINFORCEMENT_LEARNING_SUMMARY.md`
- Interview questions: `INTERVIEW_QUESTIONS.md`

Last updated: 2026-11-30