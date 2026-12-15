# Industry Practical Patterns from Fundamentals of Deep Learning

Synthesized high-value, commonly used techniques highlighted throughout *Fundamentals of Deep Learning* (Buduma et al.).  
Focus on practices that appear repeatedly in production and research pipelines.

---

## 1. Training & Optimization Defaults

| Technique | Why It’s Common | Typical Setting |
|-----------|-----------------|-----------------|
| **Adam / AdamW** | Adaptive per-parameter learning rates + momentum; works well out of the box | `lr=1e-3` (from scratch), `1e-5`–`5e-5` (fine-tuning) |
| **Mini-batch training** | Balance of speed, stability, and generalization | Batch size 32–128 |
| **Learning rate** | Most sensitive hyperparameter | Start with Adam defaults; schedule or tune if needed |
| **Weight decay (L2)** | Prevents large weights; mild regularization | `1e-4` to `1e-5` |
| **Early stopping** | Stops when validation performance plateaus | Patience 5–10 epochs |

**Practical philosophy from the book**: Start with Adam; use validation set to detect overfitting early.

---

## 2. Regularization (Almost Always Used)

- **Dropout** (`p=0.2–0.5`): Forces redundant representations; standard in fully-connected and some convolutional layers.
- **Batch Normalization**: Stabilizes and accelerates training; allows higher learning rates. Extremely common in CNNs.
- **Data augmentation** (images): Random flips, crops, color jitter — one of the highest-ROI techniques for vision models.
- **Weight decay**: Built into most optimizers.

These are not optional in most production models.

---

## 3. Computer Vision Patterns

- **Convolutional layers + pooling** (or strided conv) instead of fully-connected on raw pixels.
- **Residual connections (ResNet-style)**: Standard for deeper networks; improves gradient flow.
- **Transfer learning / fine-tuning**:
  - Freeze early layers (generic features).
  - Replace and train the final classification head.
  - Use lower learning rate.
- **Normalization**: Dataset-level mean/std (e.g., ImageNet or task-specific).
- **Group Normalization**: Used when batch size is small.

**Industry reality**: Very few vision models are trained from scratch on small datasets.

---

## 4. Sequence & Language Patterns

- **LSTMs/GRUs** still appear in time-series and some production systems, but Transformers dominate new NLP work.
- **Attention mechanisms** (and full Transformers) for long-range dependencies.
- **Positional encodings** or relative position methods are required for order-aware models.
- Fine-tuning pre-trained models (BERT-style or GPT-style) is the default approach rather than training from scratch.

---

## 5. Representation & Generative Techniques

- **Autoencoders / denoising autoencoders**: Used for dimensionality reduction, anomaly detection, and pre-training.
- **Word2Vec-style embeddings**: Still foundational; modern systems often use contextual embeddings from Transformers instead.
- **GANs / VAEs**: Used for data augmentation, synthetic data generation, and creative applications (less common than discriminative models in most enterprise settings).

---

## 6. Evaluation & Debugging Habits

- Always split into **train / validation / test**.
- Monitor **both** training and validation loss curves.
- Use **confusion matrix**, precision/recall, or domain-specific metrics rather than accuracy alone when classes are imbalanced.
- Save model checkpoints (`state_dict`) regularly.
- Visualize intermediate features or saliency maps when debugging vision models.

---

## 7. PyTorch Practical Patterns (from the book)

```python
# Typical training step
model.train()
optimizer.zero_grad()
outputs = model(inputs)
loss = criterion(outputs, labels)
loss.backward()
optimizer.step()

# Evaluation
model.eval()
with torch.no_grad():
    ...
```

- Move data and model to the same device.
- Use `DataLoader` with appropriate `num_workers` and pin memory when on GPU.
- `torchvision.transforms` for image preprocessing pipelines.

---

## 8. Quick Industry Checklist

- Prefer pre-trained models + fine-tuning over training from scratch.
- Use AdamW + low learning rate for Transformer fine-tuning.
- Always include regularization (Dropout, BatchNorm, weight decay, or data augmentation).
- Track validation metrics and use early stopping.
- Normalize inputs.
- For images: start with a ResNet-style backbone or transfer learning.
- For text: start with a pre-trained Transformer.

These patterns appear repeatedly across the book’s chapters on training, CNNs, sequence models, and generative modeling.

---

**Related documents**:
- `MOST_IMPORTANT_CONCEPTS.md`
- `BOOK_CONCEPTS_EXPANDED.md`
- Exercise solution notebooks (practical implementations)

Last updated: 2026-11-30

**See also (added 2026-12-14):** [cheat sheet §12, §21, §23, §24](../docs/DL_CONCEPTS_CHEATSHEET.md#23-saving-loading-and-deployment-basics) · [diagram 32 (MLOps pipeline)](../docs/DL_DIAGRAMS.md#32-deployment-and-mlops-pipeline) · [diagram 33 (debugging)](../docs/DL_DIAGRAMS.md#33-debugging-a-model-that-is-not-learning) · [13_save_load_and_deploy_basics.py](../concepts_code/13_save_load_and_deploy_basics.py).
