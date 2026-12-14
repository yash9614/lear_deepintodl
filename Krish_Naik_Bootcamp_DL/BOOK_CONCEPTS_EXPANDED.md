# Expanded Concepts from Fundamentals of Deep Learning

Additional high-value concepts extracted and synthesized from *Fundamentals of Deep Learning* (Buduma et al., 2nd ed.).  
Complements `FUNDAMENTALS_DL_SUMMARY.md` and the existing Krish/Codebasics notes.

Focus: practical insights, optimizer details, CNNs, representations, and sequence models.

---

## 1. Optimization Challenges & Advanced Optimizers

### Challenges with Plain Gradient Descent
- **Local minima**: Deep networks have complex error surfaces. Many local minima are actually near-global (especially in overparameterized nets).
- **Flat regions**: Gradients become very small; progress stalls.
- **Ill-conditioned surfaces**: Hessian has large condition number → zig-zagging.
- **Model identifiability**: Multiple parameter settings can produce identical functions.

### Momentum
- Accumulates velocity in consistent directions.
- Helps traverse flat regions and damp oscillations.
- Update: $v \leftarrow \beta v - \eta \nabla L$, then $\theta \leftarrow \theta + v$.

### AdaGrad
- Accumulates historical squared gradients per parameter.
- Learning rate effectively decays for frequently updated parameters.
- Can become too conservative (learning rate → 0).

### RMSProp
- Uses exponentially weighted moving average of squared gradients instead of full history.
- More stable adaptive learning rates than AdaGrad.
- Foundation for Adam.

### Adam
- Combines momentum (first moment) + RMSProp (second moment).
- Bias correction for early steps.
- Default choice for most modern deep learning.

**Philosophy**: Start with Adam; fall back to SGD+Momentum for final fine-tuning if needed.

---

## 2. Convolutional Neural Networks — Deeper View

- **Filters / Feature maps**: Learned kernels detect local patterns (edges → textures → parts → objects).
- **Convolutional layer**: Weight sharing + local connectivity → far fewer parameters than fully connected layers on images.
- **Max Pooling**: Downsamples, provides limited translation invariance, reduces computation.
- **Why vanilla DNNs fail on images**: No inductive bias for spatial structure → explode in parameters and ignore locality.
- **Batch Normalization**: Normalizes activations within a mini-batch → higher learning rates, less sensitivity to initialization, mild regularization.
- **Group Normalization**: Alternative when batch size is very small (normalizes within groups of channels).
- **Residual connections (ResNet)**: Identity skip connections allow training of very deep networks by easing gradient flow.
- **Visualization**: Early layers learn edge detectors; deeper layers learn higher-level concepts.
- **Style transfer insight**: Content from one image + style statistics from another via intermediate feature maps.

---

## 3. Representation Learning & Autoencoders

- **Goal**: Learn useful lower-dimensional representations.
- **PCA**: Linear method; projects onto directions of maximum variance.
- **Autoencoder**: Encoder compresses input to bottleneck; decoder reconstructs. Trained with reconstruction loss.
- **Denoising autoencoders**: Corrupt input (e.g., noise) and force reconstruction of clean version → more robust features.
- **Sparsity**: Encourage sparse activations in the bottleneck (via penalty) for more interpretable codes.
- **Word2Vec / Skip-Gram**: Learn word embeddings by predicting context words. Context is often more informative than the word itself for representation learning.
- **When context matters more**: In language, surrounding words provide stronger signal than the isolated token for semantic embeddings.

---

## 4. Sequence Models — Additional Depth

- **Variable-length inputs**: RNNs naturally handle sequences of different lengths.
- **Neural N-grams**: Early approach using fixed context windows.
- **Vanishing gradients**: In plain RNNs, gradients shrink exponentially over time steps → long-range dependencies are hard.
- **LSTM**: Three gates (forget, input, output) control information flow and mitigate vanishing gradients.
- **Attention (before Transformers)**: Allows the model to focus on relevant parts of the input sequence when producing each output (used in early seq2seq translation models).
- **Beam search**: Decoding strategy that keeps top-k hypotheses instead of greedy next-token selection.
- **Stateful models**: RNNs maintain hidden state across time; useful for streaming or continuous sequences.

---

## 5. Practical Implementation Notes (from book)

- PyTorch `nn.Module` + `forward` is the standard way to define models.
- `state_dict` for saving/loading parameters.
- MNIST and CIFAR-10 are classic benchmarks for validating implementations.
- Residual blocks: typically two (or three) convolutions with a skip connection around them.
- Always monitor train vs. validation loss to detect overfitting early.

---

## 6. How This Complements Existing Materials

| Topic | Existing Coverage | This Expansion |
|-------|-------------------|----------------|
| Optimizers | Adam/AdamW, Momentum, RMSProp | Challenges of GD, AdaGrad, philosophy of selection |
| CNNs | Kernels, pooling, transfer learning | Residual networks, group norm, visualization, style transfer |
| Representations | Limited | Autoencoders, denoising, Word2Vec/Skip-Gram |
| Sequence | LSTM/GRU, Transformers overview | Neural n-grams, early attention, beam search, vanishing gradients deeper |

Use together with:
- `FUNDAMENTALS_DL_SUMMARY.md`
- `TRANSFORMERS_IN_DEPTH.md`
- `MOST_IMPORTANT_CONCEPTS.md`
- Exercise solution notebooks

Last updated: 2026-11-30

**See also (added 2026-12-14):** chapter-by-chapter notes on this book with math, diagrams, interview questions and runnable code: [docs/pdf_notes/fundamentals_of_dl/](../docs/pdf_notes/fundamentals_of_dl/README.md)
