# Transformers in Depth

Deep dive into the Transformer architecture, building on the high-level overview in `MOST_IMPORTANT_CONCEPTS.md` and `NOTES.md`.

**Goal**: Understand *why* Transformers work, the math of attention, architectural variants, and practical fine-tuning patterns.

---

## 1. Why Transformers?

RNNs (and LSTMs/GRUs) process sequences **sequentially**. This creates two problems:
- Hard to parallelize → slow training on long sequences.
- Long-range dependencies are difficult (even with gating) because information must flow through many time steps.

**Transformers** replace recurrence with **self-attention**, allowing every token to directly attend to every other token in a single step. Training becomes highly parallelizable.

Key paper: *Attention Is All You Need* (Vaswani et al., 2017).

---

## 2. Scaled Dot-Product Attention

Given queries $Q$, keys $K$, and values $V$ (all matrices of shape sequence_length × $d_k$):

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V
$$

- $QK^T$: similarity scores between every query and every key.
- Divide by $\sqrt{d_k}$: prevents large dot products from pushing softmax into regions with tiny gradients.
- Softmax: turns scores into a probability distribution over the sequence.
- Multiply by $V$: weighted sum of values → contextualized representation.

**Self-attention**: $Q$, $K$, and $V$ all come from the same input sequence (via learned linear projections).

---

## 3. Multi-Head Attention

Instead of one attention function, run $h$ heads in parallel with different learned projections, then concatenate and project again:

$$
\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h) W^O
$$

where $\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$.

**Why multi-head?** Different heads can focus on different relationships (syntax, coreference, long-range, etc.).

---

## 4. Positional Encoding

Attention is permutation-invariant by itself. To inject order, we add **positional encodings** to the input embeddings.

Original paper used fixed sinusoidal encodings:

$$
PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{model}}}\right), \quad
PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{model}}}\right)
$$

Modern models often use **learned positional embeddings** or relative positional encodings.

---

## 5. Encoder-Decoder Architecture

### Encoder
- Stack of identical layers.
- Each layer: Multi-Head Self-Attention → residual + LayerNorm → Feed-Forward Network → residual + LayerNorm.
- Produces a contextualized representation of the entire input sequence.

### Decoder
- Also a stack of layers.
- Extra **masked** multi-head self-attention (cannot look at future tokens).
- Then **cross-attention** over the encoder outputs.
- Then feed-forward network.
- Used for autoregressive generation (e.g., translation, text generation).

**Residual connections + LayerNorm** are critical for training deep stacks.

---

## 6. Major Architectural Variants

| Model | Type | Pre-training Objective | Strengths | Typical Use |
|-------|------|------------------------|-----------|-------------|
| **BERT** | Encoder-only | Masked Language Modeling (MLM) + NSP | Bidirectional context | Classification, NER, sentence embeddings |
| **GPT** | Decoder-only | Causal Language Modeling (CLM) | Strong generation | Text generation, chat, code |
| **T5 / BART** | Encoder-Decoder | Span corruption / denoising | Flexible text-to-text | Summarization, translation, Q&A |
| **ViT** | Encoder-only | Image patches as tokens | Scales well with data | Image classification, vision tasks |
| **Llama / Mistral / etc.** | Decoder-only | Next-token prediction | Efficient inference | Open-source LLMs |

**Encoder-only** (BERT-style) is excellent for understanding tasks.  
**Decoder-only** (GPT-style) dominates modern generative AI.  
**Encoder-decoder** still strong for many sequence-to-sequence tasks.

---

## 7. Practical Fine-tuning Patterns (PyTorch / Hugging Face)

From the clean solution notebook in `Transformers_Exercise/`:

```python
from transformers import BertForSequenceClassification, AutoTokenizer, AdamW

tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")
model = BertForSequenceClassification.from_pretrained("bert-base-cased", num_labels=2)

# Typical fine-tuning hyperparameters
optimizer = AdamW(model.parameters(), lr=1e-5)  # low LR is important
loss_fn = nn.CrossEntropyLoss()
```

**Best practices**:
- Learning rate: $1 \times 10^{-5}$ to $5 \times 10^{-5}$.
- Use `AdamW` (decoupled weight decay).
- Gradient clipping is often helpful.
- Warmup + linear decay learning rate schedule.
- For longer sequences, consider techniques like gradient checkpointing or efficient attention variants (FlashAttention, etc.).

---

## 8. Common Extensions & Modern Developments

- **FlashAttention**: IO-aware exact attention that is much faster and more memory-efficient.
- **RoPE (Rotary Positional Embeddings)**: Relative positional encoding used in many modern LLMs.
- **Mixture of Experts (MoE)**: Sparse activation for scaling model size efficiently.
- **LoRA / QLoRA**: Parameter-efficient fine-tuning (freeze most weights, train low-rank adapters).
- **KV Cache**: Critical for efficient autoregressive inference.

---

## 9. Interview-Level Insights

- **Why does attention scale as $O(n^2)$?** Because every token attends to every other token. This is the main practical limitation for very long sequences.
- **Why LayerNorm instead of BatchNorm in Transformers?** BatchNorm depends on batch statistics; LayerNorm normalizes across the feature dimension and works better with variable sequence lengths and small batches.
- **Causal vs Bidirectional**: GPT-style models cannot see future tokens during training (causal mask). BERT can see the whole sequence (masked language modeling).
- **Why residual connections?** They allow gradients to flow more easily through deep stacks of layers.

---

## 10. Relation to Existing Materials

- High-level overview: see section in `MOST_IMPORTANT_CONCEPTS.md` and `NOTES.md`.
- Hands-on fine-tuning: `Transformers_Exercise/Transformers_Solutions_Clean.ipynb`.
- Interview questions: section 7 in `INTERVIEW_QUESTIONS.md`.

This document is meant to go one level deeper into the architecture and math.

Last updated: 2026-11-30

**See also (added 2026-12-14):** [cheat sheet §10-11](../docs/DL_CONCEPTS_CHEATSHEET.md#10-seq2seq-and-attention) · [DL_MATH §11-12](../docs/DL_MATH.md#11-scaled-dot-product-attention) · diagrams [12](../docs/DL_DIAGRAMS.md#12-encoder-decoder-with-attention), [13](../docs/DL_DIAGRAMS.md#13-transformer-encoder-block), [27-29](../docs/DL_DIAGRAMS.md#27-attention-qkv-flow) · from-scratch code [08_transformer_from_scratch.py](../concepts_code/08_transformer_from_scratch.py).
