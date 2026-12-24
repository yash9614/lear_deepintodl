# StrataScratch Deep Learning & Transformer Conceptual Questions

> Industry-style questions on attention mechanisms, transfer learning, and practical fine-tuning.  
> Complements the roadmap, cheatsheets, and interview materials in this repository.

## Attention and Transformers

**1) Why do we scale the dot product by $\sqrt{d}$ in scaled dot-product attention?**

The dot product of two random vectors with unit variance has variance equal to the dimension $d$. Without scaling, the logits become large, the softmax saturates, and gradients vanish. Dividing by $\sqrt{d}$ keeps the variance of the attention logits roughly constant regardless of dimension.

**2) What is multi-head attention and why is it useful?**

Instead of a single attention function, the model computes multiple attention heads in parallel and concatenates their outputs. Different heads can specialize in different relationship types (syntactic, positional, semantic). This increases representational capacity efficiently.

**3) Explain the self-attention mechanism.**

Each token computes Query, Key, and Value projections. Attention weights are obtained via $\text{softmax}(QK^\top / \sqrt{d})$. The output is a weighted sum of the Values. This allows direct modeling of long-range dependencies without recurrence.

**4) What is the difference between encoder-only, decoder-only, and encoder-decoder architectures?**

Encoder-only models (BERT) are bidirectional and excel at classification and representation tasks. Decoder-only models (GPT) are causal and excel at generation. Encoder-decoder models (T5, BART) are suited to sequence-to-sequence tasks such as translation and summarization.

## Transfer Learning and Fine-Tuning

**5) What is the difference between transfer learning and fine-tuning?**

Transfer learning often freezes the pre-trained backbone and trains only a new head (feature extraction). Fine-tuning continues training some or all of the pre-trained weights on the target task. Fine-tuning usually yields better performance when sufficient target data and compute are available.

**6) Explain LoRA for LLM fine-tuning.**

Low-Rank Adaptation injects trainable low-rank matrices into the layers of a frozen model. Instead of updating the full weight matrix $W$, it learns an update $BA$ where the rank $r \ll d$. This dramatically reduces the number of trainable parameters, lowers memory usage, and makes task switching easy by swapping adapters.

**7) When would you freeze layers versus fine-tune the entire network?**

Freeze early layers when the target task is similar to the pre-training task and data is limited. Fine-tune more layers (or the entire network) when the domain shift is larger or you have ample target data. Parameter-efficient methods such as LoRA offer a practical middle ground for large models.
