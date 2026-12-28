# 09. Models for sequence analysis

<!-- nav -->
**[← Back to README](../../../README.md)** · [Book notes index](./README.md) · [Docs map](../../README.md) · ← Prev: [Ch. 08](./08_embeddings_and_representation_learning.md) · Next: [Ch. 10](./10_generative_models.md) →
<!-- /nav -->

> **Source:** *Fundamentals of Deep Learning*, 2nd ed. (Nithin Buduma, Nikhil Buduma, Joe Papa; O'Reilly, 2022), chapter 9. These are paraphrased study notes with added formulas, code pointers and exam angles, not a reproduction of the book. Index: [README](./README.md).

**Repo sections:** [Cheat sheet §9–11, §26](../../DL_CONCEPTS_CHEATSHEET.md#9-embeddings-and-sequence-models-rnn-lstm-gru) · [DL_MATH §10–12](../../DL_MATH.md#10-rnn-and-lstm-equations) · [Diagrams 11, 12, 13, 27, 37, 39](../../DL_DIAGRAMS.md#39-beam-search-expand-and-prune) · [Must-know #28–31](../../MUST_KNOW_CONCEPTS.md#architectures-2332) · code: [06](../../../concepts_code/06_rnn_lstm_gru_pytorch.py), [07](../../../concepts_code/07_seq2seq_attention.py), [08](../../../concepts_code/08_transformer_from_scratch.py) · notebooks: `Transformers_Exercise/`, `colab_solutions/`

## Variable-length inputs and the n-gram trick

Feed-forward nets need a fixed input size. A **neural n-gram** (fixed context window) handles local tasks: for **part-of-speech tagging** the tag of word $i$ depends mostly on a short window $w_{i-n+1..i}$, so slide a window along the text, embed each word, and classify. Long-range dependencies are not needed here, so no state is needed. Pitfalls: a window cannot see far context, and words need embeddings first ([chapter 8](./08_embeddings_and_representation_learning.md)).

## Dependency parsing, SyntaxNet, beam search

- A **dependency parse** is a tree of word relations; it can be **linearized** into a sequence of actions (shift, left-arc, right-arc), turning parsing into seq2seq.
- Greedy decoding makes each step depend on previous (possibly wrong) steps; the classic **garden-path** sentence "The complex houses married and single soldiers and their families" shows how an early mistake cannot be undone.
- **Beam search** keeps the best $b$ partial hypotheses. Each step: **expand** every hypothesis with all $A$ actions ($bA$ candidates), then **prune** to the $b$ most probable ([Diagram 39](../../DL_DIAGRAMS.md#39-beam-search-expand-and-prune)). It can recover from a locally attractive but globally worse choice.
- **Global normalization** (Andor et al. 2016): a locally normalized net applies softmax at each step (an incorrect early step still looks "normalized"); a globally normalized net scores whole sequences of actions and normalizes over complete sequences, which avoids **label bias** and trains the beam search objective directly.

## Stateful models and the vanishing gradient

- RNN: $h^t=f(w_{in}\,i^t+w_{rec}\,h^{t-1})$. In principle RNNs can represent any sequence function (Siegelmann); in practice gradient descent fails to learn long dependencies.
- **Why:** for a one-neuron RNN, $\big|\partial h^t/\partial i^{t-k}\big|\le|w_{rec}|^{k-1}\,|w_{in}|$, because $f'\le1$ for tanh/sigmoid/ReLU. With small initial weights this shrinks exponentially in $k$ (vanishing); with large weights it can explode. ([DL_MATH §10](../../DL_MATH.md#10-rnn-and-lstm-equations).)

## LSTM

A memory cell $c_t$ is modified by three gates (all sigmoids approximating 0/1 masks), the book's names in brackets:
**keep gate** (forget): how much of the old memory to retain; **write gate** (input): what new information, computed by a tanh layer, to add and how much; **output gate**: which part of the cell to expose as the output. Because the cell is updated additively, gradients can flow across many steps. PyTorch: `nn.LSTM`, `nn.GRU`, `nn.RNN` (sentiment analysis on movie reviews in the chapter, embedding → LSTM → linear).

## seq2seq with RNNs and attention

- **Encoder-decoder:** the encoder LSTM consumes the input and its final state is the "thought vector"; the decoder starts from it and emits tokens one by one, feeding its previous output back in, until it emits EOS.
- **Bottleneck problem:** one fixed vector must hold the whole sentence. **Attention** (Bahdanau et al. 2015) lets the decoder look at all encoder states: score each encoder output against the decoder state, softmax into weights, and use the weighted sum (context vector). The weights can be plotted to see which input words each output word attends to. ([Diagram 12](../../DL_DIAGRAMS.md#12-encoder-decoder-with-attention).)

## Self-attention and Transformers

- **Scaled dot-product attention:** score by dot product (it grows as the angle between vectors shrinks) and divide by $\sqrt{d_k}$. Derivation in the book: with i.i.d. zero-mean, unit-variance entries, $\mathbb E[s^\top h]=0$ and $\mathrm{Var}(s^\top h)=k$, so scores grow with dimension, push softmax to saturation and starve gradients; scaling restores unit variance ([DL_MATH §11](../../DL_MATH.md#11-scaled-dot-product-attention)).
- **Self-attention** applies attention within one sequence (queries, keys and values all come from the same tokens), so every token can relate to every other token in one step. Transformers (Vaswani et al. 2017) stack self-attention with positional encodings and have largely **replaced LSTMs** for seq2seq quality.

## Diagram: scaled dot-product self-attention

```mermaid
flowchart LR
    T["Token embeddings<br/>+ positions"] --> Q["Queries Q"]
    T --> K["Keys K"]
    T --> V["Values V"]
    Q --> S["Scores<br/>QKᵀ / sqrt(dk)"]
    K --> S
    S --> MK{"Causal or padding<br/>mask?"}
    MK -- yes --> FILL["Set blocked scores<br/>to -inf"]
    MK -- no --> SM["Softmax<br/>over keys"]
    FILL --> SM
    SM --> W["Weighted sum<br/>of values"]
    V --> W
    W --> MH["Concatenate heads<br/>+ output projection"]
```

## Gotchas and interview angles

- *"Why does a Transformer need positional encoding but an RNN does not?"* Attention is permutation-equivariant; recurrence encodes order itself.
- *"Greedy vs beam search?"* Quality vs compute; wide beams can favour short or generic outputs (length normalization).
- *"Local vs global normalization?"* Label bias.
- *"Why scale by $\sqrt{d_k}$?"* Variance argument above.

---

<!-- footnav -->
**[← Back to README](../../../README.md)** · [Book notes index](./README.md) · [Docs map](../../README.md) · ← Prev: [Ch. 08](./08_embeddings_and_representation_learning.md) · Next: [Ch. 10](./10_generative_models.md) →
<!-- /footnav -->
