# Reference Repo Map: Nrish_Karik_SataDience

<!-- nav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · ← Prev: [Gap analysis](./GAP_ANALYSIS.md) · Next: [Reference course worked examples](./REFERENCE_COURSE_WORKED_EXAMPLES.md) →
<!-- /nav -->

This repository's Krish Naik material is sourced from the companion repo [yash9614/Nrish_Karik_SataDience](https://github.com/yash9614/Nrish_Karik_SataDience), specifically its [`DL/`](https://github.com/yash9614/Nrish_Karik_SataDience/tree/main/DL) folder. This page maps what lives there to the concepts and files here, and lists notes worth knowing before you rerun anything.

**Why two repos?** The reference repo holds the original working files (notebooks, datasets, trained `.h5` models, pickles, PDF slides). This repo holds the structured study layer: roadmap, concept notes, quizzes, diagrams, and PyTorch practice notebooks. Large binaries (`*.h5`, `*.pkl`) are ignored here by `.gitignore`, so the Streamlit apps need those files copied over from the reference repo.

## What the reference `DL/` folder contains

| Reference path | What it is | Key concepts | Related here |
|---|---|---|---|
| `DL/annclassification/experiments.ipynb` | Churn classification with a Keras ANN on `Churn_Modelling.csv` | Encoding, scaling, Dense 64-32-1 (ReLU, ReLU, sigmoid), Adam, binary cross-entropy, EarlyStopping, TensorBoard | [Concepts 1-6, 12](./DL_CONCEPTS_CHEATSHEET.md), [ann_churn app](../Krish_Naik_Bootcamp_DL/ann_churn) |
| `DL/annclassification/hyperparametertuningann.ipynb` | Grid search over neurons, layers, epochs | Hyperparameter tuning with `GridSearchCV` and a Keras wrapper | [Concept 7](./DL_CONCEPTS_CHEATSHEET.md#7-hyperparameter-tuning) |
| `DL/annclassification/salaryregression.ipynb` | Same data, predict `EstimatedSalary` | Regression head (`Dense(1)`, no activation), MAE loss | [Concept 3](./DL_CONCEPTS_CHEATSHEET.md#3-loss-functions) |
| `DL/annclassification/prediction.ipynb`, `app.py` | Inference and Streamlit app | Reusing saved encoders and scaler, 0.5 threshold | [Diagram 15](./DL_DIAGRAMS.md#15-tabular-ann-deployment-flow) |
| `DL/simple_rnn_imdb/embedding.ipynb` | One-hot vs embedding on toy sentences | Vocabulary size, padding, Embedding layer | [Concept 9](./DL_CONCEPTS_CHEATSHEET.md#9-embeddings-and-sequence-models-rnn-lstm-gru) |
| `DL/simple_rnn_imdb/simplernn.ipynb` | IMDB sentiment with `Embedding(10000, 128)` then `SimpleRNN(128)` then `Dense(1, sigmoid)`, review length 500 | Sequence padding, EarlyStopping | [Diagram 9](./DL_DIAGRAMS.md#9-text-pipeline-for-rnnlstm-models), [simple_rnn_imdb app](../Krish_Naik_Bootcamp_DL/simple_rnn_imdb) |
| `DL/simple_rnn_imdb/prediction.ipynb`, `main.py` | Decode reviews, predict sentiment | IMDB index offset of 3, unknown token handling | [Concept 9 gotchas](./DL_CONCEPTS_CHEATSHEET.md#9-embeddings-and-sequence-models-rnn-lstm-gru) |
| `DL/LSTM RNN/experiemnts.ipynb` | Next-word prediction on Shakespeare's *Hamlet* (NLTK Gutenberg) | N-gram sequences, pre-padding, `Embedding(.,100)`, stacked recurrent layers, Dropout 0.2, softmax over the vocabulary, EarlyStopping | [Concept 9](./DL_CONCEPTS_CHEATSHEET.md#9-embeddings-and-sequence-models-rnn-lstm-gru), [lstm_next_word app](../Krish_Naik_Bootcamp_DL/lstm_next_word) |
| `DL/1-4+Deep+learnng.pdf`, `DL/3-4 backwardpropogation.pdf` | Slides: deep learning basics, backpropagation | Chain rule, gradient flow | [Concept 4](./DL_CONCEPTS_CHEATSHEET.md#4-forward-pass-backpropagation-gradient-descent) |
| `DL/1-2 Simple RNN.pdf`, `DL/5-Problems With RNN.pdf`, `DL/Bidirection+RNN.pdf` | Slides: RNN, its problems, bidirectional RNN | Vanishing gradients, bidirectional reading | [Concept 9](./DL_CONCEPTS_CHEATSHEET.md#9-embeddings-and-sequence-models-rnn-lstm-gru) |
| `DL/Complete+LSTM+And+GRU.pdf` | Slides: LSTM and GRU | Gates, cell state | [Diagram 11](./DL_DIAGRAMS.md#11-lstm-cell) |
| `DL/EncoderDecoderSeq2SEq.pdf`, `DL/Attention+Mechanism.pdf` | Slides: seq2seq and attention | Context vector, attention weights | [Concept 10](./DL_CONCEPTS_CHEATSHEET.md#10-seq2seq-and-attention), [Diagram 12](./DL_DIAGRAMS.md#12-encoder-decoder-with-attention) |
| `DL/best+final+transformers.pdf` | Slides: Transformers | Self-attention, multi-head, encoder-decoder | [Concept 11](./DL_CONCEPTS_CHEATSHEET.md#11-transformers-and-fine-tuning), [TRANSFORMERS_IN_DEPTH.md](../Krish_Naik_Bootcamp_DL/TRANSFORMERS_IN_DEPTH.md) |

The PDF slides are image-based. Their worked numerical examples (forward pass, BPTT, LSTM forget gate, self-attention on "The cat sat", positional encoding, LayerNorm, masks) are redone step by step in [Reference course worked examples](./REFERENCE_COURSE_WORKED_EXAMPLES.md), and exact model parameter counts, memory/leakage fixes, decoding strategies, Streamlit caching, and PyTorch equivalents for all seven notebooks are in [Reference notebooks deep dive](./REFERENCE_NOTEBOOKS_DEEP_DIVE.md), which also covers the deep-learning deck kept in the reference repo's Stats folder (5-8); the 1-4 deep-learning deck in Stats is byte-identical to the copy in DL. The reference repo also contains `ML/`, `Stats/`, `DSA-Python/`, `generative-ai-mastery/` and `full-stack-ai-with-python/`, which are outside this repo's deep-learning scope. The `ML/` topics are summarized in [Krish_Naik_Bootcamp_DL/README.md](../Krish_Naik_Bootcamp_DL/README.md#machine-learning-topics-from-krish).

## Two frameworks, one set of ideas

The reference repo uses **TensorFlow/Keras**. The practice notebooks in this repo use **PyTorch**. The concepts are identical; only the API changes.

| Idea | Keras (reference repo) | PyTorch (this repo) |
|---|---|---|
| Stack of layers | `Sequential([Dense(64, activation='relu'), ...])` | `nn.Sequential(nn.Linear(...), nn.ReLU(), ...)` |
| Input size | Inferred from `input_shape` | Written explicitly in the first `nn.Linear(in, out)` |
| Compile and train | `model.compile(...)`, `model.fit(...)` | Explicit loop: `zero_grad`, forward, `backward`, `step` |
| Binary loss | `binary_crossentropy` | `BCELoss` / `BCEWithLogitsLoss` |
| Multi-class loss | `categorical_crossentropy` / sparse variant | `CrossEntropyLoss` |
| Early stopping | `EarlyStopping(monitor='val_loss', patience=...)` | Write your own check on validation loss |
| Train/eval mode | Handled by `fit` / `predict` | `model.train()` / `model.eval()` + `torch.no_grad()` |
| Save model | `model.save('x.h5')` | `torch.save(model.state_dict(), 'x.pt')` |
| Embedding | `Embedding(vocab, dim)` | `nn.Embedding(vocab, dim)` |
| Recurrent layers | `SimpleRNN`, `LSTM`, `GRU` | `nn.RNN`, `nn.LSTM`, `nn.GRU` (default input shape is sequence-first unless `batch_first=True`) |

## Things worth knowing in the reference notebooks

These are observations from reading the notebooks, not criticisms. They are good discussion points when you study them.

1. **Early stopping uses the test split.** The ANN notebooks pass `(X_test, y_test)` as `validation_data` and also report on it, so the final score is slightly optimistic. A separate validation split (or `validation_split`) avoids this.
2. **Scaler discipline is right.** `StandardScaler` is fit on the training split and only applied to the test split. Keep doing this.
3. **LSTM notebook defines two models.** It defines an LSTM model and then a GRU model with the same variable name before the `fit` cell, so running top to bottom trains the GRU. The file is still saved as `next_word_lstm.h5`. To train the LSTM instead, run the LSTM definition cell last (or skip the GRU cell) before fitting.
4. **Simple RNN uses ReLU.** `SimpleRNN(128, activation='relu')` departs from the usual `tanh`. ReLU in a recurrent cell makes exploding activations more likely; a good experiment is to swap in `tanh` and compare.
5. **IMDB indices are offset.** Decoding and encoding both shift indices by 3 because 0, 1 and 2 are reserved for padding, start and unknown.
6. **Next-word accuracy is a hard metric.** With a vocabulary of thousands of words, softmax accuracy stays low even for a decent language model. Perplexity or top-k accuracy is more informative.
7. **`prediction.ipynb` naming.** The one-hot encoder is loaded into a variable called `label_encoder_geo`. It works (it is the `OneHotEncoder`), but the name is misleading.
8. **Tuning wrapper argument.** `hyperparametertuningann.ipynb` passes `build_fn=` to `KerasClassifier`; current scikeras expects `model=` and warns that `build_fn` will raise an error in a future release.
9. **Tuning re-saves the preprocessing pickles.** The tuning notebook overwrites `label_encoder_gender.pkl`, `onehot_encoder_geo.pkl` and `scaler.pkl` with encoders fitted on the full dataset, while the churn app expects the ones from `experiments.ipynb`.

## Running the Streamlit apps from this repo

The three apps in [Krish_Naik_Bootcamp_DL](../Krish_Naik_Bootcamp_DL/README.md) load saved artifacts by filename from their working directory:

| App | Files it loads |
|---|---|
| `ann_churn/app.py` | `model.h5`, `label_encoder_gender.pkl`, `onehot_encoder_geo.pkl`, `scaler.pkl` |
| `simple_rnn_imdb/app.py` | `simple_rnn_imdb.h5` |
| `lstm_next_word/app.py` | `next_word_lstm.h5`, `tokenizer.pickle` |

Copy the matching files from the reference repo's `DL/` subfolders into the app folder, install the pinned requirements, and run it:

```bash
cd Krish_Naik_Bootcamp_DL/ann_churn
pip install -r requirements.txt   # pins tensorflow==2.15.0
streamlit run app.py
```

*Last updated: 2026-12-14*

---

<!-- footnav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · ← Prev: [Gap analysis](./GAP_ANALYSIS.md) · Next: [Reference course worked examples](./REFERENCE_COURSE_WORKED_EXAMPLES.md) →
<!-- /footnav -->
