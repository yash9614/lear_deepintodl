# Must-Do Projects (Krish Naik Style)

Practical projects that reinforce the concepts in this repository.  
Inspired by common Krish Naik project patterns and the materials already here.

---

## Learning Flow

```mermaid
flowchart LR
    A[Notebooks] --> B[Small Projects]
    B --> C[End-to-End Apps]
    C --> D[Portfolio]
    
    style A fill:#e3f2fd
    style B fill:#fff3e0
    style C fill:#e8f5e9
    style D fill:#f3e5f5
```

---

## Completed Streamlit Apps (Ready to Run)

These apps already exist in the repo. Place the required model files in the folder and run `streamlit run app.py`.

| Project | Link | Notes |
|---------|------|-------|
| Customer Churn | [ann_churn/](https://github.com/yash9614/lear_deepintodl/tree/main/Krish_Naik_Bootcamp_DL/ann_churn) | Needs `model.h5` + encoders |
| IMDB Sentiment | [simple_rnn_imdb/](https://github.com/yash9614/lear_deepintodl/tree/main/Krish_Naik_Bootcamp_DL/simple_rnn_imdb) | Needs model file |
| Next-Word LSTM | [lstm_next_word/](https://github.com/yash9614/lear_deepintodl/tree/main/Krish_Naik_Bootcamp_DL/lstm_next_word) | Needs model file |

---

## Priority Projects

### 1. Customer Churn Predictor (ANN)
**Skills**: PyTorch basics, binary classification, Streamlit  
**Starting point**: [ann_churn/](https://github.com/yash9614/lear_deepintodl/tree/main/Krish_Naik_Bootcamp_DL/ann_churn)  

**What to build**
- Preprocess tabular customer data
- Train a simple neural network
- Deploy with Streamlit for probability prediction

**Why it matters**: Classic industry problem; shows you can go from data to deployed model.

---

### 2. Fashion / Image Classifier (CNN + Transfer Learning)
**Skills**: CNNs, data augmentation, transfer learning  
**Starting points**:  
- [CNNs_Solutions_Clean.ipynb](https://github.com/yash9614/lear_deepintodl/blob/main/CNN_Exercise/CNNs_Solutions_Clean.ipynb)  
- [Transfer_Learning_Solutions_Clean.ipynb](https://github.com/yash9614/lear_deepintodl/blob/main/CNN_Exercise/Transfer_Learning_Solutions_Clean.ipynb)  

**What to build**
- Train a CNN on FashionMNIST or a small custom dataset
- Then fine-tune a pre-trained ResNet
- Compare results with and without augmentation

**Why it matters**: Demonstrates modern computer vision practice.

---

### 3. Sentiment Analysis (RNN / LSTM)
**Skills**: Sequence models, text preprocessing  
**Starting point**: [simple_rnn_imdb/](https://github.com/yash9614/lear_deepintodl/tree/main/Krish_Naik_Bootcamp_DL/simple_rnn_imdb)  

**What to build**
- IMDB or similar review dataset
- Simple RNN or LSTM classifier
- Optional Streamlit demo

**Why it matters**: Bridges traditional sequence models before Transformers.

---

### 4. Next-Word Prediction (LSTM)
**Skills**: Sequence generation, language modeling basics  
**Starting point**: [lstm_next_word/](https://github.com/yash9614/lear_deepintodl/tree/main/Krish_Naik_Bootcamp_DL/lstm_next_word)  

**What to build**
- Train on a small text corpus
- Generate next-word suggestions
- Optional simple UI

**Why it matters**: Shows understanding of sequential prediction.

---

### 5. Text Classifier with BERT
**Skills**: Transformers, fine-tuning, tokenization  
**Starting point**: [Transformers_Solutions_Clean.ipynb](https://github.com/yash9614/lear_deepintodl/blob/main/Transformers_Exercise/Transformers_Solutions_Clean.ipynb)  

**What to build**
- Fine-tune BERT on a classification task (tweets, reviews, tickets)
- Experiment with learning rate and max length
- Optional Streamlit or Gradio interface

**Why it matters**: Industry-standard approach for NLP tasks.

---

### 6. Hyperparameter Tuning Experiment
**Skills**: Optuna, systematic experimentation  
**Starting point**: [Hyperparameter_Tuning_Solutions_Clean.ipynb](https://github.com/yash9614/lear_deepintodl/blob/main/Model_Optimization_HyperparameterTuning_Exercise/Hyperparameter_Tuning_Solutions_Clean.ipynb)  

**What to build**
- Take one of the above models
- Use Optuna to tune learning rate, dropout, or hidden size
- Document the improvement

**Why it matters**: Shows you can systematically improve models.

---

## Recommended Order

| Order | Project | After Phase |
|-------|---------|-------------|
| 1 | Customer Churn | Phase 1–2 |
| 2 | Fashion / Image Classifier | Phase 3 |
| 3 | Sentiment Analysis | Phase 4 |
| 4 | Next-Word Prediction | Phase 4 |
| 5 | BERT Text Classifier | Phase 5 |
| 6 | Hyperparameter Tuning | Any time after Phase 2 |

---

## How to Approach Each Project

1. Start from the related clean notebook or Streamlit app in this repo.
2. Modify the data or architecture slightly.
3. Track train vs validation metrics.
4. Add a simple interface (Streamlit) if time allows.
5. Write a short README explaining what you did and what you learned.

---

## Portfolio Tips

- Prefer 2–3 well-documented projects over many incomplete ones.
- Include: problem statement, approach, results, and what you would improve.
- Link the GitHub repo and any live demo.
- Mention the techniques used (transfer learning, fine-tuning, regularization, etc.).

---

## Additional Solved Notebooks

Full set of numbered solutions: [colab_solutions/](https://github.com/yash9614/lear_deepintodl/tree/main/colab_solutions)

Last updated: 2026-11-30

**See also (added 2026-12-14):** each phase of the [ROADMAP](../ROADMAP.md) ends with a mini-project; the capstone ideas there build on these.
