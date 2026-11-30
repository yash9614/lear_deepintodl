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

## Priority Projects

### 1. Customer Churn Predictor (ANN)
**Skills**: PyTorch basics, binary classification, Streamlit  
**Based on**: `ann_churn/` in this repo  

**What to build**
- Preprocess tabular customer data
- Train a simple neural network
- Deploy with Streamlit for probability prediction

**Why it matters**: Classic industry problem; shows you can go from data to deployed model.

---

### 2. Fashion / Image Classifier (CNN + Transfer Learning)
**Skills**: CNNs, data augmentation, transfer learning  
**Based on**: `CNN_Exercise/` notebooks  

**What to build**
- Train a CNN on FashionMNIST or a small custom dataset
- Then fine-tune a pre-trained ResNet
- Compare results with and without augmentation

**Why it matters**: Demonstrates modern computer vision practice.

---

### 3. Sentiment Analysis (RNN / LSTM)
**Skills**: Sequence models, text preprocessing  
**Based on**: `simple_rnn_imdb/`  

**What to build**
- IMDB or similar review dataset
- Simple RNN or LSTM classifier
- Optional Streamlit demo

**Why it matters**: Bridges traditional sequence models before Transformers.

---

### 4. Next-Word Prediction (LSTM)
**Skills**: Sequence generation, language modeling basics  
**Based on**: `lstm_next_word/`  

**What to build**
- Train on a small text corpus
- Generate next-word suggestions
- Optional simple UI

**Why it matters**: Shows understanding of sequential prediction.

---

### 5. Text Classifier with BERT
**Skills**: Transformers, fine-tuning, tokenization  
**Based on**: `Transformers_Exercise/`  

**What to build**
- Fine-tune BERT on a classification task (tweets, reviews, tickets)
- Experiment with learning rate and max length
- Optional Streamlit or Gradio interface

**Why it matters**: Industry-standard approach for NLP tasks.

---

### 6. Hyperparameter Tuning Experiment
**Skills**: Optuna, systematic experimentation  
**Based on**: Hyperparameter tuning notebook  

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

## Existing Starting Points in This Repo

| Project Idea | Starting Point |
|--------------|----------------|
| Churn | `Krish_Naik_Bootcamp_DL/ann_churn/` |
| Sentiment | `Krish_Naik_Bootcamp_DL/simple_rnn_imdb/` |
| Next Word | `Krish_Naik_Bootcamp_DL/lstm_next_word/` |
| CNN | `CNN_Exercise/CNNs_Solutions_Clean.ipynb` |
| Transfer Learning | `CNN_Exercise/Transfer_Learning_Solutions_Clean.ipynb` |
| BERT | `Transformers_Exercise/Transformers_Solutions_Clean.ipynb` |

Last updated: 2026-11-30