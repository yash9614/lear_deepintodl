# Capstone: SMS Spam Classifier with LoRA, Tracking and a Demo App

Roadmap phase: [Phase 10: Capstone and interview prep](../ROADMAP.md#phase-10-capstone-and-interview-prep). Starting point: the course notebook [bert_spam_classification.ipynb](../Download%20files/bert_spam_classification.ipynb), which freezes BERT, trains a small head, downsamples ham to 1,000 messages, and reports accuracy.

## Spec

**Goal:** turn the course spam notebook into a small, reproducible project: a baseline, two Transformer variants, evaluation beyond accuracy, experiment tracking, and a demo app.

| Part | What |
|---|---|
| Data | SMS Spam Collection, [`Download files/spam.csv`](../Download%20files/spam.csv), 5,573 labelled messages, all used (no downsampling) |
| Split | Stratified train / validation / test = 70% / 10% / 20%, seed 42 |
| Baseline | TF-IDF (word unigrams and bigrams) + logistic regression with balanced class weights |
| Model A | `distilbert-base-uncased` with the encoder frozen, training the classification head only |
| Model B | `distilbert-base-uncased` with LoRA (r = 8, alpha = 16) on attention `q_lin` and `v_lin`, plus the head |
| Threshold | Chosen on the validation set to maximise spam F1, then applied to the test set |
| Metrics | Accuracy, spam precision, recall and F1, ROC-AUC, PR-AUC, confusion matrix |
| Tracking | MLflow, one run per model ([guide](../docs/EXPERIMENT_TRACKING.md)) |
| Demo | [app.py](app.py), Streamlit |

## Success criteria

1. The baseline and both DistilBERT variants run end to end on CPU from one command.
2. Every model is evaluated on the same held-out test set, with the threshold picked on validation only.
3. Spam F1, precision, recall, ROC-AUC and PR-AUC are reported, not accuracy alone.
4. Each run is logged to MLflow with its parameters, metrics and artifacts.
5. The Streamlit app loads the saved artifacts and classifies a typed message.
6. The report states measured numbers only, including where the simple baseline is competitive.

## Run

```bash
uv sync --extra notebooks --extra transformers --extra tracking --extra apps
python Capstone_Spam_LoRA/train.py            # CPU-size run
python Capstone_Spam_LoRA/train.py --full     # more epochs
streamlit run Capstone_Spam_LoRA/app.py
mlflow ui --backend-store-uri sqlite:///mlflow.db   # experiment "capstone-spam"
```

The first run downloads `distilbert-base-uncased` from the Hugging Face Hub. Artifacts go to `Capstone_Spam_LoRA/artifacts/` (git-ignored).

## Results (measured on CPU, one run, seed 42)

Split sizes: train 3,899, validation 558, test 1,115 messages; spam share 0.134 in each. Training took about 7.5 minutes on CPU for all three models.

| Model | Trainable params | Threshold | Accuracy | Spam precision | Spam recall | Spam F1 | ROC-AUC | PR-AUC | Test confusion matrix [[TN, FP], [FN, TP]] |
|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + logistic regression | 10,802 | 0.52 | 0.9821 | 0.9448 | 0.9195 | 0.9320 | 0.9889 | 0.9730 | [[958, 8], [12, 137]] |
| DistilBERT, encoder frozen | 592,130 | 0.90 | 0.9901 | 0.9929 | 0.9329 | 0.9619 | 0.9960 | 0.9851 | [[965, 1], [10, 139]] |
| DistilBERT + LoRA | 739,586 | 0.05 | 0.9901 | 0.9792 | 0.9463 | 0.9625 | 0.9948 | 0.9854 | [[963, 3], [8, 141]] |

## What the numbers say

- Both DistilBERT variants beat the TF-IDF baseline on spam F1 (about 0.962 vs 0.932), but the baseline is strong and trains in seconds with about 1% of the trainable parameters of the frozen model.
- LoRA and the frozen encoder end up almost tied on F1 (0.9625 vs 0.9619). LoRA finds 2 more spam messages (recall 0.9463 vs 0.9329) but raises 2 more false alarms.
- The chosen thresholds differ a lot (0.90 for the frozen model, 0.05 for LoRA). Probabilities are not calibrated the same way across models, which is why the threshold is tuned per model on validation data. At the default 0.5, the frozen model's F1 is 0.9196, lower than its tuned 0.9619.
- "Trainable params" for the frozen model is large because DistilBERT's classification head includes a 768×768 pre-classifier layer. LoRA adds its adapters on top of a trainable head.
- One run with one seed: differences of a few messages on a 1,115-message test set are small. Repeat with other seeds before claiming one model is better.

## Error analysis to do next

- Print the false negatives and false positives of each model and look for patterns (short messages, unusual spelling, links).
- Check calibration with a reliability curve before trusting P(spam).
- Try LoRA on more target modules, or more epochs with `--full`.

## Report template

1. Problem and data (source, size, class balance, split).
2. Baseline and why it is the right baseline.
3. Models and what is trained in each.
4. Evaluation protocol (validation-tuned threshold, metrics).
5. Results table (measured).
6. Error analysis.
7. What you would do before deploying (monitoring, drift, retraining).
