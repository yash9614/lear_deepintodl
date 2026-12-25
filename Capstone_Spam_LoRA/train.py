"""
Capstone: SMS spam classifier that goes beyond the course BERT notebook.

Starting point: Download files/bert_spam_classification.ipynb (frozen BERT + small head,
a downsampled subset of the SMS Spam Collection, accuracy only).

This script adds:
1. The full dataset with a stratified train / validation / test split (no downsampling).
2. Three models compared on the same split:
   - baseline: TF-IDF + logistic regression
   - frozen DistilBERT with a linear head (feature extraction)
   - DistilBERT with LoRA adapters on the attention q_lin and v_lin layers
3. Evaluation beyond accuracy: precision, recall, F1 for spam, ROC-AUC, PR-AUC,
   and a decision threshold chosen on validation data.
4. MLflow tracking (local SQLite store) of params, metrics, artifacts and the model.
5. Saved artifacts that the Streamlit app (app.py) loads.

Run (from the repo root, CPU):
    python Capstone_Spam_LoRA/train.py            # CPU-size run
    python Capstone_Spam_LoRA/train.py --full     # more epochs / all layers (GPU or Colab)
    python Capstone_Spam_LoRA/train.py --no-mlflow

All numbers printed are measured by the run.
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DATA = REPO / "Download files" / "spam.csv"
MODEL_ID = "distilbert/distilbert-base-uncased"
SEED = 42


def load_split():
    df = pd.read_csv(DATA, encoding="latin-1")[["Category", "Message"]].dropna()
    df["label"] = (df["Category"] == "spam").astype(int)
    train_val, test = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=SEED)
    train, val = train_test_split(train_val, test_size=0.125, stratify=train_val["label"], random_state=SEED)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def metrics_at(y, p, thr):
    pred = (p >= thr).astype(int)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision_spam": precision_score(y, pred, zero_division=0),
        "recall_spam": recall_score(y, pred, zero_division=0),
        "f1_spam": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
    }


def best_threshold(y_val, p_val):
    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y_val, (p_val >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


class TextDS(torch.utils.data.Dataset):
    def __init__(self, enc, labels):
        self.enc, self.labels = enc, labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = torch.tensor(int(self.labels[i]))
        return item


def build_distilbert(mode):
    from transformers import AutoModelForSequenceClassification
    from peft import LoraConfig, TaskType, get_peft_model

    torch.manual_seed(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, num_labels=2)
    if mode == "frozen":
        for p in model.distilbert.parameters():
            p.requires_grad = False
    elif mode == "lora":
        cfg = LoraConfig(task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16, lora_dropout=0.05,
                         target_modules=["q_lin", "v_lin"])
        model = get_peft_model(model, cfg)
    return model


@torch.no_grad()
def predict_proba(model, enc, bs=64):
    model.eval()
    probs = []
    for i in range(0, len(enc["input_ids"]), bs):
        batch = {k: v[i:i + bs] for k, v in enc.items()}
        probs.append(torch.softmax(model(**batch).logits, dim=-1)[:, 1])
    return torch.cat(probs).numpy()


def train_distilbert(mode, tok, train, val, epochs, lr, max_len=96):
    model = build_distilbert(mode)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    enc_tr = tok(train["Message"].tolist(), truncation=True, padding="max_length", max_length=max_len,
                 return_tensors="pt")
    ds = TextDS(enc_tr, train["label"].tolist())
    loader = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    losses = []
    for ep in range(epochs):
        model.train()
        tot, n = 0.0, 0
        for batch in loader:
            loss = model(**batch).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
            n += 1
        losses.append(tot / n)
        print(f"    [{mode}] epoch {ep + 1}/{epochs}: train loss {losses[-1]:.4f}")
    return model, trainable, total, losses


def encode(tok, texts, max_len=96):
    return tok(list(texts), truncation=True, padding="max_length", max_length=max_len, return_tensors="pt")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true", help="more epochs")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()
    from transformers import AutoTokenizer

    t0 = time.time()
    torch.manual_seed(SEED)
    train, val, test = load_split()
    print("== 1. Data (SMS Spam Collection, full, stratified) ==")
    for name, part in (("train", train), ("val", val), ("test", test)):
        print(f"{name}: {len(part)} messages, spam share {part['label'].mean():.3f}")

    results = {}

    print("\n== 2. Baseline: TF-IDF + logistic regression ==")
    vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2)
    Xtr = vec.fit_transform(train["Message"])
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(Xtr, train["label"])
    results["tfidf_logreg"] = {
        "val": clf.predict_proba(vec.transform(val["Message"]))[:, 1],
        "test": clf.predict_proba(vec.transform(test["Message"]))[:, 1],
        "trainable": len(clf.coef_.ravel()) + 1,
    }

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    enc_val, enc_test = encode(tok, val["Message"]), encode(tok, test["Message"])
    epochs_frozen = 3 if args.full else 2
    epochs_lora = 4 if args.full else 2

    print("\n== 3. Frozen DistilBERT + linear head ==")
    frozen, fr_train, fr_total, fr_losses = train_distilbert("frozen", tok, train, val, epochs_frozen, lr=1e-3)
    results["distilbert_frozen"] = {"val": predict_proba(frozen, enc_val), "test": predict_proba(frozen, enc_test),
                                    "trainable": fr_train, "total": fr_total, "losses": fr_losses}

    print("\n== 4. DistilBERT + LoRA (q_lin, v_lin) ==")
    lora, lo_train, lo_total, lo_losses = train_distilbert("lora", tok, train, val, epochs_lora, lr=5e-4)
    results["distilbert_lora"] = {"val": predict_proba(lora, enc_val), "test": predict_proba(lora, enc_test),
                                  "trainable": lo_train, "total": lo_total, "losses": lo_losses}

    print("\n== 5. Test metrics (threshold chosen on validation by spam F1) ==")
    summary = {}
    y_val, y_test = val["label"].values, test["label"].values
    for name, r in results.items():
        thr = best_threshold(y_val, r["val"])
        m = metrics_at(y_test, r["test"], thr)
        m05 = metrics_at(y_test, r["test"], 0.5)
        cm = confusion_matrix(y_test, (r["test"] >= thr).astype(int)).tolist()
        summary[name] = {"threshold": thr, "trainable_params": int(r["trainable"]), **m,
                         "f1_spam_at_0.5": m05["f1_spam"], "confusion_matrix": cm}
        print(f"{name}: trainable {r['trainable']:,} | thr {thr:.2f} | acc {m['accuracy']:.4f} | "
              f"P {m['precision_spam']:.4f} | R {m['recall_spam']:.4f} | F1 {m['f1_spam']:.4f} | "
              f"ROC-AUC {m['roc_auc']:.4f} | PR-AUC {m['pr_auc']:.4f} | F1@0.5 {m05['f1_spam']:.4f} | cm {cm}")

    art = HERE / "artifacts"
    art.mkdir(exist_ok=True)
    import joblib
    joblib.dump({"vectorizer": vec, "clf": clf}, art / "tfidf_logreg.joblib")
    lora.save_pretrained(art / "lora_adapter")
    tok.save_pretrained(art / "lora_adapter")
    (art / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"\nartifacts saved to {art}")

    if not args.no_mlflow:
        import mlflow
        mlflow.set_tracking_uri(f"sqlite:///{REPO / 'mlflow.db'}")
        mlflow.set_experiment("capstone-spam")
        for name, s in summary.items():
            with mlflow.start_run(run_name=name):
                mlflow.log_params({"model": name, "threshold": s["threshold"], "seed": SEED,
                                   "train_size": len(train), "val_size": len(val), "test_size": len(test)})
                mlflow.log_metric("trainable_params", s["trainable_params"])
                mlflow.log_metrics({k: float(v) for k, v in s.items()
                                    if isinstance(v, float) and k != "threshold"})
                mlflow.log_dict({"confusion_matrix": s["confusion_matrix"]}, f"{name}_confusion_matrix.json")
                if name == "distilbert_lora":
                    for i, v in enumerate(lo_losses):
                        mlflow.log_metric("train_loss", v, step=i)
                    mlflow.log_artifacts(str(art / "lora_adapter"), artifact_path="lora_adapter")
                if name == "distilbert_frozen":
                    for i, v in enumerate(fr_losses):
                        mlflow.log_metric("train_loss", v, step=i)
                if name == "tfidf_logreg":
                    mlflow.log_artifact(str(art / "tfidf_logreg.joblib"))
        mlflow.set_experiment("capstone-spam")
        print(f"MLflow: logged 3 runs to sqlite:///{REPO / 'mlflow.db'} (experiment capstone-spam)")
    print(f"elapsed: {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
