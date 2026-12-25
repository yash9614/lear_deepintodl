"""
Streamlit demo for the SMS spam capstone.

Loads the artifacts written by train.py (TF-IDF baseline and the LoRA adapter) and scores a message.
Run from the repo root:
    python Capstone_Spam_LoRA/train.py
    streamlit run Capstone_Spam_LoRA/app.py
"""
import json
from pathlib import Path

import joblib
import streamlit as st

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
MODEL_ID = "distilbert/distilbert-base-uncased"

st.set_page_config(page_title="SMS spam classifier", page_icon="✉️")
st.title("SMS spam classifier (capstone)")
st.caption("TF-IDF + logistic regression baseline vs DistilBERT with LoRA. Train first with train.py.")

if not (ART / "metrics.json").exists():
    st.error("No artifacts found. Run python Capstone_Spam_LoRA/train.py first.")
    st.stop()

metrics = json.loads((ART / "metrics.json").read_text())


@st.cache_resource
def load_baseline():
    return joblib.load(ART / "tfidf_logreg.joblib")


@st.cache_resource
def load_lora():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(ART / "lora_adapter")
    base = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, num_labels=2)
    model = PeftModel.from_pretrained(base, ART / "lora_adapter")
    model.eval()
    return tok, model, torch


choice = st.radio("Model", ["distilbert_lora", "tfidf_logreg"], horizontal=True)
text = st.text_area("Message", "Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121 to receive entry question.")

if st.button("Classify") and text.strip():
    if choice == "tfidf_logreg":
        b = load_baseline()
        p = float(b["clf"].predict_proba(b["vectorizer"].transform([text]))[0, 1])
    else:
        tok, model, torch = load_lora()
        enc = tok([text], truncation=True, padding="max_length", max_length=96, return_tensors="pt")
        with torch.no_grad():
            p = float(torch.softmax(model(**enc).logits, dim=-1)[0, 1])
    thr = metrics[choice]["threshold"]
    st.metric("P(spam)", f"{p:.3f}")
    st.write(f"Decision threshold (chosen on validation): {thr:.2f}")
    st.write("**spam**" if p >= thr else "**ham**")

st.subheader("Test-set results from the training run")
st.dataframe({k: {m: v for m, v in s.items() if m != "confusion_matrix"} for k, s in metrics.items()})
