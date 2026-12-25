"""
LoRA instruction-tuning lab on a small open-weight causal LM (distilgpt2).

What it does
1. Builds a tiny instruction dataset from templates (reverse a word, uppercase, count letters,
   first letter). Train and held-out splits use different words, so exact match measures
   generalisation to unseen inputs.
2. Compares trainable parameters for full fine-tuning and LoRA (peft).
3. Measures held-out perplexity and exact match BEFORE training (base model) and AFTER
   LoRA fine-tuning, and after full fine-tuning for comparison.
4. Logs params, metrics, the adapter and a predictions file to a local MLflow store (SQLite).

Run (from the repo root, CPU is enough):
    python LLM_PEFT_Exercise/lora_instruction_tuning.py              # tiny CPU run, a few minutes
    python LLM_PEFT_Exercise/lora_instruction_tuning.py --full       # larger run (GPU / Colab)
    python LLM_PEFT_Exercise/lora_instruction_tuning.py --offline-tiny  # random tiny model, no download
    python LLM_PEFT_Exercise/lora_instruction_tuning.py --no-mlflow  # skip tracking

Results depend on hardware and library versions; the numbers printed are from your run.
"""
import argparse
import json
import math
import os
import random
import tempfile
import time
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from torch.utils.data import Dataset

REPO = Path(__file__).resolve().parent.parent
MODEL_ID = "distilbert/distilgpt2"

WORDS = [
    "apple", "river", "planet", "garden", "silver", "orange", "window", "castle", "forest", "bridge",
    "candle", "market", "pencil", "rocket", "summer", "winter", "guitar", "pillow", "basket", "dragon",
    "flower", "monkey", "button", "camera", "desert", "engine", "fabric", "gentle", "hammer", "island",
    "jacket", "kitten", "ladder", "mirror", "needle", "oyster", "pepper", "quartz", "rabbit", "saddle",
    "temple", "uncle", "velvet", "walnut", "yellow", "zebra", "anchor", "bottle", "copper", "dinner",
    "eagle", "falcon", "globe", "honey", "insect", "jungle", "kettle", "lemon", "marble", "nectar",
]
TASKS = {
    "reverse": ("Reverse the word.", lambda w: w[::-1]),
    "upper": ("Write the word in uppercase.", lambda w: w.upper()),
    "count": ("How many letters are in the word?", lambda w: str(len(w))),
    "first": ("What is the first letter of the word?", lambda w: w[0]),
}
PROMPT = "### Instruction:\n{instr}\n### Input:\n{word}\n### Response:\n"


def build_examples(words):
    rows = []
    for w in words:
        for name, (instr, fn) in TASKS.items():
            rows.append({"task": name, "word": w, "prompt": PROMPT.format(instr=instr, word=w), "answer": fn(w)})
    return rows


class SFTDataset(Dataset):
    """Prompt + answer + eos. Prompt tokens are masked with -100 so the loss is on the answer only."""

    def __init__(self, rows, tok, max_len=64):
        self.items = []
        for r in rows:
            p = tok(r["prompt"], add_special_tokens=False)["input_ids"]
            a = tok(" " + r["answer"] + tok.eos_token, add_special_tokens=False)["input_ids"]
            ids = (p + a)[:max_len]
            labels = ([-100] * len(p) + a)[:max_len]
            self.items.append({"input_ids": ids, "labels": labels})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids, labels, mask = [], [], []
        for b in batch:
            pad = n - len(b["input_ids"])
            ids.append(b["input_ids"] + [self.pad_id] * pad)
            labels.append(b["labels"] + [-100] * pad)
            mask.append([1] * len(b["input_ids"]) + [0] * pad)
        return {
            "input_ids": torch.tensor(ids),
            "labels": torch.tensor(labels),
            "attention_mask": torch.tensor(mask),
        }


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


@torch.no_grad()
def answer_perplexity(model, rows, tok, collate):
    """Perplexity over answer tokens only (teacher forcing)."""
    model.eval()
    ds = SFTDataset(rows, tok)
    total_loss, total_tok = 0.0, 0
    for i in range(0, len(ds), 32):
        batch = collate([ds[j] for j in range(i, min(i + 32, len(ds)))])
        out = model(**batch)
        n = (batch["labels"][:, 1:] != -100).sum().item()
        total_loss += out.loss.item() * n
        total_tok += n
    return math.exp(total_loss / total_tok)


@torch.no_grad()
def exact_match(model, rows, tok, max_new=8):
    model.eval()
    tok.padding_side = "left"
    preds = []
    for i in range(0, len(rows), 32):
        chunk = rows[i:i + 32]
        enc = tok([r["prompt"] for r in chunk], return_tensors="pt", padding=True, add_special_tokens=False)
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        for r, seq in zip(chunk, out):
            text = tok.decode(seq[enc["input_ids"].shape[1]:], skip_special_tokens=True)
            preds.append(text.strip().split("\n")[0].strip())
    tok.padding_side = "right"
    correct = sum(p == r["answer"] for p, r in zip(preds, rows))
    return correct / len(rows), preds


def train(model, rows, tok, collate, epochs, lr, bs=16, seed=0):
    torch.manual_seed(seed)
    ds = SFTDataset(rows, tok)
    loader = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=True, collate_fn=collate)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    model.train()
    history = []
    for ep in range(epochs):
        tot, n = 0.0, 0
        for batch in loader:
            loss = model(**batch).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
            n += 1
        history.append(tot / n)
        print(f"    epoch {ep + 1}/{epochs}: train loss {history[-1]:.4f}")
    return history


def load_base(offline_tiny):
    from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Config, GPT2LMHeadModel

    if offline_tiny:
        tok = AutoTokenizer.from_pretrained(MODEL_ID)
        cfg = GPT2Config(vocab_size=len(tok), n_layer=2, n_head=2, n_embd=64, n_positions=128)
        torch.manual_seed(0)
        return GPT2LMHeadModel(cfg), tok
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    return AutoModelForCausalLM.from_pretrained(MODEL_ID), tok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true", help="larger run: more words and epochs")
    ap.add_argument("--offline-tiny", action="store_true", help="randomly initialised tiny GPT-2, no download")
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--out", default=str(REPO / "LLM_PEFT_Exercise" / "outputs"))
    args = ap.parse_args()

    from peft import LoraConfig, TaskType, get_peft_model

    random.seed(0)
    words = WORDS[:]
    random.shuffle(words)
    n_train = 48 if args.full else 36
    train_words, held_words = words[:n_train], words[n_train:n_train + 12]
    train_rows, held_rows = build_examples(train_words), build_examples(held_words)
    epochs = args.epochs or (6 if args.full else 4)

    base, tok = load_base(args.offline_tiny)
    tok.pad_token = tok.eos_token
    collate = Collator(tok.pad_token_id)
    start = time.time()

    print("== 1. Data ==")
    print(f"train examples: {len(train_rows)} ({len(train_words)} words x {len(TASKS)} tasks)")
    print(f"held-out examples: {len(held_rows)} ({len(held_words)} unseen words x {len(TASKS)} tasks)")
    print("example prompt:", repr(train_rows[0]["prompt"] + " " + train_rows[0]["answer"]))

    print("\n== 2. Trainable parameters ==")
    full_total, full_trainable = count_params(base)
    lora_cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, lora_dropout=0.05,
                          target_modules=["c_attn"], fan_in_fan_out=True)
    lora = get_peft_model(base, lora_cfg)
    l_total, l_trainable = count_params(lora)
    print(f"full fine-tuning: {full_trainable:,} trainable / {full_total:,} total (100%)")
    print(f"LoRA r=8 on c_attn: {l_trainable:,} trainable / {l_total:,} total ({100 * l_trainable / l_total:.2f}%)")

    print("\n== 3. Before training (base model) ==")
    ppl0 = answer_perplexity(lora, held_rows, tok, collate)
    em0, _ = exact_match(lora, held_rows, tok)
    print(f"held-out answer perplexity: {ppl0:.2f} | exact match: {em0:.3f}")

    print("\n== 4. LoRA fine-tuning ==")
    hist_lora = train(lora, train_rows, tok, collate, epochs=epochs, lr=1e-3)
    ppl1 = answer_perplexity(lora, held_rows, tok, collate)
    em1, preds1 = exact_match(lora, held_rows, tok)
    print(f"held-out answer perplexity: {ppl1:.2f} | exact match: {em1:.3f}")
    by_task = {}
    for r, p in zip(held_rows, preds1):
        by_task.setdefault(r["task"], []).append(p == r["answer"])
    for t, v in by_task.items():
        print(f"    {t:8s} exact match {sum(v) / len(v):.3f}")
    for r, p in list(zip(held_rows, preds1))[:4]:
        print(f"    [{r['task']}] {r['word']!r} -> predicted {p!r}, expected {r['answer']!r}")

    print("\n== 5. Full fine-tuning (comparison, fresh copy of the base model) ==")
    full_model, _ = load_base(args.offline_tiny)
    hist_full = train(full_model, train_rows, tok, collate, epochs=epochs, lr=5e-5)
    ppl2 = answer_perplexity(full_model, held_rows, tok, collate)
    em2, _ = exact_match(full_model, held_rows, tok)
    print(f"held-out answer perplexity: {ppl2:.2f} | exact match: {em2:.3f}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    adapter_dir = out / "lora_adapter"
    lora.save_pretrained(adapter_dir)
    preds_path = out / "heldout_predictions.json"
    preds_path.write_text(json.dumps([
        {"task": r["task"], "word": r["word"], "expected": r["answer"], "lora_prediction": p}
        for r, p in zip(held_rows, preds1)], indent=2))
    adapter_bytes = sum(f.stat().st_size for f in adapter_dir.rglob("*") if f.is_file())
    print(f"\nadapter saved to {adapter_dir} ({adapter_bytes / 1024:.0f} KB)")

    results = {
        "full_trainable_params": full_trainable,
        "lora_trainable_params": l_trainable,
        "heldout_ppl_before": ppl0, "heldout_exact_match_before": em0,
        "heldout_ppl_after_lora": ppl1, "heldout_exact_match_after_lora": em1,
        "heldout_ppl_after_full": ppl2, "heldout_exact_match_after_full": em2,
        "seconds": time.time() - start,
    }

    if not args.no_mlflow:
        import mlflow
        mlflow.set_tracking_uri(f"sqlite:///{REPO / 'mlflow.db'}")
        mlflow.set_experiment("lora-instruction-tuning")
        with mlflow.start_run(run_name="lora-r8" + ("-tiny" if args.offline_tiny else "")):
            mlflow.log_params({"model": "tiny-random" if args.offline_tiny else MODEL_ID, "lora_r": 8,
                               "lora_alpha": 16, "target_modules": "c_attn", "epochs": epochs,
                               "train_examples": len(train_rows), "heldout_examples": len(held_rows)})
            for i, v in enumerate(hist_lora):
                mlflow.log_metric("lora_train_loss", v, step=i)
            for i, v in enumerate(hist_full):
                mlflow.log_metric("full_train_loss", v, step=i)
            mlflow.log_metrics({k: float(v) for k, v in results.items()})
            mlflow.log_artifact(str(preds_path))
            mlflow.log_artifacts(str(adapter_dir), artifact_path="lora_adapter")
        print(f"MLflow: logged run to sqlite:///{REPO / 'mlflow.db'} (experiment lora-instruction-tuning)")

    print("\n== Summary ==")
    for k, v in results.items():
        print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v:,}")


if __name__ == "__main__":
    main()
