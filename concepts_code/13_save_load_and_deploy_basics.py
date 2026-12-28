# Demonstrates: state_dict checkpoints, resuming, map_location, inference_mode, torch.export, seeds, and a predict() handler.
# Related note: docs/DL_CONCEPTS_CHEATSHEET.md section 23 | docs/DL_DIAGRAMS.md diagram 32 | docs/PRODUCTION_MLOPS.md | docs/PRODUCTION_CHECKLIST.md
# Related interview Qs: B11.56-B11.59 (saving, what to save with the weights, no_grad vs inference_mode, faster inference), C3.23 (works in notebook, fails in app) (docs/DL_INTERVIEW_QUESTIONS.md)
"""
13 - Saving, loading and serving a PyTorch model (deployment basics).

Concepts: state_dict vs whole-model pickling, full training checkpoints
(model + optimizer + epoch) for resuming, loading on CPU with map_location,
model.eval() + torch.inference_mode() for serving, saving preprocessing stats
with the model, torch.export for Python-free serving (TorchScript/ONNX noted), reproducibility
seeds, and a tiny predict() function shaped like an API handler.

Files are written to a temporary folder and deleted at the end.

Run:     python 13_save_load_and_deploy_basics.py   (~3 s on CPU)
Expect:  checkpoint round-trips, exported model matches eager output, deployment checklist.
Docs:    cheat sheet §23 | diagram 32 (see docs/README.md)
"""
import json
import os
import random
import tempfile

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True      # slower but repeatable on GPU
    torch.backends.cudnn.benchmark = False


set_seed()


class ChurnNet(nn.Module):
    def __init__(self, n_in=6):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x)                         # logits


# --- train briefly on synthetic tabular data ---------------------------------
X = torch.randn(1000, 6) * torch.tensor([10.0, 1, 5, 1, 100, 2]) + torch.tensor([40.0, 0, 3, 0, 500, 1])
y = ((X[:, 0] > 45) ^ (X[:, 4] > 520)).float()
mean, std = X.mean(0), X.std(0)                    # preprocessing stats from TRAINING data
Xn = (X - mean) / std
model = ChurnNet()
opt = torch.optim.Adam(model.parameters(), lr=1e-2)
for epoch in range(1, 31):
    model.train(); opt.zero_grad()
    loss = nn.functional.binary_cross_entropy_with_logits(model(Xn).squeeze(1), y)
    loss.backward(); opt.step()

out = tempfile.mkdtemp()

# 1) Recommended: save the state_dict (weights only) + the preprocessing config
torch.save(model.state_dict(), os.path.join(out, "model.pt"))
with open(os.path.join(out, "preprocess.json"), "w") as f:
    json.dump({"mean": mean.tolist(), "std": std.tolist(), "threshold": 0.5}, f)

# 2) Full checkpoint for RESUMING training (weights + optimizer state + epoch)
torch.save({"epoch": epoch, "model": model.state_dict(), "optimizer": opt.state_dict(), "loss": loss.item()},
           os.path.join(out, "checkpoint.pt"))
ckpt = torch.load(os.path.join(out, "checkpoint.pt"), map_location="cpu")
resumed = ChurnNet()
resumed.load_state_dict(ckpt["model"])
resumed_opt = torch.optim.Adam(resumed.parameters(), lr=1e-2)   # build the optimizer on the NEW model's params
resumed_opt.load_state_dict(ckpt["optimizer"])                  # then restore its state
print(f"checkpoint restored at epoch {ckpt['epoch']} (loss {ckpt['loss']:.3f}); Adam moment buffers restored too")

# 3) Load for inference: rebuild the class, load weights, switch to eval
served = ChurnNet()
served.load_state_dict(torch.load(os.path.join(out, "model.pt"), map_location="cpu"))   # GPU-trained -> CPU works
served.eval()                                       # Dropout off
cfg = json.load(open(os.path.join(out, "preprocess.json")))


def predict(record: dict) -> dict:
    """Shape of an API handler (FastAPI/Flask/Streamlit would call this)."""
    x = torch.tensor([[record[k] for k in ["age", "f1", "tenure", "f3", "balance", "products"]]], dtype=torch.float32)
    x = (x - torch.tensor(cfg["mean"])) / torch.tensor(cfg["std"])   # SAME preprocessing as training
    with torch.inference_mode():                    # no autograd bookkeeping -> faster, less memory
        p = torch.sigmoid(served(x)).item()
    return {"churn_probability": round(p, 4), "churn": p > cfg["threshold"]}


print("predict():", predict({"age": 50, "f1": 0.1, "tenure": 3, "f3": 0.0, "balance": 480, "products": 1}))

# 4) Export a self-contained graph that loads without the Python class.
#    torch.export is the current API; older tutorials use TorchScript (torch.jit.script/trace),
#    and ONNX export (torch.onnx.export) is the usual route to ONNX Runtime / TensorRT.
xb = Xn[:5]
exported = torch.export.export(served, (xb,))
torch.export.save(exported, os.path.join(out, "model_exported.pt2"))
loaded = torch.export.load(os.path.join(out, "model_exported.pt2")).module()
with torch.inference_mode():
    same = torch.allclose(loaded(xb), served(xb), atol=1e-6)
print("exported program output matches eager model:", same)

# 5) Sanity checks worth automating before shipping
with torch.inference_mode():
    a, b = served(xb), served(xb)
print("deterministic in eval mode (Dropout off):", torch.equal(a, b))
print("files written:", sorted(os.listdir(out)))
for fn in os.listdir(out):
    os.remove(os.path.join(out, fn))
os.rmdir(out)
print("""
Deployment checklist:
- save state_dict + preprocessing (scaler/encoder/tokenizer) + label mapping + threshold together
- model.eval() and torch.inference_mode() at serving time
- pin library versions (requirements.txt) and record the training commit/seed
- validate inputs (types, ranges, missing fields) before they reach the model
- log predictions and watch for data drift; re-evaluate on fresh labelled data
""")
