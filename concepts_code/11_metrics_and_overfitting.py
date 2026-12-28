# Demonstrates: precision, recall, F1, ROC-AUC and PR-AUC from scratch, threshold tuning, pos_weight, and early stopping.
# Related note: docs/DL_CONCEPTS_CHEATSHEET.md sections 13 and 21 | docs/DL_MATH.md section 4 | docs/DL_DIAGRAMS.md diagrams 21 and 25 | docs/EVALUATION_BEYOND_ACCURACY.md
# Related interview Qs: B9.46-B9.49 (precision/recall, misleading accuracy, ROC vs PR, thresholds), C3.22 (95% accuracy on fraud), D7.243 (docs/DL_INTERVIEW_QUESTIONS.md)
"""
11 - Evaluation metrics and overfitting diagnosis with early stopping.

Concepts: confusion matrix, precision, recall, F1, ROC-AUC and PR-AUC computed
by hand, why accuracy misleads on imbalanced data, threshold tuning on a
validation set, class weighting (pos_weight), learning curves, and a reusable
EarlyStopping helper that keeps the best weights.

Run:     python 11_metrics_and_overfitting.py   (~5 s on CPU)
Expect:  "always negative" scores 95% accuracy with 0 recall; early stopping restores the best epoch.
Docs:    cheat sheet §13, §21 | DL_MATH §4 | diagrams 21, 25 (see docs/README.md)
"""
import copy
import torch
import torch.nn as nn

torch.manual_seed(0)


# ---------------------------------------------------------------------------
# Metrics from scratch
# ---------------------------------------------------------------------------
def confusion(y_true, y_pred):
    tp = ((y_pred == 1) & (y_true == 1)).sum().item()
    fp = ((y_pred == 1) & (y_true == 0)).sum().item()
    fn = ((y_pred == 0) & (y_true == 1)).sum().item()
    tn = ((y_pred == 0) & (y_true == 0)).sum().item()
    return tp, fp, fn, tn


def prf(y_true, y_pred):
    tp, fp, fn, tn = confusion(y_true, y_pred)
    precision = tp / (tp + fp) if tp + fp else 0.0     # of predicted positives, how many are right
    recall = tp / (tp + fn) if tp + fn else 0.0        # of real positives, how many we caught
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    acc = (tp + tn) / len(y_true)
    return acc, precision, recall, f1


def roc_auc(y_true, scores):
    """AUC = probability a random positive scores higher than a random negative."""
    pos, neg = scores[y_true == 1], scores[y_true == 0]
    return ((pos[:, None] > neg[None, :]).float().mean() + 0.5 * (pos[:, None] == neg[None, :]).float().mean()).item()


def pr_auc(y_true, scores):
    order = scores.argsort(descending=True)
    y = y_true[order].float()
    tp = y.cumsum(0); precision = tp / torch.arange(1, len(y) + 1)
    return (precision * y).sum().item() / y.sum().item()   # average precision


# ---------------------------------------------------------------------------
# Imbalanced data: 5% positives (think fraud or churn)
# ---------------------------------------------------------------------------
def make(n, pos_rate=0.05):
    y = (torch.rand(n) < pos_rate).long()
    X = torch.randn(n, 10) + y[:, None] * torch.linspace(0.2, 1.2, 10)
    return X, y


Xtr, ytr = make(6000); Xva, yva = make(2000); Xte, yte = make(2000)

always_zero = torch.zeros_like(yte)
acc, p, r, f1 = prf(yte, always_zero)
print(f"'Always predict negative': accuracy {acc:.3f}, recall {r:.2f}, F1 {f1:.2f}  <- accuracy lies on imbalanced data\n")


def train(pos_weight=None, epochs=20):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 1))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        for i in range(0, len(Xtr), 128):
            opt.zero_grad()
            loss = loss_fn(model(Xtr[i:i + 128]).squeeze(1), ytr[i:i + 128].float())
            loss.backward(); opt.step()
    return model


for name, pw in [("plain BCE", None), ("BCE + pos_weight=neg/pos", ((ytr == 0).sum() / (ytr == 1).sum()).float())]:
    model = train(pw)
    model.eval()
    with torch.no_grad():
        s_va, s_te = torch.sigmoid(model(Xva).squeeze(1)), torch.sigmoid(model(Xte).squeeze(1))
    # pick the threshold that maximizes F1 on VALIDATION, then report on TEST
    best_t = max(torch.linspace(0.05, 0.95, 19).tolist(), key=lambda t: prf(yva, (s_va > t).long())[3])
    for label, t in [("t=0.50", 0.5), (f"t={best_t:.2f} (tuned on val)", best_t)]:
        acc, p, r, f1 = prf(yte, (s_te > t).long())
        print(f"{name:26s} {label:22s} acc {acc:.3f}  precision {p:.2f}  recall {r:.2f}  F1 {f1:.2f}")
    print(f"{'':26s} ROC-AUC {roc_auc(yte, s_te):.3f}  PR-AUC {pr_auc(yte, s_te):.3f} (threshold-free)\n")


# ---------------------------------------------------------------------------
# Overfitting diagnosis + early stopping
# ---------------------------------------------------------------------------
class EarlyStopping:
    """Stop when val loss hasn't improved by min_delta for patience epochs; keep best weights."""

    def __init__(self, patience=5, min_delta=1e-4):
        self.patience, self.min_delta = patience, min_delta
        self.best, self.bad_epochs, self.best_state = float("inf"), 0, None

    def step(self, val_loss, model):
        if val_loss < self.best - self.min_delta:
            self.best, self.bad_epochs = val_loss, 0
            self.best_state = copy.deepcopy(model.state_dict())
        else:
            self.bad_epochs += 1
        return self.bad_epochs >= self.patience           # True -> stop


# Tiny noisy dataset + big model = guaranteed overfitting
Xs = torch.randn(200, 10)
ys = ((Xs[:, 0] + 0.8 * torch.randn(200)) > 0).float()
Xv = torch.randn(1000, 10); yv = ((Xv[:, 0] + 0.8 * torch.randn(1000)) > 0).float()
model = nn.Sequential(nn.Linear(10, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1))
opt = torch.optim.Adam(model.parameters(), lr=3e-3)
stopper, loss_fn = EarlyStopping(patience=15), nn.BCEWithLogitsLoss()
print("epoch | train loss | val loss")
for epoch in range(1, 201):
    model.train(); opt.zero_grad()
    tl = loss_fn(model(Xs).squeeze(1), ys); tl.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        vl = loss_fn(model(Xv).squeeze(1), yv).item()
    if epoch % 5 == 0 or epoch == 1:
        print(f"{epoch:5d} | {tl.item():10.3f} | {vl:8.3f}")
    if stopper.step(vl, model):
        print(f"early stop at epoch {epoch}: val loss stopped improving (best {stopper.best:.3f}); restoring best weights")
        model.load_state_dict(stopper.best_state)
        break
print("Train loss keeps falling while val loss turns up = overfitting. Early stopping picks the bottom of the val curve.")
