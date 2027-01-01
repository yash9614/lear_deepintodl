# Demonstrates: early stopping, calibration, threshold tuning, drift monitoring, safe export and serving.
# Related note: MLOps_End_to_End/README.md | docs/PRODUCTION_CHECKLIST.md | docs/PRODUCTION_MLOPS.md
"""End-to-end CPU MLOps example on scikit-learn's built-in breast cancer dataset.

Run from the repository root:
    python MLOps_End_to_End/pipeline.py

Educational example only; not a medical device.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.stats import ks_2samp
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from serve import DEFAULT_ARTIFACTS, Bundle, MLP, create_app, load_bundle, save_bundle

SEED = 42
HIDDEN = [32, 16]
MAX_EPOCHS = 200
PATIENCE = 15
BATCH_SIZE = 32
LEARNING_RATE = 0.003
WEIGHT_DECAY = 1e-4
N_BINS = 10
# Illustrative costs: missing a malignant case costs five times a false alarm.
COST_FN = 5
COST_FP = 1
PSI_WARN = 0.10
PSI_ALERT = 0.25
KS_ALPHA = 0.01
BRIER_INCREASE_ALERT = 0.05
ECE_INCREASE_ALERT = 0.10
SHIFTED_FEATURES = ["mean radius", "mean perimeter", "mean concavity", "worst radius", "worst concave points"]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def prepare_data() -> dict:
    data = load_breast_cancer()
    x = data.data.astype(np.float64)
    # scikit-learn: 0 = malignant, 1 = benign. Make malignant the positive class.
    y = (data.target == 0).astype(np.int64)
    idx = np.arange(len(y))
    train_idx, rest_idx = train_test_split(idx, test_size=0.4, stratify=y, random_state=SEED)
    val_idx, test_idx = train_test_split(
        rest_idx, test_size=0.5, stratify=y[rest_idx], random_state=SEED
    )
    mean = x[train_idx].mean(axis=0)
    scale = x[train_idx].std(axis=0)  # population standard deviation
    scale[scale == 0] = 1.0
    split = {
        "feature_names": [str(n) for n in data.feature_names],
        "mean": mean,
        "scale": scale,
        "indices": {"train": train_idx, "val": val_idx, "test": test_idx},
    }
    for name, ids in split["indices"].items():
        split[f"x_{name}"] = x[ids]
        split[f"y_{name}"] = y[ids]
    return split


def print_splits(d: dict) -> None:
    print(f"Dataset: scikit-learn breast cancer, {len(d['feature_names'])} features; positive class = malignant")
    print("| Split | Rows | Malignant | Benign |")
    print("|---|---:|---:|---:|")
    for name in ("train", "val", "test"):
        y = d[f"y_{name}"]
        print(f"| {name} | {len(y)} | {int(y.sum())} | {int(len(y) - y.sum())} |")


def train(d: dict, out: Path) -> tuple[Bundle, dict]:
    set_seed()
    model = MLP(len(d["feature_names"]), HIDDEN)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.BCEWithLogitsLoss()

    def tensors(name: str):
        z = torch.tensor((d[f"x_{name}"] - d["mean"]) / d["scale"], dtype=torch.float32)
        return z, torch.tensor(d[f"y_{name}"], dtype=torch.float32)

    xt, yt = tensors("train")
    xv, yv = tensors("val")
    generator = torch.Generator().manual_seed(SEED)
    loader = DataLoader(TensorDataset(xt, yt), batch_size=BATCH_SIZE, shuffle=True, generator=generator)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "best_checkpoint.pt"
    history = {"train_loss": [], "val_loss": []}
    best_loss, best_epoch, stale = float("inf"), 0, 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            train_loss = float(loss_fn(model(xt), yt))
            val_loss = float(loss_fn(model(xv), yv))
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        if val_loss < best_loss:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            torch.save(
                {
                    "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "epoch": epoch,
                    "val_loss": val_loss,
                },
                checkpoint,
            )
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0:
            print(f"epoch {epoch:3d} | train loss {train_loss:.4f} | val loss {val_loss:.4f}")
        if stale >= PATIENCE:
            print(f"Early stopping at epoch {epoch}: no validation improvement for {PATIENCE} epochs.")
            break

    stopped_epoch = len(history["val_loss"])
    final_val_loss = history["val_loss"][-1]
    best = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(best["state_dict"])
    model.eval()
    with torch.inference_mode():
        restored_loss = float(loss_fn(model(xv), yv))
    if best["epoch"] != best_epoch or not np.isclose(restored_loss, best_loss):
        raise RuntimeError("Restored checkpoint does not match the best epoch")
    print(
        f"Restored best epoch {best_epoch}: validation loss {restored_loss:.4f} "
        f"(last epoch {stopped_epoch}: {final_val_loss:.4f})."
    )

    meta = {
        "model_version": "breast-cancer-mlp-v1",
        "dataset": "sklearn.datasets.load_breast_cancer",
        "feature_names": d["feature_names"],
        "hidden_layers": HIDDEN,
        "preprocessing": "standardized = (x - training mean) / training standard deviation",
        "labels": {"0": "benign", "1": "malignant"},
        "decision_rule": "predict malignant when calibrated probability >= threshold",
        "temperature": 1.0,
        "threshold": 0.5,
        "seed": SEED,
        "best_epoch": best_epoch,
        "stopped_epoch": stopped_epoch,
        "split_sizes": {k: int(len(v)) for k, v in d["indices"].items()},
        "training_min": d["x_train"].min(axis=0).tolist(),
        "training_max": d["x_train"].max(axis=0).tolist(),
    }
    history.update(best_epoch=best_epoch, stopped_epoch=stopped_epoch, best_val_loss=restored_loss)
    return Bundle(model=model, mean=d["mean"].copy(), scale=d["scale"].copy(), meta=meta), history


def calibration_metrics(y: np.ndarray, p: np.ndarray, n_bins: int = N_BINS) -> dict:
    y = np.asarray(y)
    p = np.asarray(p, dtype=np.float64)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    rows = []
    for b in range(n_bins):
        mask = bins == b
        count = int(mask.sum())
        if count:
            confidence = float(p[mask].mean())
            observed = float(y[mask].mean())
            ece += count / len(y) * abs(observed - confidence)
            rows.append({"bin": b, "count": count, "predicted": confidence, "observed": observed})
    return {
        "ece": float(ece),
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-12, 1 - 1e-12), labels=[0, 1])),
        "bins": rows,
    }


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    z = torch.tensor(logits, dtype=torch.float64)
    target = torch.tensor(y, dtype=torch.float64)

    def objective(log_t: float) -> float:
        return float(nn.functional.binary_cross_entropy_with_logits(z / float(np.exp(log_t)), target))

    result = minimize_scalar(objective, bounds=(-3.0, 3.0), method="bounded")
    if not result.success:
        raise RuntimeError("Temperature fitting failed")
    return float(np.exp(result.x))


def decision_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float((tp + tn) / len(y)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "cost": int(COST_FN * fn + COST_FP * fp),
    }


def choose_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Minimize COST_FN * FN + COST_FP * FP. Ties: prefer fewer false positives,
    which here means the higher threshold."""
    candidates = np.unique(np.concatenate([[0.0, 0.5, 1.0], p]))
    best_key = None
    best_threshold = 0.5

    def consider(threshold: float, pred: np.ndarray):
        nonlocal best_key, best_threshold
        fp = int(np.sum((pred == 1) & (y == 0)))
        fn = int(np.sum((pred == 0) & (y == 1)))
        key = (COST_FN * fn + COST_FP * fp, fp, -threshold)
        if best_key is None or key < best_key:
            best_key, best_threshold = key, float(threshold)

    for t in candidates:
        consider(float(t), (p >= t).astype(int))
    return best_threshold


def print_calibration(title: str, before: dict, after: dict) -> None:
    print(f"\n{title}")
    print("| Probabilities | ECE | Brier | Log loss |")
    print("|---|---:|---:|---:|")
    for name, m in (("Before temperature scaling", before), ("After temperature scaling", after)):
        print(f"| {name} | {m['ece']:.4f} | {m['brier']:.4f} | {m['log_loss']:.4f} |")


def print_decisions(title: str, results: dict) -> None:
    print(f"\n{title}")
    print("| Decision rule | Threshold | Accuracy | Precision | Recall | F1 | TN | FP | FN | TP | Cost |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, m in results.items():
        print(
            f"| {name} | {m['threshold']:.4f} | {m['accuracy']:.4f} | {m['precision']:.4f} | "
            f"{m['recall']:.4f} | {m['f1']:.4f} | {m['tn']} | {m['fp']} | {m['fn']} | "
            f"{m['tp']} | {m['cost']} |"
        )


def calibrate_and_tune(bundle: Bundle, d: dict) -> dict:
    y = d["y_val"]
    logits = bundle.logits(d["x_val"])
    temperature = fit_temperature(logits, y)
    bundle.meta["temperature"] = temperature
    before_p = bundle.predict_proba(d["x_val"], calibrated=False)
    after_p = bundle.predict_proba(d["x_val"])
    before, after = calibration_metrics(y, before_p), calibration_metrics(y, after_p)
    threshold = choose_threshold(y, after_p)
    bundle.meta["threshold"] = threshold
    bundle.meta["threshold_objective"] = {
        "false_negative_cost": COST_FN,
        "false_positive_cost": COST_FP,
        "selected_on": "validation",
    }
    decisions = {
        "Default": decision_metrics(y, after_p, 0.5),
        "Tuned": decision_metrics(y, after_p, threshold),
    }
    print(f"Temperature fitted on validation set: {temperature:.4f}")
    print_calibration("Validation calibration (also used to fit the temperature)", before, after)
    print(f"\nThreshold objective: minimize {COST_FN} x false negatives + {COST_FP} x false positives.")
    print(f"Chosen validation threshold: {threshold:.4f}")
    theoretical = COST_FP / (COST_FP + COST_FN)
    print(f"Theoretical threshold for perfectly calibrated probabilities: {theoretical:.4f}")
    print_decisions("Validation decisions (calibrated probabilities)", decisions)
    return {"before": before, "after": after, "decisions": decisions}


def plot_training(history: dict):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    ax.plot(epochs, history["train_loss"], label="Train loss")
    ax.plot(epochs, history["val_loss"], label="Validation loss")
    ax.axvline(history["best_epoch"], color="black", linestyle="--", label=f"Best epoch {history['best_epoch']}")
    ax.set(xlabel="Epoch", ylabel="Binary cross-entropy", title="Training and early stopping")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_reliability(before: dict, after: dict, title: str = "Test set"):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharex=True, sharey=True)
    for ax, name, m, color in (
        (axes[0], "Before temperature scaling", before, "#d95f02"),
        (axes[1], "After temperature scaling", after, "#1b6ca8"),
    ):
        ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
        rows = m["bins"]
        ax.scatter(
            [r["predicted"] for r in rows],
            [r["observed"] for r in rows],
            s=[20 + 3 * r["count"] for r in rows],
            color=color,
            alpha=0.8,
            label="Nonempty bins (size = count)",
        )
        ax.plot([r["predicted"] for r in rows], [r["observed"] for r in rows], color=color, alpha=0.6)
        ax.set(
            xlim=(-0.02, 1.02),
            ylim=(-0.02, 1.02),
            xlabel="Mean predicted probability of malignant",
            title=f"{name}\nECE {m['ece']:.4f} | Brier {m['brier']:.4f}",
        )
        ax.legend(fontsize=8, loc="lower right")
    axes[0].set_ylabel("Observed fraction malignant")
    fig.suptitle(f"Reliability diagram: {title}")
    fig.tight_layout()
    return fig


def evaluate_test(bundle: Bundle, d: dict) -> dict:
    """The single held-out evaluation. All model choices are already frozen."""
    x, y = d["x_test"], d["y_test"]
    raw = bundle.predict_proba(x, calibrated=False)
    cal = bundle.predict_proba(x)
    before, after = calibration_metrics(y, raw), calibration_metrics(y, cal)
    decisions = {
        "Default": decision_metrics(y, cal, 0.5),
        "Tuned": decision_metrics(y, cal, bundle.meta["threshold"]),
    }
    result = {
        "roc_auc": float(roc_auc_score(y, cal)),
        "average_precision": float(average_precision_score(y, cal)),
        "before": before,
        "after": after,
        "decisions": decisions,
    }
    print(f"Test ROC-AUC: {result['roc_auc']:.4f} | Test average precision: {result['average_precision']:.4f}")
    print_calibration("Test calibration", before, after)
    print_decisions("Test decisions (calibrated probabilities)", decisions)
    bundle.meta["test_metrics"] = {
        "roc_auc": result["roc_auc"],
        "average_precision": result["average_precision"],
        "ece_before": before["ece"],
        "ece_after": after["ece"],
        "brier_before": before["brier"],
        "brier_after": after["brier"],
        "tuned": decisions["Tuned"],
    }
    return result


def psi(reference: np.ndarray, current: np.ndarray, edges: np.ndarray | None = None) -> float:
    reference = np.asarray(reference, dtype=np.float64)
    current = np.asarray(current, dtype=np.float64)
    if edges is None:
        inner = np.unique(np.quantile(reference, [0.2, 0.4, 0.6, 0.8]))
        edges = np.concatenate([[-np.inf], inner, [np.inf]])
    e = np.histogram(reference, bins=edges)[0].astype(np.float64) + 0.5
    a = np.histogram(current, bins=edges)[0].astype(np.float64) + 0.5
    e /= e.sum()
    a /= a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def drift_row(name: str, reference: np.ndarray, current: np.ndarray, n_tests: int, prediction=False) -> dict:
    edges = np.linspace(0, 1, 6) if prediction else None
    value = psi(reference, current, edges)
    test = ks_2samp(reference, current, method="asymp")
    pvalue = float(test.pvalue)
    adjusted = min(1.0, pvalue * n_tests)
    if value >= PSI_ALERT or adjusted < KS_ALPHA:
        status = "ALERT"
    elif value >= PSI_WARN:
        status = "WARN"
    else:
        status = "OK"
    return {
        "name": name,
        "psi": value,
        "ks": float(test.statistic),
        "ks_pvalue": pvalue,
        "ks_pvalue_bonferroni": adjusted,
        "status": status,
    }


def simulate_batches(bundle: Bundle, d: dict) -> dict:
    """Create simulated production batches from validation rows.

    The control batch is unchanged. The shifted batch imitates a measurement
    problem that lowers five size/shape measurements. Labels are kept, so this
    also damages the relationship between the recorded inputs and the labels.
    """
    base = d["x_val"].copy()
    shifted = base.copy()
    rng = np.random.default_rng(SEED)
    names = bundle.meta["feature_names"]
    for name in SHIFTED_FEATURES:
        i = names.index(name)
        shifted[:, i] += bundle.scale[i] * (-1.0 + rng.normal(0.0, 0.2, size=len(base)))
    shifted = np.maximum(shifted, 0.0)
    return {
        "Unshifted control (validation replay)": (base, d["y_val"].copy()),
        "Simulated shifted batch": (shifted, d["y_val"].copy()),
    }


def monitor(bundle: Bundle, d: dict, baseline: dict) -> tuple[dict, str]:
    batches = simulate_batches(bundle, d)
    ref_x = d["x_train"]
    ref_p = bundle.predict_proba(ref_x)
    names = bundle.meta["feature_names"]
    lines = [
        "## Monitoring report (simulated production batches)",
        "",
        "Reference: training data. The control batch replays the validation rows unchanged. "
        "The shifted batch is **simulated**: five measurements in those same rows were lowered "
        "by 1 training standard deviation, plus small Gaussian noise (SD 0.2). Labels were kept unchanged.",
        "",
        f"Rules (illustrative): **ALERT** if PSI >= {PSI_ALERT:.2f} or Bonferroni-adjusted KS p < {KS_ALPHA}; "
        f"**WARN** if PSI >= {PSI_WARN:.2f}; otherwise **OK**. "
        f"Delayed-label alert if Brier rises by >= {BRIER_INCREASE_ALERT:.2f} "
        f"or ECE rises by >= {ECE_INCREASE_ALERT:.2f} relative to validation.",
        "",
        "| Feature | Control PSI | Control KS | Control p (adj.) | Control status | Shifted PSI | Shifted KS | Shifted p (adj.) | Shifted status |",
        "|---|---:|---:|---:|---|---:|---:|---:|---|",
    ]
    report: dict = {}
    for batch_name, (x, y) in batches.items():
        p = bundle.predict_proba(x)
        features = [
            drift_row(name, ref_x[:, i], x[:, i], len(names))
            for i, name in enumerate(names)
        ]
        prediction = drift_row("predicted probability", ref_p, p, 1, prediction=True)
        cal = calibration_metrics(y, p)
        raw = calibration_metrics(y, bundle.predict_proba(x, calibrated=False))
        dec = decision_metrics(y, p, bundle.meta["threshold"])
        brier_increase = cal["brier"] - baseline["brier"]
        ece_increase = cal["ece"] - baseline["ece"]
        label_alert = brier_increase >= BRIER_INCREASE_ALERT or ece_increase >= ECE_INCREASE_ALERT
        report[batch_name] = {
            "rows": int(len(y)),
            "features": features,
            "prediction": prediction,
            "mean_probability": float(p.mean()),
            "positive_rate": float(np.mean(p >= bundle.meta["threshold"])),
            "ece": cal["ece"],
            "brier": cal["brier"],
            "ece_uncalibrated": raw["ece"],
            "brier_uncalibrated": raw["brier"],
            "ece_increase": ece_increase,
            "brier_increase": brier_increase,
            "calibration_status": "ALERT" if label_alert else "OK",
            "decision": dec,
            "roc_auc": float(roc_auc_score(y, p)),
            "feature_alerts": sum(r["status"] == "ALERT" for r in features),
            "feature_warnings": sum(r["status"] == "WARN" for r in features),
        }
    control, shifted = list(report.values())
    for a, b in zip(control["features"], shifted["features"]):
        lines.append(
            f"| {a['name']} | {a['psi']:.3f} | {a['ks']:.3f} | {a['ks_pvalue_bonferroni']:.3g} | {a['status']} | "
            f"{b['psi']:.3f} | {b['ks']:.3f} | {b['ks_pvalue_bonferroni']:.3g} | {b['status']} |"
        )
    a, b = control["prediction"], shifted["prediction"]
    lines.append(
        f"| **predicted probability** | {a['psi']:.3f} | {a['ks']:.3f} | {a['ks_pvalue_bonferroni']:.3g} | {a['status']} | "
        f"{b['psi']:.3f} | {b['ks']:.3f} | {b['ks_pvalue_bonferroni']:.3g} | {b['status']} |"
    )
    lines += [
        "",
        "### Prediction summary and delayed-label monitoring",
        "",
        f"Reference training data: mean predicted probability {float(ref_p.mean()):.4f}, "
        f"predicted malignant rate {float(np.mean(ref_p >= bundle.meta['threshold'])):.4f}.",
        f"Calibration baseline: calibrated validation ECE {baseline['ece']:.4f}, Brier {baseline['brier']:.4f}.",
        "",
        "| Batch | Rows | Feature alerts | Feature warnings | Mean probability | Predicted malignant rate | Prediction status | ECE | Brier | Change in Brier | Accuracy | Recall | F1 | Calibration status |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, r in report.items():
        dec = r["decision"]
        lines.append(
            f"| {name} | {r['rows']} | {r['feature_alerts']} | {r['feature_warnings']} | "
            f"{r['mean_probability']:.4f} | {r['positive_rate']:.4f} | {r['prediction']['status']} | "
            f"{r['ece']:.4f} | {r['brier']:.4f} | {r['brier_increase']:+.4f} | "
            f"{dec['accuracy']:.4f} | {dec['recall']:.4f} | {dec['f1']:.4f} | {r['calibration_status']} |"
        )
    lines += ["", "### Recommended action", ""]
    for name, r in report.items():
        alert = r["feature_alerts"] > 0 or r["prediction"]["status"] == "ALERT" or r["calibration_status"] == "ALERT"
        if alert:
            action = "Investigate the input pipeline and request a labelled audit sample; retrain only if the new data confirm degradation."
        elif r["feature_warnings"] > 0 or r["prediction"]["status"] == "WARN":
            action = "Keep serving and recheck the warnings on the next batch."
        else:
            action = "No alert; keep serving."
        lines.append(f"- **{name}:** {action}")
        r["action"] = action
    return report, "\n".join(lines)


def save_reload_and_serve(bundle: Bundle, d: dict, out: Path) -> dict:
    from fastapi.testclient import TestClient

    save_bundle(bundle, out)
    loaded = load_bundle(out)
    # Inference check on validation inputs; the test set is not scored again.
    x = d["x_val"]
    before = bundle.predict_proba(x)
    after = loaded.predict_proba(x)
    max_diff = float(np.max(np.abs(before - after)))
    labels_match = bool(np.array_equal(bundle.predict(x), loaded.predict(x)))
    np.testing.assert_allclose(after, before, rtol=0, atol=0)
    if not labels_match:
        raise RuntimeError("Reloaded labels differ")
    print("Saved: model.safetensors and metadata.json")
    print(f"Reload check on {len(x)} validation rows: max absolute probability difference = {max_diff:.1f}; labels identical = {labels_match}")

    names = bundle.meta["feature_names"]
    sample = {"features": {name: float(v) for name, v in zip(names, d["x_val"][0])}}
    with TestClient(create_app(out)) as client:
        health = client.get("/health")
        response = client.post("/predict", json=sample)
        missing = {"features": dict(sample["features"])}
        missing["features"].pop(names[0])
        invalid = client.post("/predict", json=missing)
    if health.status_code != 200 or response.status_code != 200 or invalid.status_code != 422:
        raise RuntimeError("Serving smoke test failed")
    body = response.json()
    # Single-row and batched float32 matrix operations can differ by tiny rounding errors.
    if not np.isclose(body["probability"], after[0], rtol=1e-5, atol=1e-6):
        raise RuntimeError("API probability differs from reloaded model")
    (out / "sample_request.json").write_text(json.dumps(sample, indent=2) + "\n", encoding="utf-8")
    print(f"GET /health -> {health.status_code} {json.dumps(health.json())}")
    print(f"POST /predict -> {response.status_code} {json.dumps(body)}")
    print(f"POST /predict with a missing feature -> {invalid.status_code} (expected 422)")
    return {
        "max_abs_difference": max_diff,
        "labels_identical": labels_match,
        "health_status": health.status_code,
        "predict_status": response.status_code,
        "invalid_status": invalid.status_code,
        "response": body,
    }


def save_report(out: Path, report: dict) -> None:
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_ARTIFACTS, help="directory for generated artifacts")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    set_seed()

    print("=== 1. Data split ===")
    d = prepare_data()
    print_splits(d)
    print("\n=== 2. Training with early stopping ===")
    bundle, history = train(d, out)
    print("\n=== 3. Calibration and threshold selection (validation only) ===")
    validation = calibrate_and_tune(bundle, d)
    print("\n=== 4. Final test evaluation (once) ===")
    test = evaluate_test(bundle, d)
    print("\n=== 5. Drift monitoring (simulated) ===")
    monitoring, markdown = monitor(bundle, d, validation["after"])
    print(markdown)
    (out / "monitoring.md").write_text(markdown + "\n", encoding="utf-8")
    print("\n=== 6. Save, reload and serve ===")
    serving = save_reload_and_serve(bundle, d, out)

    for filename, fig in (
        ("training_curve.png", plot_training(history)),
        ("reliability.png", plot_reliability(test["before"], test["after"])),
    ):
        fig.savefig(out / filename, dpi=120)
        plt.close(fig)
    save_report(out, {
        "history": history,
        "temperature": bundle.meta["temperature"],
        "threshold": bundle.meta["threshold"],
        "validation": validation,
        "test": test,
        "monitoring": monitoring,
        "serving": serving,
    })
    print(f"\nFinished in {time.perf_counter() - start:.1f} s.")


if __name__ == "__main__":
    main()
