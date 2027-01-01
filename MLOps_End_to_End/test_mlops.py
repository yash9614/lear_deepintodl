"""Tests for checkpoints, reload equivalence, drift metrics and the FastAPI service.
Run from the repository root: python -m pytest MLOps_End_to_End -q
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline
from serve import create_app, load_bundle, save_bundle


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    out = tmp_path_factory.mktemp("mlops")
    pipeline.set_seed()
    d = pipeline.prepare_data()
    with contextlib.redirect_stdout(io.StringIO()):
        bundle, history = pipeline.train(d, out)
        validation = pipeline.calibrate_and_tune(bundle, d)
    save_bundle(bundle, out)
    return {"out": out, "d": d, "bundle": bundle, "history": history, "validation": validation}


@pytest.fixture()
def payload(trained):
    d = trained["d"]
    row = d["x_val"][int(np.argmax(d["y_val"]))]
    return {"features": {name: float(v) for name, v in zip(d["feature_names"], row)}}


@pytest.fixture()
def client(trained):
    with TestClient(create_app(trained["out"])) as c:
        yield c


def test_splits_are_disjoint_and_preprocessing_uses_train_only(trained):
    d = trained["d"]
    ids = d["indices"]
    sets = {k: set(v.tolist()) for k, v in ids.items()}
    assert not sets["train"] & sets["val"]
    assert not sets["train"] & sets["test"]
    assert not sets["val"] & sets["test"]
    assert sum(len(v) for v in sets.values()) == 569
    np.testing.assert_allclose(d["mean"], d["x_train"].mean(axis=0))
    np.testing.assert_allclose(d["scale"], d["x_train"].std(axis=0))


def test_best_checkpoint_is_restored(trained):
    h, bundle = trained["history"], trained["bundle"]
    assert h["best_epoch"] == int(np.argmin(h["val_loss"])) + 1
    assert h["stopped_epoch"] == min(pipeline.MAX_EPOCHS, h["best_epoch"] + pipeline.PATIENCE)
    ckpt = torch.load(trained["out"] / "best_checkpoint.pt", map_location="cpu", weights_only=True)
    assert ckpt["epoch"] == h["best_epoch"]
    for name, value in bundle.model.state_dict().items():
        assert torch.equal(value, ckpt["state_dict"][name])
    assert not bundle.model.training


def test_reload_predictions_and_metadata_match(trained):
    original, d = trained["bundle"], trained["d"]
    loaded = load_bundle(trained["out"])
    x = d["x_val"]
    np.testing.assert_array_equal(loaded.predict_proba(x), original.predict_proba(x))
    np.testing.assert_array_equal(loaded.predict(x), original.predict(x))
    np.testing.assert_array_equal(loaded.mean, original.mean)
    np.testing.assert_array_equal(loaded.scale, original.scale)
    meta = json.loads((trained["out"] / "metadata.json").read_text(encoding="utf-8"))
    assert meta["feature_names"] == d["feature_names"]
    assert meta["temperature"] == original.meta["temperature"] > 0
    assert meta["threshold"] == original.meta["threshold"]
    for package in ("torch", "numpy", "scikit-learn", "fastapi", "pydantic"):
        assert package in meta["versions"]


def test_mismatched_weights_are_rejected(trained, tmp_path):
    for name in ("model.safetensors", "metadata.json"):
        (tmp_path / name).write_bytes((trained["out"] / name).read_bytes())
    meta_path = tmp_path / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["weights_sha256"] = "0" * 64
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        load_bundle(tmp_path)


def test_threshold_minimizes_validation_cost(trained):
    d, bundle = trained["d"], trained["bundle"]
    p = bundle.predict_proba(d["x_val"])
    y = d["y_val"]
    chosen = pipeline.decision_metrics(y, p, bundle.meta["threshold"])["cost"]
    assert chosen == min(
        pipeline.decision_metrics(y, p, float(t))["cost"] for t in np.concatenate([[0.0, 0.5, 1.0], p])
    )


def test_drift_monitor_distinguishes_simulated_shift(trained):
    bundle, d = trained["bundle"], trained["d"]
    x = d["x_train"][:, 0]
    assert pipeline.psi(x, x) == pytest.approx(0.0)
    report, markdown = pipeline.monitor(bundle, d, trained["validation"]["after"])
    control, shifted = report.values()
    assert "simulated" in markdown
    assert control["feature_alerts"] == 0
    alerted = {r["name"] for r in shifted["features"] if r["status"] == "ALERT"}
    assert set(pipeline.SHIFTED_FEATURES) <= alerted
    assert shifted["brier"] > control["brier"]


def test_health_and_predict(client, trained, payload):
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["n_features"] == 30

    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    bundle = trained["bundle"]
    names = bundle.meta["feature_names"]
    x = np.array([[payload["features"][n] for n in names]])
    expected = float(bundle.predict_proba(x)[0])
    assert body["probability"] == pytest.approx(expected, abs=1e-12)
    assert 0 <= body["probability"] <= 1
    assert body["label"] == int(expected >= bundle.meta["threshold"])
    assert body["label_name"] == ("malignant" if body["label"] else "benign")
    assert body["threshold"] == bundle.meta["threshold"]
    assert body["model_version"] == bundle.meta["model_version"]

    reversed_payload = {"features": dict(reversed(list(payload["features"].items())))}
    assert client.post("/predict", json=reversed_payload).json() == body


@pytest.mark.parametrize(
    "change",
    ["missing", "extra", "negative", "string", "boolean", "null", "list", "extra_top", "huge"],
)
def test_invalid_requests_return_422(client, trained, payload, change):
    bad = copy.deepcopy(payload)
    name = trained["d"]["feature_names"][0]
    if change == "missing":
        del bad["features"][name]
    elif change == "extra":
        bad["features"]["unknown feature"] = 1.0
    elif change == "extra_top":
        bad["unexpected"] = True
    elif change == "list":
        bad["features"] = list(bad["features"].values())
    else:
        bad["features"][name] = {
            "negative": -1.0,
            "string": "1.0",
            "boolean": True,
            "null": None,
            "huge": 1e300,
        }[change]
    assert client.post("/predict", json=bad).status_code == 422


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_nonfinite_values_return_422(client, trained, payload, token):
    name = trained["d"]["feature_names"][0]
    payload["features"][name] = "REPLACE"
    raw = json.dumps(payload).replace('"REPLACE"', token)
    response = client.post("/predict", content=raw, headers={"Content-Type": "application/json"})
    assert response.status_code == 422


def test_out_of_range_input_is_flagged(client, trained, payload):
    name = trained["d"]["feature_names"][0]
    payload["features"][name] = trained["bundle"].meta["training_max"][0] + 1.0
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert name in response.json()["out_of_training_range"]


def test_openapi_includes_prediction_schema(client):
    spec = client.get("/openapi.json").json()
    assert "/predict" in spec["paths"]
    assert "/health" in spec["paths"]
    assert "Features" in spec["components"]["schemas"]


def test_service_fails_to_start_without_artifacts(tmp_path):
    with pytest.raises(FileNotFoundError):
        with TestClient(create_app(tmp_path)):
            pass
