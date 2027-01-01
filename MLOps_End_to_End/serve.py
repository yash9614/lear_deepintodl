"""Save, load and serve the MLOps example. Run from this folder:
    uvicorn serve:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
from contextlib import asynccontextmanager
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, create_model
from safetensors.torch import load_file, save_file
from torch import nn

HERE = Path(__file__).resolve().parent
DEFAULT_ARTIFACTS = HERE / "artifacts"
FORMAT_VERSION = 1


class MLP(nn.Module):
    def __init__(self, n_features: int, hidden: tuple[int, ...] | list[int] = (32, 16)):
        super().__init__()
        layers: list[nn.Module] = []
        prev = n_features
        for width in hidden:
            layers += [nn.Linear(prev, width), nn.ReLU()]
            prev = width
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def sigmoid(logits: np.ndarray) -> np.ndarray:
    return torch.sigmoid(torch.as_tensor(logits, dtype=torch.float64)).numpy()


@dataclass
class Bundle:
    model: MLP
    mean: np.ndarray
    scale: np.ndarray
    meta: dict

    def logits(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        n = len(self.meta["feature_names"])
        if x.ndim != 2 or x.shape[1] != n:
            raise ValueError(f"Expected an array with shape (n_rows, {n}), got {x.shape}")
        if not np.isfinite(x).all():
            raise ValueError("Features must be finite")
        z = torch.tensor((x - self.mean) / self.scale, dtype=torch.float32)
        self.model.eval()
        with torch.inference_mode():
            return self.model(z).numpy().astype(np.float64)

    def predict_proba(self, x: np.ndarray, calibrated: bool = True) -> np.ndarray:
        logits = self.logits(x)
        return sigmoid(logits / self.meta["temperature"]) if calibrated else sigmoid(logits)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return (self.predict_proba(x) >= self.meta["threshold"]).astype(int)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_bundle(bundle: Bundle, directory: Path) -> None:
    """Weights and preprocessing go into safetensors; everything else is plain JSON."""
    directory.mkdir(parents=True, exist_ok=True)
    tensors = {
        f"model.{name}": value.detach().cpu().contiguous().clone()
        for name, value in bundle.model.state_dict().items()
    }
    tensors["preprocessing.mean"] = torch.tensor(bundle.mean, dtype=torch.float64)
    tensors["preprocessing.scale"] = torch.tensor(bundle.scale, dtype=torch.float64)
    weights = directory / "model.safetensors"
    save_file(tensors, str(weights))
    versions = {
        name: version(name)
        for name in ("torch", "numpy", "scikit-learn", "scipy", "safetensors", "fastapi", "pydantic")
    }
    versions["python"] = platform.python_version()
    bundle.meta.update(
        format_version=FORMAT_VERSION,
        versions=versions,
        weights_sha256=sha256(weights),
    )
    (directory / "metadata.json").write_text(
        json.dumps(bundle.meta, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def load_bundle(directory: Path = DEFAULT_ARTIFACTS) -> Bundle:
    directory = Path(directory)
    meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if meta.get("format_version") != FORMAT_VERSION:
        raise ValueError("Unsupported artifact format version")
    weights = directory / "model.safetensors"
    if sha256(weights) != meta["weights_sha256"]:
        raise ValueError("model.safetensors does not match metadata.json")
    tensors = load_file(str(weights), device="cpu")
    names = meta["feature_names"]
    mean = tensors.pop("preprocessing.mean").numpy().astype(np.float64)
    scale = tensors.pop("preprocessing.scale").numpy().astype(np.float64)
    if mean.shape != (len(names),) or scale.shape != (len(names),):
        raise ValueError("Preprocessing shape does not match the feature list")
    if not (np.isfinite(mean).all() and np.isfinite(scale).all() and (scale > 0).all()):
        raise ValueError("Invalid preprocessing parameters")
    temperature, threshold = meta["temperature"], meta["threshold"]
    if not (math.isfinite(temperature) and temperature > 0 and 0 <= threshold <= 1):
        raise ValueError("Invalid temperature or threshold")
    model = MLP(len(names), meta["hidden_layers"])
    state = {name.removeprefix("model."): value for name, value in tensors.items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    return Bundle(model=model, mean=mean, scale=scale, meta=meta)


STRICT = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


class PredictResponse(BaseModel):
    probability: float = Field(ge=0, le=1, description="Calibrated probability of malignant")
    label: int
    label_name: str
    threshold: float
    model_version: str
    out_of_training_range: list[str]


def make_request_model(bundle: Bundle) -> type[BaseModel]:
    fields = {}
    for i, name in enumerate(bundle.meta["feature_names"]):
        fields[f"feature_{i}"] = (float, Field(alias=name, ge=0, description="Nonnegative measurement"))
    feature_model = create_model("Features", __config__=STRICT, **fields)
    return create_model("PredictRequest", __config__=STRICT, features=(feature_model, ...))


def create_app(artifact_dir: Path | None = None) -> FastAPI:
    directory = Path(artifact_dir) if artifact_dir is not None else None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        source = directory or Path(os.environ.get("MLOPS_ARTIFACTS", DEFAULT_ARTIFACTS))
        bundle = load_bundle(source)
        request_model = make_request_model(bundle)

        def predict(request):
            values = request.features.model_dump(by_alias=True)
            names = bundle.meta["feature_names"]
            x = np.array([[values[name] for name in names]], dtype=np.float64)
            # Very large finite numbers can overflow the model's float32 arithmetic.
            with np.errstate(over="ignore", invalid="ignore"):
                z = ((x - bundle.mean) / bundle.scale).astype(np.float32)
            if not np.isfinite(z).all():
                return JSONResponse(
                    status_code=422,
                    content={"detail": "One or more feature values are too large."},
                )
            probability = float(bundle.predict_proba(x)[0])
            threshold = float(bundle.meta["threshold"])
            label = int(probability >= threshold)
            low = bundle.meta["training_min"]
            high = bundle.meta["training_max"]
            outside = [
                name for i, name in enumerate(names)
                if x[0, i] < low[i] or x[0, i] > high[i]
            ]
            return PredictResponse(
                probability=probability,
                label=label,
                label_name=bundle.meta["labels"][str(label)],
                threshold=threshold,
                model_version=bundle.meta["model_version"],
                out_of_training_range=outside,
            )

        predict.__annotations__["request"] = request_model
        app.add_api_route(
            "/predict", predict, methods=["POST"], response_model=PredictResponse
        )
        app.state.bundle = bundle
        yield
        app.state.bundle = None

    app = FastAPI(title="MLOps example: breast cancer classifier", lifespan=lifespan)
    app.state.bundle = None

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        # Do not echo the rejected input: NaN and infinity cannot be encoded as JSON.
        detail = [
            {"type": err["type"], "loc": list(err["loc"]), "msg": err["msg"]}
            for err in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": detail})

    @app.get("/health")
    def health():
        bundle = app.state.bundle
        if bundle is None:
            return JSONResponse(status_code=503, content={"status": "unavailable"})
        return {
            "status": "ok",
            "model_version": bundle.meta["model_version"],
            "n_features": len(bundle.meta["feature_names"]),
        }

    return app


app = create_app()
