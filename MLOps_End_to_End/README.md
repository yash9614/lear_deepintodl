# End-to-end production MLOps example

<!-- nav -->
**[← Back to README](../README.md)** · [Roadmap Phase 9](../ROADMAP.md#phase-9-evaluation-deployment-and-mlops-basics) · [Production checklist](../docs/PRODUCTION_CHECKLIST.md)
<!-- /nav -->

A single CPU-only walkthrough for [Phase 9](../ROADMAP.md#phase-9-evaluation-deployment-and-mlops-basics): train a small PyTorch MLP with early stopping, calibrate it, tune its decision threshold, monitor a **simulated** distribution shift, save and reload the complete bundle, and serve it with FastAPI.

Start with the executed notebook [MLOps_End_to_End.ipynb](MLOps_End_to_End.ipynb), which includes the training curve and the reliability diagram before and after calibration. The notebook and the script call the same code.

| File | Purpose |
|---|---|
| [pipeline.py](pipeline.py) | Data splits, training, calibration, threshold tuning, test evaluation and monitoring |
| [serve.py](serve.py) | Safe saving and loading, FastAPI `/predict` and `/health` |
| [MLOps_End_to_End.ipynb](MLOps_End_to_End.ipynb) | Executed narrative walkthrough with plots |
| [test_mlops.py](test_mlops.py) | Tests for splits, checkpoints, reload equivalence, drift and API validation |
| [requirements.txt](requirements.txt) | Pinned dependencies |

## Run it

Python 3.12 or newer. From the repository root:

```bash
uv sync --extra core --extra notebooks --extra mlops
uv run --extra core --extra mlops python MLOps_End_to_End/pipeline.py
uv run --extra core --extra mlops python -m pytest MLOps_End_to_End -q
```

Or with pip, inside a virtual environment:

```bash
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r MLOps_End_to_End/requirements.txt
python MLOps_End_to_End/pipeline.py
python -m pytest MLOps_End_to_End -q
```

The dataset ships with scikit-learn, so nothing else is downloaded. Seed 42 is fixed. Use `--out /some/directory` to write artifacts elsewhere; if that directory feeds the server, set `MLOPS_ARTIFACTS` to the same directory.

To run the notebook, open it from this folder with Jupyter and run all cells from top to bottom.

## What happens, in order

1. **Split and preprocess.** Stratified 60/20/20 train, validation and test split of scikit-learn's breast cancer dataset. Malignant is the positive class. The standardization statistics come from the training set only.
2. **Train.** A 30 → 32 → 16 → 1 MLP is trained with AdamW. Every improvement in validation loss saves the `state_dict` checkpoint; after 15 epochs without improvement, training stops and the best checkpoint is restored with `weights_only=True`.
3. **Calibrate and tune on validation data.** Fit one temperature by minimizing validation log loss. Then choose the threshold that minimizes an illustrative cost: **5 per false negative + 1 per false positive**.
4. **Test once.** With the model, temperature and threshold frozen, compute the test metrics, including the reliability diagram, ECE and Brier score.
5. **Monitor.** Compare the training reference with two offline monitoring batches. The control replays validation data. The other batch has a **simulated** shift; it is not real production data.
6. **Export and serve.** Save weights and preprocessing as `model.safetensors`, and temperature, threshold, feature names, versions and other metadata as `metadata.json`. Reload, compare predictions, and call the API in-process.

ECE uses 10 equal-width bins over the predicted probability of malignant. The Brier score is the mean of $(p-y)^2$. Lower is better for both.

## Recorded results

All numbers below come from a run of `pipeline.py` with the versions listed at the end of this section.

Dataset: scikit-learn breast cancer, 30 features; positive class = malignant

| Split | Rows | Malignant | Benign |
|---|---:|---:|---:|
| train | 341 | 127 | 214 |
| val | 114 | 43 | 71 |
| test | 114 | 42 | 72 |

Training stopped early at epoch **30**. The restored checkpoint is from epoch **15**, with validation loss **0.0441**; the last epoch had validation loss **0.0556**.

Temperature fitted on validation set: 0.7882

Validation calibration (also used to fit the temperature)

| Probabilities | ECE | Brier | Log loss |
|---|---:|---:|---:|
| Before temperature scaling | 0.0277 | 0.0135 | 0.0441 |
| After temperature scaling | 0.0260 | 0.0137 | 0.0425 |

Threshold objective: minimize 5 x false negatives + 1 x false positives.
Chosen validation threshold: 0.1320
Theoretical threshold for perfectly calibrated probabilities: 0.1667

Validation decisions (calibrated probabilities)

| Decision rule | Threshold | Accuracy | Precision | Recall | F1 | TN | FP | FN | TP | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Default | 0.5000 | 0.9825 | 1.0000 | 0.9535 | 0.9762 | 71 | 0 | 2 | 41 | 10 |
| Tuned | 0.1320 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 71 | 0 | 0 | 43 | 0 |

### Test set

Test ROC-AUC: 0.9858 | Test average precision: 0.9839

Test calibration

| Probabilities | ECE | Brier | Log loss |
|---|---:|---:|---:|
| Before temperature scaling | 0.0234 | 0.0234 | 0.1037 |
| After temperature scaling | 0.0222 | 0.0237 | 0.1188 |

Test decisions (calibrated probabilities)

| Decision rule | Threshold | Accuracy | Precision | Recall | F1 | TN | FP | FN | TP | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Default | 0.5000 | 0.9737 | 1.0000 | 0.9286 | 0.9630 | 72 | 0 | 3 | 39 | 15 |
| Tuned | 0.1320 | 0.9825 | 1.0000 | 0.9524 | 0.9756 | 72 | 0 | 2 | 40 | 10 |

**Interpretation:** temperature scaling minimized validation log loss, but it did not improve every test metric. Test ECE fell slightly, whereas test Brier score and log loss rose. Report both sides and do not retune on the test set. The tuned threshold reduced test cost compared with 0.5 by catching one more malignant case.

### Drift monitoring

The shifted batch below is **simulated**. Only the features with a warning or alert, plus the prediction distribution, are shown here; the executed notebook contains all 30 features.

Reference: training data. The control batch replays the validation rows unchanged. The shifted batch is **simulated**: five measurements in those same rows were lowered by 1 training standard deviation, plus small Gaussian noise (SD 0.2). Labels were kept unchanged.

Rules (illustrative): **ALERT** if PSI >= 0.25 or Bonferroni-adjusted KS p < 0.01; **WARN** if PSI >= 0.10; otherwise **OK**. Delayed-label alert if Brier rises by >= 0.05 or ECE rises by >= 0.10 relative to validation.

| Feature | Control PSI | Control KS | Control p (adj.) | Control status | Shifted PSI | Shifted KS | Shifted p (adj.) | Shifted status |
|---|---:|---:|---:|---|---:|---:|---:|---|
| mean radius | 0.048 | 0.073 | 1 | OK | 1.068 | 0.508 | 2.09e-19 | ALERT |
| mean perimeter | 0.027 | 0.073 | 1 | OK | 1.148 | 0.520 | 1.91e-20 | ALERT |
| mean concavity | 0.038 | 0.087 | 1 | OK | 0.958 | 0.523 | 1.01e-20 | ALERT |
| worst radius | 0.016 | 0.067 | 1 | OK | 1.120 | 0.544 | 1.4e-22 | ALERT |
| worst concave points | 0.067 | 0.084 | 1 | OK | 0.672 | 0.456 | 3.51e-15 | ALERT |
| **predicted probability** | 0.035 | 0.140 | 0.0659 | OK | 0.028 | 0.265 | 8.93e-06 | ALERT |

#### Prediction summary and delayed-label monitoring

Reference training data: mean predicted probability 0.3696, predicted malignant rate 0.3754.
Calibration baseline: calibrated validation ECE 0.0260, Brier 0.0137.

| Batch | Rows | Feature alerts | Feature warnings | Mean probability | Predicted malignant rate | Prediction status | ECE | Brier | Change in Brier | Accuracy | Recall | F1 | Calibration status |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| Unshifted control (validation replay) | 114 | 0 | 0 | 0.3552 | 0.3772 | OK | 0.0260 | 0.0137 | +0.0000 | 1.0000 | 1.0000 | 1.0000 | OK |
| Simulated shifted batch | 114 | 5 | 0 | 0.2944 | 0.3158 | ALERT | 0.0828 | 0.0765 | +0.0628 | 0.9386 | 0.8372 | 0.9114 | ALERT |

#### Recommended action

- **Unshifted control (validation replay):** No alert; keep serving.
- **Simulated shifted batch:** Investigate the input pipeline and request a labelled audit sample; retrain only if the new data confirm degradation.

Prediction PSI stayed low even on the shifted batch because most probabilities remained in the same outer bins, while KS detected the change. Input and prediction drift are available immediately; calibration and accuracy require labels.

### Save, reload and serving smoke test

The full checkpoint comparison and API validation tests are in [test_mlops.py](test_mlops.py).

```text
Saved: model.safetensors and metadata.json
Reload check on 114 validation rows: max absolute probability difference = 0.0; labels identical = True
GET /health -> 200 {"status": "ok", "model_version": "breast-cancer-mlp-v1", "n_features": 30}
POST /predict -> 200 {"probability": 0.0005351255506247091, "label": 0, "label_name": "benign", "threshold": 0.13195036106049537, "model_version": "breast-cancer-mlp-v1", "out_of_training_range": []}
POST /predict with a missing feature -> 422 (expected 422)
```

Finished in 1.5 s. This is the measured time on the machine that recorded these results and will vary by hardware.

Versions: torch 2.16.0+cpu, numpy 2.6.0, scikit-learn 1.10.0, scipy 1.18.1, safetensors 0.8.0, fastapi 0.170.9, pydantic 2.14.4, python 3.13.5.

## Serve the saved model

After running the pipeline, from `MLOps_End_to_End/`:

```bash
uvicorn serve:app --host 127.0.0.1 --port 8000
```

In another terminal in the same folder (macOS or Linux):

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  --data @artifacts/sample_request.json
```

Open `http://127.0.0.1:8000/docs` for the interactive API, which also works on Windows. The request is `{"features": {"mean radius": 14.0, ...}}` and must contain all 30 named features; `artifacts/sample_request.json` gives a complete example. Named features avoid depending on the order of a JSON object.

The response contains the calibrated probability of malignant, a label (1 = malignant, 0 = benign), the threshold and the model version. Pydantic v2 rejects missing features, unknown fields, strings, booleans, negative values and non-finite values with HTTP 422. Finite values outside the training range are accepted and listed in `out_of_training_range`, unless they are too large for float32.

Generated files live in `MLOps_End_to_End/artifacts/` and are git-ignored. No dataset or model file needs to be committed.

## Going to real production

This is a local teaching service. A real deployment would add:

- **Batching:** dynamic batching of concurrent requests, request-size limits, timeouts and load testing.
- **Authentication:** user and service authentication, authorization, TLS and rate limiting.
- **Model registry:** versioned model and preprocessing bundles, approval stages, and rollback to a previous version.
- **Logging:** request IDs, model version, latency, errors and aggregated input and prediction statistics, while protecting sensitive data.
- **Retraining triggers:** retraining or investigation after persistent drift or degraded metrics on delayed labels, followed by comparison with the current model and a shadow or canary rollout.

## Limitations

- This is an educational example, not a medical device.
- The dataset is small. Early stopping, calibration and threshold selection use the same validation set; with more data, separate these steps or use cross-validation.
- Costs and alert thresholds are illustrative. Choose them from the actual application and tune alert thresholds on representative historical batches.
- The monitoring control replays validation data, which also defined the calibration baseline. Real stable traffic will show sampling variation.
- Drift does not always mean the model has become worse. Check delayed labels before retraining.

Related reading: [Production MLOps](../docs/PRODUCTION_MLOPS.md) · [Production checklist](../docs/PRODUCTION_CHECKLIST.md) · [Evaluation beyond accuracy](../docs/EVALUATION_BEYOND_ACCURACY.md) · [End-to-end case studies](../docs/END_TO_END_CASE_STUDIES.md)
