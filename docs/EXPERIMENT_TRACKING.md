# Experiment Tracking with MLflow

<!-- nav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · [Roadmap Phase 9](../ROADMAP.md#phase-9-evaluation-deployment-and-mlops-basics)
<!-- /nav -->

Tracking records, for every training run, **what you set** (parameters), **what happened** (metrics over time), and **what came out** (artifacts and the model). Without it, comparing "lr 0.001 vs 0.01" means scrolling through notebook outputs and hoping you remember which run was which.

This repo uses [MLflow](https://mlflow.org/), which is open source and runs locally with no account. Install it with the root environment file: `uv sync --extra notebooks --extra tracking` (see the [README setup](README_DETAILED.md#setup)).

## Where tracking is wired in

| Place | What is logged |
|---|---|
| [Neural networks clean solution](../NeuralNetworks_PyTorch_Exercise/Neural_Networks_PyTorch_Solutions_Clean.ipynb) (cells added at the end) | Three runs of the habitat threat detector with lr 0.001, 0.01 and 0.1: params, train loss per epoch, test accuracy, confusion matrix, model |
| [LoRA instruction-tuning lab](../LLM_PEFT_Exercise/lora_instruction_tuning.py) and its [solution notebook](../LLM_PEFT_Exercise/LoRA_Instruction_Tuning_Solutions.ipynb) | LoRA config, trainable parameters, loss per epoch, held-out perplexity and exact match before and after, predictions file, adapter |
| [Capstone spam classifier](../Capstone_Spam_LoRA/README.md) | One run per model (TF-IDF baseline, frozen DistilBERT, DistilBERT + LoRA): threshold, accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix, artifacts |

## Local store: SQLite, not `./mlruns`

Older MLflow tutorials log to a folder called `mlruns/`. In MLflow 3.x the filesystem store is in **maintenance mode**: with MLflow 3.19, `mlflow.set_tracking_uri("file:///.../mlruns")` raises an error unless `MLFLOW_ALLOW_FILE_STORE=true` is set. This repo therefore uses a local SQLite database:

```python
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")   # a file in the repo root, created on first use
mlflow.set_experiment("habitat-threat-detector")
```

`.gitignore` excludes `mlflow.db`, `mlruns/` and `mlartifacts/`, so runs stay on your machine.

## The logging pattern

```python
with mlflow.start_run(run_name="lr=0.01"):
    mlflow.log_params({"lr": 0.01, "epochs": 20, "batch_size": 16, "seed": 42})
    for epoch in range(20):
        loss = train_one_epoch(...)
        mlflow.log_metric("train_loss", loss, step=epoch)
    mlflow.log_metric("test_accuracy", acc)
    mlflow.log_dict({"confusion_matrix": cm.tolist()}, "confusion_matrix.json")  # artifact
    mlflow.pytorch.log_model(model, name="model", serialization_format="pickle")
```

- **Params** are strings fixed before the run: learning rate, batch size, architecture, seed, LoRA rank.
- **Metrics** are numbers, optionally with a `step` so the UI draws a curve.
- **Artifacts** are files: plots, confusion matrices, prediction files, configs.
- **Models**: MLflow 3 defaults to the `pt2` format, which needs an `input_example`. The notebooks pass `serialization_format="pickle"`, which saves the module directly. Only load pickled models from runs you trust.

## Compare runs in the UI

From the repo root:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open http://127.0.0.1:5000, pick an experiment, select several runs and use **Compare** to see parameters and metrics side by side, or chart a metric against a parameter.

From Python:

```python
runs = mlflow.search_runs(experiment_names=["habitat-threat-detector"])
runs[["tags.mlflow.runName", "params.lr", "metrics.test_accuracy"]]
```

## Habits worth building

1. Log the seed and the data split, or two runs are not comparable.
2. Give runs names that say what changed (`lr=0.01`, `lora-r8`).
3. Log the metric you actually care about (F1 for spam, not only accuracy).
4. Save the model or adapter with the run that produced it.
5. Write the conclusion in the run notes or your own notes: what changed, what happened.

## Weights & Biases alternative

Weights & Biases (W&B) is a hosted tracking service with a similar API: `wandb.init(project=..., config=...)`, `wandb.log({"loss": loss})`, `wandb.log_artifact(...)`. Its dashboards and sharing are convenient for teams, but it needs an account and sends run data to W&B's servers unless you self-host. For a personal study repo, local MLflow gives the same core habit (params, metrics, artifacts, comparison) for free and offline. `.gitignore` already excludes `wandb/` if you try it.

<!-- footnav -->
**[← Back to README](../README.md)** · [Docs map](./README.md)
<!-- /footnav -->
