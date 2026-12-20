# Production MLOps for Deep Learning

<!-- nav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · [Roadmap Phase 9](../ROADMAP.md#phase-9-evaluation-deployment-and-mlops-basics)
<!-- /nav -->

Extends the deployment basics already in the repo toward production concerns.

## Serving

| Option | Good for |
|--------|----------|
| FastAPI + Uvicorn | Custom APIs, low latency control |
| TorchServe / BentoML / Triton | Higher throughput, batching, multi-model |
| Cloud managed (SageMaker, Vertex, Azure ML) | Less infrastructure work |

**Essentials**
- Version the model together with its preprocessing (tokenizer, scaler, mean/std).
- Validate inputs and return clear errors.
- Support batching for throughput.
- Expose a health check and metrics endpoint.

## Monitoring and Drift

Track at least:
- Prediction distribution and confidence.
- Input feature statistics (mean, missing rate, category frequencies).
- Latency and error rate.
- Business metric when available (click-through, conversion, etc.).

**Data drift**: input distribution shifts.  
**Concept drift**: relationship between inputs and target changes.

Simple detectors: Population Stability Index (PSI), Kolmogorov–Smirnov tests, or monitoring embedding distances for text/vision models.

## Reproducibility and Pipelines

- Pin dependency versions.
- Log hyperparameters, data version, code commit, and random seed.
- Prefer a pipeline tool (even a simple Makefile or a lightweight orchestrator) over ad-hoc scripts for repeated training.
- Store model artifacts in a registry with metadata.

## Feature Stores (High Level)

A feature store provides consistent feature computation for training and serving, reducing training–serving skew. Useful when many models share features. Not required for every project; start without one if the feature set is small and stable.

## Practical Checklist for a Small Production Service

- [ ] Model + preprocessing packaged together
- [ ] Input validation
- [ ] Logging of requests and predictions (sampled)
- [ ] Latency and error metrics
- [ ] Simple drift check on key inputs
- [ ] Ability to roll back to a previous model version
- [ ] Load test under expected traffic

## Interview angles

- What is training–serving skew and how do you prevent it?
- How would you detect that a deployed model’s performance is degrading?
- What metrics would you monitor for a recommendation model vs a fraud model?
- Why version the preprocessing together with the model?

## Related material

- [INDUSTRY_PRACTICAL_PATTERNS.md](../Krish_Naik_Bootcamp_DL/INDUSTRY_PRACTICAL_PATTERNS.md)
- [concepts_code/13_save_load_and_deploy_basics.py](../concepts_code/13_save_load_and_deploy_basics.py)
- [Cheat sheet §23](./DL_CONCEPTS_CHEATSHEET.md#23-saving-loading-and-deployment-basics)
- Streamlit apps in [Krish_Naik_Bootcamp_DL](../Krish_Naik_Bootcamp_DL/)

Last updated: 2026-12-21
