# Production Checklist: What Breaks in Production

<!-- nav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · [Production MLOps](./PRODUCTION_MLOPS.md) · [Roadmap Phase 9](../ROADMAP.md#phase-9-evaluation-deployment-and-mlops-basics)
<!-- /nav -->

A practical checklist for deep learning models after they leave the notebook. It extends [Production MLOps](./PRODUCTION_MLOPS.md) (serving options, drift basics, reproducibility, feature stores) with the failure modes that show up in real services, how to detect them, and what to do.

> **About the numbers:** every threshold, latency and cost figure on this page is an **illustrative example**, not a measured result. Set your own from your traffic, hardware and business costs.

**Hands-on:** [End-to-end MLOps example](../MLOps_End_to_End/README.md) runs through training, calibration, threshold tuning, simulated drift monitoring and serving in one script and [executed notebook](../MLOps_End_to_End/MLOps_End_to_End.ipynb).

## Contents

- [1. Data drift, concept drift and label delay](#1-data-drift-concept-drift-and-label-delay)
- [2. Monitoring and alerting](#2-monitoring-and-alerting)
- [3. Serving trade-offs: latency, throughput, batching, memory and quantization](#3-serving-trade-offs-latency-throughput-batching-memory-and-quantization)
- [4. Cost vs latency when choosing an architecture](#4-cost-vs-latency-when-choosing-an-architecture)
- [5. Safe rollout, shadow mode, canary and rollback](#5-safe-rollout-shadow-mode-canary-and-rollback)
- [The one-page checklist](#the-one-page-checklist)

---

## 1. Data drift, concept drift and label delay

| Failure | What it means | Typical cause | Detect with |
|---|---|---|---|
| **Data drift** (covariate shift) | $P(x)$ changes, $P(y \mid x)$ stays the same | New camera, new user segment, changed upstream preprocessing, seasonality | Input statistics, PSI, KS test, embedding distance |
| **Concept drift** | $P(y \mid x)$ changes | Fraud patterns change, labelling rules change, user behaviour shifts | Live quality metrics once labels arrive; slice metrics |
| **Label drift** | $P(y)$ changes | Prevalence of the positive class moves | Prediction distribution, label rates |
| **Pipeline breakage** | Inputs are wrong, not just different | Schema change, unit change, missing field filled with 0, image channel order swapped | Schema and range checks (these catch most sudden failures) |

**Label delay.** Ground truth often arrives late: a chargeback weeks later, a human review days later, a medical outcome months later. Until then you can only watch **proxies**: input drift, prediction distribution, confidence, and human spot checks. Plan for this:

- [ ] Record the expected label delay and which proxy metrics stand in until labels arrive.
- [ ] Join predictions with labels by request ID when labels arrive, and compute delayed quality metrics.
- [ ] Watch proxy metrics for sudden changes, and treat them as triggers to investigate, not proof of a quality drop.
- [ ] Keep a small, regularly labelled audit sample if labels are expensive.

**Simple drift scores**

- **Population Stability Index:** $\mathrm{PSI} = \sum_b (a_b - e_b)\,\ln(a_b / e_b)$, where $e_b$ is the share of reference (training) data in bin $b$ and $a_b$ the share of live data. A common rule of thumb is that PSI below 0.1 means little change, 0.1–0.25 moderate change, and above 0.25 large change. These cut-offs are conventions, not guarantees.
- **Kolmogorov–Smirnov test:** compares two empirical distributions of a numeric feature; sensitive with large samples, so look at effect size too.
- **Embedding drift:** embed inputs (image or text encoder), then compare live and reference embeddings by centroid distance, a domain classifier's AUC (train vs live), or maximum mean discrepancy.

---

## 2. Monitoring and alerting

```mermaid
flowchart LR
    REQ["Incoming<br/>request"] --> VAL{"Schema and<br/>range valid?"}
    VAL -- no --> REJ["Reject or fall back<br/>and alert"]
    VAL -- yes --> MODEL["Model<br/>inference"]
    MODEL --> LOG["Log inputs, outputs,<br/>confidence, latency"]
    LOG --> DRIFT["Drift checks:<br/>inputs, embeddings,<br/>predictions"]
    LOG --> PERF["Latency, errors,<br/>throughput"]
    LOG --> LABELS["Join delayed<br/>labels"]
    LABELS --> SLICE["Quality by slice"]
    DRIFT --> ALERT{"Alert<br/>threshold?"}
    PERF --> ALERT
    SLICE --> ALERT
    ALERT -- yes --> ACT["Investigate, retrain<br/>or roll back"]
```

- [ ] **Input schema:** required fields, types, shapes, value ranges, image size and channel order, text length, unknown categories. Count rejected and defaulted inputs.
- [ ] **Input statistics:** mean, missing rate, category frequencies, compared with the training reference window.
- [ ] **Embedding drift:** for unstructured inputs, where per-feature statistics say little.
- [ ] **Prediction drift:** distribution of predicted classes and of confidence scores; a sudden jump in one class is a common silent failure.
- [ ] **Slice metrics:** quality and volume per segment (customer type, device, region, class). Overall metrics can hide a broken slice.
- [ ] **Operational metrics:** request rate, error rate, p50/p95/p99 latency, GPU/CPU utilization, queue length, batch size achieved.
- [ ] **Silent failures:** the service returns 200 but predictions are wrong. Watch for constant outputs, all predictions in one class, confidence stuck near one value, or a preprocessing version mismatch.
- [ ] **Business metric:** the outcome the model is meant to move, when it is measurable.
- [ ] **Alert hygiene:** alert on sustained changes over a window, not single requests; route to an owner; link each alert to a runbook.

---

## 3. Serving trade-offs: latency, throughput, batching, memory and quantization

**Latency percentiles.** Report p50, p95 and p99, not just the mean. Tail latency is what users and upstream timeouts feel. Measure end to end (preprocessing + inference + postprocessing) under realistic load.

| Lever | Helps | Costs |
|---|---|---|
| **Dynamic batching** | Throughput: the server groups requests that arrive close together | Adds queueing delay; cap the wait (for example a few milliseconds) to protect p99 |
| **Larger static batches** (offline scoring) | Throughput per GPU | Memory; not useful for single online requests |
| **KV cache** (autoregressive LLMs) | Avoids recomputing attention over the prefix at each generated token | Memory grows with batch size × sequence length × layers × KV heads × head dimension; limits concurrent requests |
| **Paged / quantized KV cache** | More concurrent sequences in the same memory | Implementation complexity; possible small quality loss for quantized caches |
| **FP16 / BF16 inference** | About half the memory of FP32, faster on modern GPUs | Small numerical differences; BF16 has a wider range than FP16 |
| **INT8 quantization** | About a quarter of FP32 memory, faster on hardware with INT8 support | Needs calibration data; check accuracy on your task |
| **INT4 weight-only quantization** (LLMs) | About an eighth of FP32 weight memory; makes large models fit on smaller GPUs | Quality loss varies by model and method; kernels must support it |
| **Distillation** | A smaller student model runs faster at every precision | Needs training and teacher outputs; some quality loss |
| **torch.compile / TensorRT / ONNX Runtime** | Kernel fusion and optimized execution | Export constraints, build time, hardware-specific artifacts |

- [ ] Set a latency budget (for example "p99 under 100 ms", illustrative) before choosing hardware or precision.
- [ ] Load-test at expected and peak traffic, and record p50/p95/p99 and throughput.
- [ ] Measure quality **after** quantization or distillation on a held-out set and on important slices, not only overall accuracy.
- [ ] For LLMs, measure time to first token and tokens per second separately, and track KV-cache memory at the target concurrency.

---

## 4. Cost vs latency when choosing an architecture

| Question | Smaller / classical model | Larger deep model |
|---|---|---|
| Does the task need learned representations (images, audio, raw text)? | Tabular data often favours gradient-boosted trees ([Classical ML vs DL](./CLASSICAL_ML_VS_DL.md)) | Yes for unstructured data |
| Latency budget | CPU inference, small memory | GPU or accelerator, batching |
| Traffic pattern | Steady, low volume: CPU or serverless | High volume: batching and accelerators amortize cost |
| Update frequency | Cheap to retrain | Fine-tune with LoRA or distill |
| Quality gap | Acceptable if the gap is small | Worth it only if the gain pays for the extra cost |

A simple way to compare candidates: **cost per 1,000 predictions** = (hourly cost of the serving machine) / (predictions served per hour at the target latency) × 1,000. Example only: a machine costing 1.00 currency unit per hour that serves 50 predictions per second gives 180,000 predictions per hour, or about 0.0056 per 1,000 predictions. Replace every number with your own measurements.

- [ ] Compare at least two candidates (for example a distilled or quantized model vs the full model) on quality, p95/p99 latency and cost per 1,000 predictions.
- [ ] Include the cost of idle capacity, autoscaling limits and cold starts.
- [ ] Prefer the smallest model that meets the quality and latency requirements.

---

## 5. Safe rollout, shadow mode, canary and rollback

```mermaid
flowchart LR
    NEW["New model<br/>version"] --> OFF["Offline checks:<br/>held-out, slices,<br/>calibration"]
    OFF --> SHADOW["Shadow mode:<br/>copy of traffic,<br/>outputs not served"]
    SHADOW --> CANARY["Canary:<br/>small share of<br/>live traffic"]
    CANARY --> GATE{"Quality, latency<br/>and errors OK?"}
    GATE -- yes --> FULL["Gradual ramp<br/>to 100%"]
    GATE -- no --> BACK["Roll back to<br/>previous version"]
    FULL --> MON["Keep monitoring"]
    MON -- regression --> BACK
```

**Before rollout**
- [ ] Model, preprocessing, tokenizer and label mapping are versioned together and stored in a registry.
- [ ] Offline evaluation on held-out data, important slices, calibration and the chosen threshold.
- [ ] Load test of the new version at peak traffic.

**Shadow mode**
- [ ] Mirror live requests to the new model without serving its outputs.
- [ ] Compare predictions, confidence, latency and error rates with the current model.

**Canary**
- [ ] Send a small share of live traffic (for example 5%, illustrative) to the new model.
- [ ] Define in advance which metrics gate the rollout and how long the canary runs.
- [ ] Ramp gradually (for example 5% → 25% → 50% → 100%, illustrative) only while gates pass.

**Rollback**
- [ ] The previous model version can be restored with one command or config change, and this has been tested.
- [ ] Rollback triggers are written down (for example error rate, p99 latency, or a quality drop on delayed labels).
- [ ] Feature flags or routing let you switch versions without redeploying clients.
- [ ] After a rollback, keep the logs and inputs that caused it for diagnosis.

---

## The one-page checklist

- [ ] Inputs validated against a schema; rejected inputs counted
- [ ] Model and preprocessing versioned together
- [ ] Input, embedding and prediction drift monitored against a training reference
- [ ] Label delay known; delayed quality metrics computed by slice
- [ ] Latency tracked at p50/p95/p99, plus error rate and throughput
- [ ] Silent-failure checks (constant output, one-class predictions)
- [ ] Serving precision and batching chosen against a latency budget; quality re-checked after quantization
- [ ] Cost per 1,000 predictions compared across candidate models
- [ ] Shadow, canary and tested rollback in place

## Related material

- [Production MLOps](./PRODUCTION_MLOPS.md) · [Experiment tracking](./EXPERIMENT_TRACKING.md) · [Evaluation beyond accuracy](./EVALUATION_BEYOND_ACCURACY.md)
- [End-to-end case studies](./END_TO_END_CASE_STUDIES.md) · [Large-scale training](./LARGE_SCALE_TRAINING.md)
- [concepts_code/13_save_load_and_deploy_basics.py](../concepts_code/13_save_load_and_deploy_basics.py) · [concepts_code/11_metrics_and_overfitting.py](../concepts_code/11_metrics_and_overfitting.py)
- Interview Q&A: [B11 Deployment and MLOps](./DL_INTERVIEW_QUESTIONS.md#b11-deployment-and-mlops), [C3 Scenarios and debugging](./DL_INTERVIEW_QUESTIONS.md#c3-scenarios-and-debugging)

---

<!-- footnav -->
**[← Back to README](../README.md)** · [Production MLOps](./PRODUCTION_MLOPS.md) · [Evaluation beyond accuracy](./EVALUATION_BEYOND_ACCURACY.md) →
<!-- /footnav -->
