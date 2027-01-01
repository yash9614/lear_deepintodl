# End-to-End Case Studies

<!-- nav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · [Production checklist](./PRODUCTION_CHECKLIST.md) · [Evaluation beyond accuracy](./EVALUATION_BEYOND_ACCURACY.md)
<!-- /nav -->

Three short walkthroughs of how a deep learning model goes from problem to production and stays healthy afterwards. Each one follows the same spine: **frame → data → baseline → model → evaluate → deploy → monitor → respond**.

> **About the numbers:** every metric, latency, cost and threshold in these case studies is an **illustrative example** used to show the reasoning. None of them is a measured result from this repository. The repository's own measured capstone results are in [Capstone: SMS spam with LoRA](../Capstone_Spam_LoRA/README.md).

**Runnable example:** for a complete pipeline with measured results, see the [end-to-end MLOps example](../MLOps_End_to_End/README.md) and its [executed notebook](../MLOps_End_to_End/MLOps_End_to_End.ipynb).

## Contents

- [Case study 1: Fine-tune, calibrate and monitor a defect classifier](#case-study-1-fine-tune-calibrate-and-monitor-a-defect-classifier)
- [Case study 2: LoRA/QLoRA fine-tuning of an LLM, latency, cost and quantized serving](#case-study-2-loraqlora-fine-tuning-of-an-llm-latency-cost-and-quantized-serving)
- [Case study 3: Detect and mitigate distribution shift after launch](#case-study-3-detect-and-mitigate-distribution-shift-after-launch)

---

## Case study 1: Fine-tune, calibrate and monitor a defect classifier

**Scenario.** A factory wants to flag defective parts from camera images. Defects are rare, and missing one is much more expensive than a false alarm that sends a part to manual inspection.

```mermaid
flowchart LR
    FRAME["Frame:<br/>cost of misses"] --> DATA["Data:<br/>split by batch"]
    DATA --> BASE["Baseline:<br/>frozen backbone"]
    BASE --> FT["Fine-tune<br/>top blocks"]
    FT --> EVAL["Evaluate:<br/>PR-AUC, slices,<br/>calibration"]
    EVAL --> THR["Cost-sensitive<br/>threshold"]
    THR --> DEPLOY["Deploy with<br/>versioned preprocessing"]
    DEPLOY --> MON["Monitor drift,<br/>confidence, slices"]
```

**1. Frame.** Define the positive class (defective), the cost ratio, and the inspection capacity. Illustrative: a missed defect costs 20 times a false alarm, and inspectors can review 5% of parts.

**2. Data.** Split by production batch or day, not by random image, so near-duplicate images from the same batch do not leak across splits ([B10.54](./DL_INTERVIEW_QUESTIONS.md#b10-debugging-and-practical-training)). Keep a later time period as a final test.

**3. Baseline.** Frozen ImageNet backbone with a new linear head ([Phase 5](../ROADMAP.md#phase-5-transfer-learning)). It trains quickly and sets the bar.

**4. Fine-tune.** Unfreeze the top blocks at a lower learning rate; use augmentation that matches real variation (lighting, small rotations) but not flips that change the defect appearance if that matters. Handle imbalance with class weights or focal loss ([Drill 9](./CODING_DRILLS_FROM_SCRATCH.md#drill-9-focal-loss-and-class-weighted-bce)).

**5. Evaluate beyond accuracy.** With rare defects, accuracy is misleading. Report PR-AUC, recall at the inspection capacity, and per-defect-type recall. Check calibration with a reliability diagram and ECE; apply temperature scaling on validation data if probabilities feed the threshold ([Evaluation beyond accuracy](./EVALUATION_BEYOND_ACCURACY.md#1-calibration)).

**6. Threshold.** Choose the threshold on validation data to minimize expected cost, subject to inspection capacity ([cost-sensitive thresholds](./EVALUATION_BEYOND_ACCURACY.md#4-cost-sensitive-thresholds-and-business-metrics)). Illustrative: threshold 0.15 gives recall 0.93 with 4.5% of parts sent to inspection.

**7. Deploy.** Package the model with its resize and normalization settings; validate image size and channels; log predictions and confidence ([save/load basics](../concepts_code/13_save_load_and_deploy_basics.py)).

**8. Monitor.** Track brightness and embedding drift against training images (camera or lighting changes), the predicted defect rate, confidence distribution, and recall by defect type once inspection labels arrive ([production checklist](./PRODUCTION_CHECKLIST.md#2-monitoring-and-alerting)).

**Interview angle:** "How would you build and monitor a defect classifier?" Cover leakage-safe splits, the baseline, imbalance, calibration, the cost-based threshold and drift monitoring.

---

## Case study 2: LoRA/QLoRA fine-tuning of an LLM, latency, cost and quantized serving

**Scenario.** A support team wants a small open-weight LLM to draft replies in a fixed format. Full fine-tuning is too expensive, and serving must meet a latency budget.

**1. Frame.** Define success: format compliance, task accuracy on held-out tickets, and latency/cost per request. Decide whether prompting, RAG or fine-tuning fits ([C4.36](./DL_INTERVIEW_QUESTIONS.md#c4-recent-topics)).

**2. Baseline.** Prompt the base model and a smaller model; record quality, latency and cost. The [LoRA lab](../LLM_PEFT_Exercise/README.md) and [spam capstone](../Capstone_Spam_LoRA/README.md) show this comparison pattern.

**3. Fine-tune with LoRA or QLoRA.** LoRA trains $r(d + k)$ parameters per adapted matrix ([D7.240](./DL_INTERVIEW_QUESTIONS.md#d7-diffusion-training-lorapeft-and-experiment-tracking)). QLoRA keeps the frozen base in 4-bit, which lowers training memory ([C4.31](./DL_INTERVIEW_QUESTIONS.md#c4-recent-topics)). Log runs with [experiment tracking](./EXPERIMENT_TRACKING.md).

**4. Evaluate.** Held-out loss or perplexity is not enough: measure exact match or format validity, human or rubric scoring on a sample, and failures by ticket type ([D7.241](./DL_INTERVIEW_QUESTIONS.md#d7-diffusion-training-lorapeft-and-experiment-tracking)).

**5. Prepare for serving.** Merge the adapter into the weights for no extra latency ([Drill 5](./CODING_DRILLS_FROM_SCRATCH.md#drill-5-lora-linear-layer-forward-parameter-count-and-merge)), or keep adapters separate to serve several tasks from one base model. Quantize for serving (FP16/BF16, INT8, or INT4 weight-only) and re-run the quality evaluation.

**6. Latency and cost.** Measure time to first token, tokens per second, and p95/p99 latency under load; track KV-cache memory at the target concurrency ([serving trade-offs](./PRODUCTION_CHECKLIST.md#3-serving-trade-offs-latency-throughput-batching-memory-and-quantization)). Illustrative comparison:

| Serving option | Quality on held-out set | p95 latency per reply | Relative serving cost |
|---|---|---|---|
| Base model, prompted, BF16 | lower | medium | 1.0× |
| LoRA fine-tuned, BF16 | higher | medium | 1.0× |
| LoRA fine-tuned, INT4 weights | slightly lower than BF16 | lower | 0.6× |

The labels "lower" and "higher" and the multipliers are placeholders for your own measurements.

**7. Roll out and monitor.** Shadow, then canary; monitor input length distribution, output format validity, refusal rate, latency and cost; keep the previous version ready for rollback ([rollout checklist](./PRODUCTION_CHECKLIST.md#5-safe-rollout-shadow-mode-canary-and-rollback)).

**Interview angle:** "How would you fine-tune and serve an LLM cheaply?" Cover LoRA vs QLoRA vs full fine-tuning, evaluation beyond loss, merging, quantization, KV-cache memory and cost per request.

---

## Case study 3: Detect and mitigate distribution shift after launch

**Scenario.** A text classifier has been live for a month. Its prediction mix changes, and later the delayed labels show quality dropped.

```mermaid
flowchart LR
    ALERT["Alert:<br/>prediction mix or<br/>drift changed"] --> CHECK["Check pipeline:<br/>schema, preprocessing,<br/>versions"]
    CHECK --> DRIFT["Compare live vs<br/>training inputs"]
    DRIFT --> LABELS["Delayed labels<br/>by slice"]
    LABELS --> DECIDE{"Cause?"}
    DECIDE -- pipeline bug --> FIX["Fix pipeline,<br/>redeploy"]
    DECIDE -- severe quality drop --> BACK["Roll back to<br/>previous version"]
    DECIDE -- gradual drift --> RETRAIN["Collect labels,<br/>retrain, canary"]
```

**1. Detect.** An alert fires on prediction drift or input drift. Illustrative: the share of one predicted class rises from 12% to 27% over a week, and PSI on input length exceeds 0.25.

**2. Rule out pipeline breakage first.** Check input schema, missing-value handling, text normalization, tokenizer version and model version. Many sudden changes are bugs, not drift.

**3. Diagnose the shift.** Compare live inputs with the training reference: new vocabulary, new sources, different lengths. Embedding drift helps for text. Separate **data drift** (inputs changed) from **concept drift** (the input–label relationship changed), which needs labels ([drift types](./PRODUCTION_CHECKLIST.md#1-data-drift-concept-drift-and-label-delay)).

**4. Confirm with delayed labels.** Join predictions with labels when they arrive and compute quality by slice. Illustrative: overall F1 falls from 0.88 to 0.81, and one source slice falls to 0.66.

**5. Respond.**
- Pipeline bug: fix and redeploy.
- Severe quality drop: roll back to the previous versioned model while investigating.
- Gradual drift: label recent data, retrain or fine-tune, evaluate on recent and old data and on slices, then shadow and canary the new model.
- Threshold drift: if calibration changed, refit temperature scaling and the threshold on recent validation data.

**6. Prevent repeats.** Add the slice to monitoring, shorten the label-delay feedback loop with an audit sample, and write the incident into the runbook.

**Interview angle:** "A deployed model's performance dropped. What do you do?" ([B11.60](./DL_INTERVIEW_QUESTIONS.md#b11-deployment-and-mlops)). Walk through detection, pipeline checks, drift diagnosis, delayed labels, and the rollback decision.

---

## Related material

- [Production checklist](./PRODUCTION_CHECKLIST.md) · [Evaluation beyond accuracy](./EVALUATION_BEYOND_ACCURACY.md) · [Production MLOps](./PRODUCTION_MLOPS.md)
- [Visual Sort industry self-study](../SelfStudy_IndustryCV_VisualSort/README.md) · [Must-do projects](../Krish_Naik_Bootcamp_DL/MUST_DO_PROJECTS.md)
- [Mock interview 4](./MOCK_INTERVIEWS_30MIN.md#mock-4-production-dl-and-evaluation)

---

<!-- footnav -->
**[← Back to README](../README.md)** · [Production checklist](./PRODUCTION_CHECKLIST.md) · [Evaluation beyond accuracy](./EVALUATION_BEYOND_ACCURACY.md) →
<!-- /footnav -->
