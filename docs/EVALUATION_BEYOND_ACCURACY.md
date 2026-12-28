# Evaluation Beyond Accuracy

<!-- nav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · [Production checklist](./PRODUCTION_CHECKLIST.md) · [Roadmap Phase 9](../ROADMAP.md#phase-9-evaluation-deployment-and-mlops-basics)
<!-- /nav -->

Accuracy, precision, recall and AUC say how often a model is right. Production decisions also depend on whether its probabilities can be trusted, how it behaves under shift and on subgroups, and what each kind of mistake costs. This note covers those four areas.

> **About the numbers:** tables and figures on this page are **illustrative examples** chosen to show the arithmetic. They are not measured results.

The basics (precision, recall, F1, ROC-AUC, PR-AUC, threshold tuning) are in [cheat sheet §21](./DL_CONCEPTS_CHEATSHEET.md#21-evaluation-metrics-and-class-imbalance) and [script 11](../concepts_code/11_metrics_and_overfitting.py).

## Contents

- [1. Calibration](#1-calibration)
- [2. Robustness and stress testing](#2-robustness-and-stress-testing)
- [3. Fairness and subgroup evaluation](#3-fairness-and-subgroup-evaluation)
- [4. Cost-sensitive thresholds and business metrics](#4-cost-sensitive-thresholds-and-business-metrics)
- [Evaluation checklist](#evaluation-checklist)

---

## 1. Calibration

A classifier is **calibrated** if, among the predictions it makes with confidence 0.8, about 80% are correct. Many modern networks are over-confident: high accuracy can come with probabilities that are too extreme.

**Reliability diagram.** Bin predictions by confidence, and plot the accuracy in each bin against the mean confidence in that bin. A calibrated model lies on the diagonal; points below it mean over-confidence.

**Expected Calibration Error (ECE).** With bins $S_b$:

$$
\mathrm{ECE} = \sum_{b=1}^{B} \frac{|S_b|}{N}\,\bigl|\mathrm{acc}(S_b) - \mathrm{conf}(S_b)\bigr|
$$

ECE depends on the number of bins and is noisy for small validation sets, so report the bin count and look at the diagram too.

**Brier score.** Mean squared error between predicted probabilities and outcomes. For $K$ classes:

$$
\mathrm{BS} = \frac{1}{N}\sum_{i=1}^{N}\sum_{k=1}^{K}\bigl(\hat p_{ik} - y_{ik}\bigr)^2
$$

It rewards both correctness and calibrated confidence.

**Temperature scaling.** Learn one scalar $T > 0$ that minimizes negative log-likelihood on a held-out validation set, and use $\mathrm{softmax}(z / T)$ at inference. $T > 1$ softens over-confident outputs; $T < 1$ sharpens under-confident ones. The argmax does not change, so accuracy is unchanged. Other fixes: label smoothing during training, and isotonic regression or Platt scaling on validation scores.

Illustrative reliability table for an over-confident model:

| Confidence bin | Share of predictions | Mean confidence | Accuracy |
|---|---|---|---|
| 0.5–0.7 | 0.20 | 0.61 | 0.55 |
| 0.7–0.9 | 0.30 | 0.82 | 0.70 |
| 0.9–1.0 | 0.50 | 0.97 | 0.86 |

Accuracy is below confidence in every bin, which is the typical over-confidence pattern. [Drill 8](./CODING_DRILLS_FROM_SCRATCH.md#drill-8-temperature-scaling-and-expected-calibration-error) and [script 21](../concepts_code/21_from_scratch_interview_drills.py) compute ECE and fit $T$ on synthetic data.

**Why it matters:** thresholds, expected-cost decisions, ranking by risk, and abstaining on low-confidence inputs all assume probabilities mean what they say.

---

## 2. Robustness and stress testing

Test-set accuracy is measured on data drawn like the training data. Stress tests ask what happens when inputs change.

| Test | How | What it tells you |
|---|---|---|
| **Corruptions** | Apply realistic perturbations at several severities: blur, noise, brightness, JPEG artifacts, occlusion for images; typos, casing, paraphrases for text | How quickly quality degrades; compare models at equal clean accuracy |
| **Distribution shift** | Evaluate on data from another time period, site, device or source | Generalization beyond the training distribution |
| **Out-of-distribution (OOD) detection** | Score inputs unlike training data: max softmax probability, energy score $-T\log\sum_k e^{z_k/T}$, or distance in embedding space | Whether the model can abstain or route unknown inputs to review |
| **Adversarial sensitivity** | Small, deliberately crafted perturbations (for example FGSM: $x + \epsilon\,\mathrm{sign}(\nabla_x L)$) | Worst-case sensitivity; relevant for security-sensitive uses |
| **Slice sensitivity** | Evaluate on meaningful subgroups and rare cases | Hidden failures that the average hides |
| **Invariance checks** | Inputs that should not change the prediction (small rotation, synonym swap) | Reliance on spurious cues |

- [ ] Keep a stress-test suite next to the test set and run it for every candidate model.
- [ ] Report degradation relative to clean performance, per corruption and severity.
- [ ] Decide what the system does with low-confidence or OOD inputs (abstain, fall back, human review).

---

## 3. Fairness and subgroup evaluation

Overall metrics can hide poor performance on a subgroup. Report metrics **per slice**, where slices are defined by groups of people, data sources, devices or classes.

| Criterion | Definition | Notes |
|---|---|---|
| **Demographic parity** | $P(\hat y = 1 \mid A = a)$ is equal across groups $A$ | Ignores that base rates may differ |
| **Equal opportunity** | Equal true positive rate across groups | Focuses on people who should receive the positive outcome |
| **Equalized odds** | Equal true positive **and** false positive rates across groups | Stronger than equal opportunity |
| **Calibration by group** | Predicted probabilities match outcome rates within each group | Important when scores drive decisions |
| **Worst-group error** | The highest error across groups | Optimizing the average can hurt the worst group |

These criteria can conflict: in general, a model cannot satisfy calibration by group and equalized odds at the same time when base rates differ, except in special cases. Choose the criterion with the people affected and domain experts.

- [ ] List the slices that matter before evaluating, including intersections (for example group × device).
- [ ] Report sample sizes per slice; small slices have wide uncertainty.
- [ ] Compare error types (false positives vs false negatives) per slice, not only accuracy.
- [ ] Check whether data collection or labelling differs by slice.

---

## 4. Cost-sensitive thresholds and business metrics

The default threshold of 0.5 is only right when false positives and false negatives cost the same and classes are balanced. With calibrated probabilities and costs $C_{FP}$ and $C_{FN}$, predict positive when

$$
\hat p > \frac{C_{FP}}{C_{FP} + C_{FN}}
$$

(assuming correct predictions cost nothing). If a missed positive costs 9 times a false alarm, the threshold is $1/10 = 0.1$.

Illustrative cost table for 1,000 cases (example values only):

| Threshold | False positives | False negatives | Cost at $C_{FP}=1$, $C_{FN}=9$ |
|---|---|---|---|
| 0.5 | 10 | 40 | $10 \cdot 1 + 40 \cdot 9 = 370$ |
| 0.2 | 35 | 15 | $35 \cdot 1 + 15 \cdot 9 = 170$ |
| 0.1 | 70 | 8 | $70 \cdot 1 + 8 \cdot 9 = 142$ |

In this example the lower threshold costs less even though it makes more false alarms. In practice, pick the threshold on validation data by minimizing expected cost, then report test results at that fixed threshold.

**Aligning with the business metric**
- Translate model metrics into costs, review workload, or revenue where possible.
- Account for capacity limits: if reviewers can handle 50 alerts a day, evaluate precision at the top 50.
- If probabilities are not calibrated, the cost formula above is unreliable; calibrate first.
- Class weights change the probability scale, so retune the threshold after changing the loss.

---

## Evaluation checklist

- [ ] Metric matches the problem: PR-AUC or recall at fixed precision for rare positives, not accuracy alone
- [ ] Calibration checked (reliability diagram, ECE, Brier) and corrected if probabilities are used
- [ ] Threshold chosen on validation data for the real costs or capacity
- [ ] Stress tests: corruptions, shift, OOD inputs
- [ ] Slice metrics and worst-group error reported with sample sizes
- [ ] Latency and cost reported next to quality ([production checklist](./PRODUCTION_CHECKLIST.md#4-cost-vs-latency-when-choosing-an-architecture))

## Related material

- [Production checklist](./PRODUCTION_CHECKLIST.md) · [End-to-end case studies](./END_TO_END_CASE_STUDIES.md) · [Classical ML vs deep learning](./CLASSICAL_ML_VS_DL.md)
- Classical ML view: [ml-core-notes: calibration, cost-sensitive thresholds and classical vs DL](https://github.com/yash9614/ml-core-notes/blob/main/notes/21-calibration-cost-multilabel-classical-vs-dl.md)
- Interview Q&A: [B9 Evaluation and imbalanced data](./DL_INTERVIEW_QUESTIONS.md#b9-evaluation-and-imbalanced-data), [D7.243 threshold on validation data](./DL_INTERVIEW_QUESTIONS.md#d7-diffusion-training-lorapeft-and-experiment-tracking)

---

<!-- footnav -->
**[← Back to README](../README.md)** · [Production checklist](./PRODUCTION_CHECKLIST.md) · [End-to-end case studies](./END_TO_END_CASE_STUDIES.md) →
<!-- /footnav -->
