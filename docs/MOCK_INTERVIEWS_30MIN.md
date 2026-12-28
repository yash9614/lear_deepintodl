# Timed Mock Interviews (30 Minutes Each)

<!-- nav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · [2-week shortlist](./INTERVIEW_2WEEK_SHORTLIST.md) · [Coding drills](./CODING_DRILLS_FROM_SCRATCH.md)
<!-- /nav -->

Four 30-minute mock interviews, one per track area. Each set mixes conceptual questions, a math or debugging question, and a coding or case question. Every question comes from the [Interview Q&A](./DL_INTERVIEW_QUESTIONS.md) or asks you to apply it, and the answer key points to the full answer.

**How to run one**

- Set a timer for 30 minutes. Answer out loud, as if an interviewer were listening. If you write code, write it by hand or in a plain editor without autocomplete.
- Keep to the time budget of each question. If you run over, note it and move on, as you would in a real interview.
- Afterwards, score each question with the [rubric](#scoring-rubric) and write down the two weakest answers to revisit.
- Ask a friend to play the interviewer if you can; follow-up questions are listed for that.

Question IDs follow the Q&A file (`A1.1` = question 1 of section A1). Links open the section that holds the answer.

## Contents

- [Mock 1: Core DL foundations](#mock-1-core-dl-foundations)
- [Mock 2: Vision and architectures](#mock-2-vision-and-architectures)
- [Mock 3: Transformers and modern LLMs](#mock-3-transformers-and-modern-llms)
- [Mock 4: Production DL and evaluation](#mock-4-production-dl-and-evaluation)
- [Scoring rubric](#scoring-rubric)

---

## Mock 1: Core DL foundations

**Covers:** [Core track](../ROADMAP.md#recommended-learning-tracks) (Phases 0–3). **Mix:** 3 conceptual, 1 math, 1 debugging, 1 coding.

| Time | # | Type | Question | Answer key |
|---|---|---|---|---|
| 0:00–0:03 | 1 | Conceptual | Why is Binary Cross Entropy preferred over MSE for binary classification? | [A1.1](./DL_INTERVIEW_QUESTIONS.md#a1-neural-networks-and-pytorch-basics-ch7): Bernoulli NLL; logit gradient $\hat y - y$; MSE is shrunk by $\sigma'(z)$ when saturated. |
| 0:03–0:07 | 2 | Conceptual | SGD with Momentum vs RMSProp vs Adam? And what does AdamW change? | [A2.1](./DL_INTERVIEW_QUESTIONS.md#a2-optimizers-ch8), [A2.6](./DL_INTERVIEW_QUESTIONS.md#a2-optimizers-ch8): first-moment averaging, per-parameter scaling by the RMS of gradients, both plus bias correction; AdamW decouples weight decay. |
| 0:07–0:11 | 3 | Conceptual | BatchNorm vs LayerNorm, and why do `train()` and `eval()` matter? | [B4.18](./DL_INTERVIEW_QUESTIONS.md#b4-normalization-and-regularization), [A1.7](./DL_INTERVIEW_QUESTIONS.md#a1-neural-networks-and-pytorch-basics-ch7): axes of normalization, running stats, batch-size dependence; train/eval switches Dropout and BatchNorm, not gradients. |
| 0:11–0:17 | 4 | Math | Write the backprop equations for a 2-layer ReLU network, and show that softmax + cross-entropy gives $\hat p - y$ at the logits. | [C1.4](./DL_INTERVIEW_QUESTIONS.md#c1-math-and-derivations), [C1.2](./DL_INTERVIEW_QUESTIONS.md#c1-math-and-derivations); derivation in [DL_MATH §5–6](./DL_MATH.md#6-backpropagation-for-a-2-layer-network). Check shapes at every step. |
| 0:17–0:22 | 5 | Debugging | Training loss becomes NaN after a few hundred steps. What do you check, in order? | [C3.19](./DL_INTERVIEW_QUESTIONS.md#c3-scenarios-and-debugging), [B10.51](./DL_INTERVIEW_QUESTIONS.md#b10-debugging-and-practical-training): LR too high, exploding gradients (clip), log/division of zero, NaN inputs or unscaled features, FP16 overflow. |
| 0:22–0:30 | 6 | Coding | Write a minimal PyTorch training loop with validation, including gradient clipping. | [C2.12](./DL_INTERVIEW_QUESTIONS.md#c2-coding), [B2.10](./DL_INTERVIEW_QUESTIONS.md#b2-initialization-and-gradient-flow). Practise in [Drill 4](./CODING_DRILLS_FROM_SCRATCH.md#drill-4-a-clean-training-loop). |

**Follow-ups:** Why not initialize all weights to zero ([B2.7](./DL_INTERVIEW_QUESTIONS.md#b2-initialization-and-gradient-flow))? Why use warmup ([B3.14](./DL_INTERVIEW_QUESTIONS.md#b3-optimization-and-learning-rate-schedules))?

---

## Mock 2: Vision and architectures

**Covers:** [Vision track](../ROADMAP.md#recommended-learning-tracks) (Phases 4–5). **Mix:** 3 conceptual, 1 math, 1 scenario, 1 case.

| Time | # | Type | Question | Answer key |
|---|---|---|---|---|
| 0:00–0:04 | 1 | Conceptual | What is a kernel, and how does the receptive field grow with depth? | [A5.1](./DL_INTERVIEW_QUESTIONS.md#a5-convolutional-neural-networks-ch11), [A5.5](./DL_INTERVIEW_QUESTIONS.md#a5-convolutional-neural-networks-ch11). |
| 0:04–0:08 | 2 | Math | Compute the output size and parameter count of `Conv2d(3, 16, kernel_size=5, stride=2, padding=2)` on a 32×32 image. | [C1.7](./DL_INTERVIEW_QUESTIONS.md#c1-math-and-derivations), [B5.24](./DL_INTERVIEW_QUESTIONS.md#b5-cnn-architectures): output $\lfloor (32 + 4 - 5)/2 \rfloor + 1 = 16$, so 16×16; parameters $16 \cdot 3 \cdot 5 \cdot 5 + 16 = 1216$. |
| 0:08–0:12 | 3 | Conceptual | Why do residual connections help very deep networks? | [A5.8](./DL_INTERVIEW_QUESTIONS.md#a5-convolutional-neural-networks-ch11): identity gradient path, easy identity mapping, fixes degradation. |
| 0:12–0:16 | 4 | Conceptual | Transfer learning: when and why freeze the backbone? | [A5.7](./DL_INTERVIEW_QUESTIONS.md#a5-convolutional-neural-networks-ch11): little data or similar domain → freeze; more data or domain shift → unfreeze top blocks at a lower LR; match ImageNet preprocessing. |
| 0:16–0:22 | 5 | Scenario | Fine-tuning a pretrained model makes it worse than the frozen baseline. Why, and what do you try? | [C3.25](./DL_INTERVIEW_QUESTIONS.md#c3-scenarios-and-debugging): LR too high destroys pretrained features, too few epochs for the head to settle, wrong normalization, overfitting on small data. |
| 0:22–0:30 | 6 | Case | Design a defect classifier for a factory line with 800 labelled images. Cover the baseline, model choice, evaluation and what you would monitor after launch. | Baseline first (frozen backbone + linear head), then fine-tune; split by production batch to avoid leakage; report per-class recall and PR-AUC, calibrate, pick a cost-sensitive threshold; monitor input statistics and prediction confidence. See [Case study 1](./END_TO_END_CASE_STUDIES.md#case-study-1-fine-tune-calibrate-and-monitor-a-defect-classifier) and [Evaluation beyond accuracy](./EVALUATION_BEYOND_ACCURACY.md). |

**Follow-ups:** What does a 1×1 convolution do ([B5.23](./DL_INTERVIEW_QUESTIONS.md#b5-cnn-architectures))? How does a Vision Transformer process an image ([B5.28](./DL_INTERVIEW_QUESTIONS.md#b5-cnn-architectures))?

---

## Mock 3: Transformers and modern LLMs

**Covers:** [Sequence / LLM track](../ROADMAP.md#recommended-learning-tracks) (Phases 6–7 + LoRA/PEFT). **Mix:** 2 conceptual, 1 math, 1 coding, 1 LLM systems, 1 scenario.

| Time | # | Type | Question | Answer key |
|---|---|---|---|---|
| 0:00–0:04 | 1 | Conceptual | Explain self-attention with Q, K and V, and why we use multiple heads. | [A7.1](./DL_INTERVIEW_QUESTIONS.md#a7-transformers-and-attention-ch13), [A7.2](./DL_INTERVIEW_QUESTIONS.md#a7-transformers-and-attention-ch13). |
| 0:04–0:08 | 2 | Math | Why divide attention scores by $\sqrt{d_k}$? What is the complexity of self-attention? | [C1.5](./DL_INTERVIEW_QUESTIONS.md#c1-math-and-derivations), [B7.34](./DL_INTERVIEW_QUESTIONS.md#b7-transformers-and-llms-advanced): variance of dot products grows with $d_k$; $O(n^2 d)$ time, $O(n^2)$ memory. |
| 0:08–0:15 | 3 | Coding | Implement scaled dot-product attention with a causal mask, then extend it to multi-head attention. | [C2.11](./DL_INTERVIEW_QUESTIONS.md#c2-coding), [A7.4](./DL_INTERVIEW_QUESTIONS.md#a7-transformers-and-attention-ch13). Practise in [Drills 1–2](./CODING_DRILLS_FROM_SCRATCH.md#drill-1-scaled-dot-product-attention-with-a-causal-mask). |
| 0:15–0:20 | 4 | Conceptual | What is LoRA, how many parameters does it train, and what is QLoRA? | [B7.39](./DL_INTERVIEW_QUESTIONS.md#b7-transformers-and-llms-advanced), [D7.240](./DL_INTERVIEW_QUESTIONS.md#d7-diffusion-training-lorapeft-and-experiment-tracking), [C4.31](./DL_INTERVIEW_QUESTIONS.md#c4-recent-topics): $r(d+k)$ trainable per matrix; QLoRA keeps the base in 4-bit. [Drill 5](./CODING_DRILLS_FROM_SCRATCH.md#drill-5-lora-linear-layer-forward-parameter-count-and-merge). |
| 0:20–0:25 | 5 | LLM systems | What is the KV cache and what does it cost? How do quantization and FlashAttention help serving? | [C4.35](./DL_INTERVIEW_QUESTIONS.md#c4-recent-topics), [C4.33](./DL_INTERVIEW_QUESTIONS.md#c4-recent-topics), [C4.37](./DL_INTERVIEW_QUESTIONS.md#c4-recent-topics); serving trade-offs in the [production checklist](./PRODUCTION_CHECKLIST.md#3-serving-trade-offs-latency-throughput-batching-memory-and-quantization). |
| 0:25–0:30 | 6 | Scenario | Your LLM-based RAG system answers confidently but wrongly. How do you debug it? | [C3.28](./DL_INTERVIEW_QUESTIONS.md#c3-scenarios-and-debugging): check retrieval first (are the right passages returned?), then context length and prompt, then grounding and evaluation of faithfulness. |

**Follow-ups:** Pre-norm vs post-norm ([B4.20](./DL_INTERVIEW_QUESTIONS.md#b4-normalization-and-regularization)). What is a Mixture of Experts layer ([C4.39](./DL_INTERVIEW_QUESTIONS.md#c4-recent-topics))? How do RLHF and DPO fit after supervised fine-tuning ([preference optimization overview](./ADVANCED_TOPICS_OVERVIEW.md#2-rlhf-and-preference-optimization-dpo))?

---

## Mock 4: Production DL and evaluation

**Covers:** [Production track](../ROADMAP.md#recommended-learning-tracks) (Phase 9 + MLOps notes). **Mix:** 2 evaluation, 1 calibration, 1 debugging, 1 monitoring, 1 case.

| Time | # | Type | Question | Answer key |
|---|---|---|---|---|
| 0:00–0:04 | 1 | Evaluation | Your model scores 95% accuracy on a fraud dataset. Is that good? | [C3.22](./DL_INTERVIEW_QUESTIONS.md#c3-scenarios-and-debugging), [B9.47](./DL_INTERVIEW_QUESTIONS.md#b9-evaluation-and-imbalanced-data): check the class balance and the cost of each error; use precision, recall, PR-AUC. |
| 0:04–0:08 | 2 | Evaluation | How should you choose a classification threshold? ROC-AUC vs PR-AUC? | [B9.49](./DL_INTERVIEW_QUESTIONS.md#b9-evaluation-and-imbalanced-data), [B9.48](./DL_INTERVIEW_QUESTIONS.md#b9-evaluation-and-imbalanced-data); cost-sensitive thresholds in [Evaluation beyond accuracy](./EVALUATION_BEYOND_ACCURACY.md#4-cost-sensitive-thresholds-and-business-metrics). |
| 0:08–0:13 | 3 | Calibration | What is calibration and how do you fix a miscalibrated network? | [B9.50](./DL_INTERVIEW_QUESTIONS.md#b9-evaluation-and-imbalanced-data): reliability diagram, ECE, temperature scaling. [Drill 8](./CODING_DRILLS_FROM_SCRATCH.md#drill-8-temperature-scaling-and-expected-calibration-error). |
| 0:13–0:18 | 4 | Debugging | The model works in the notebook but gives garbage in the deployed app. | [C3.23](./DL_INTERVIEW_QUESTIONS.md#c3-scenarios-and-debugging): training–serving skew, eval mode, preprocessing mismatch, library versions. |
| 0:18–0:23 | 5 | Monitoring | What is data drift and how do you monitor a deployed model? How is concept drift different? | [B11.60](./DL_INTERVIEW_QUESTIONS.md#b11-deployment-and-mlops); label delay, slice metrics and silent failures in the [production checklist](./PRODUCTION_CHECKLIST.md#1-data-drift-concept-drift-and-label-delay). |
| 0:23–0:30 | 6 | Case | A model's live precision dropped two weeks after launch. Walk through detection, diagnosis, mitigation and rollback. | Compare live inputs with training data (drift), check the pipeline for schema or preprocessing changes, check delayed labels by slice, decide between threshold change, retraining and rollback; roll back to the previous versioned model if the drop is severe. See [Case study 3](./END_TO_END_CASE_STUDIES.md#case-study-3-detect-and-mitigate-distribution-shift-after-launch) and the [rollout and rollback checklist](./PRODUCTION_CHECKLIST.md#5-safe-rollout-shadow-mode-canary-and-rollback). |

**Follow-ups:** What must be saved alongside the model weights ([B11.57](./DL_INTERVIEW_QUESTIONS.md#b11-deployment-and-mlops))? How do you make inference faster or smaller ([B11.59](./DL_INTERVIEW_QUESTIONS.md#b11-deployment-and-mlops))?

---

## Scoring rubric

Score every question from 0 to 3 on each of four criteria (maximum 12 per question).

| Criterion | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Correctness** | Wrong or no answer | Partly right, with a key error | Right, with a small gap | Right and precise |
| **Completeness** | Misses the main idea | States the idea but not why | Idea plus the main reason | Idea, reason, and a trade-off or caveat |
| **Clarity** | Hard to follow | Understandable but rambling | Clear, some filler | Clear, structured, spoken in about 60 seconds |
| **Application** | Cannot connect to practice | Vague example | One concrete example or code sketch | Concrete example, and knows how it fails in practice |

For coding questions, replace **Application** with **Code quality**: runs or would run, correct shapes, handles edge cases (masks, numerical stability), and states time and memory complexity.

**Per mock (6 questions, maximum 72):**

| Score | Meaning | Next step |
|---|---|---|
| 60–72 | Interview-ready for this area | Move to the next mock; revisit only missed follow-ups |
| 45–59 | Solid, with gaps | Re-read the linked answers for questions scoring under 8, then redo this mock in 2–3 days |
| 30–44 | Shaky | Go back to the track's phases and the [shortlist](./INTERVIEW_2WEEK_SHORTLIST.md) days for this area |
| Under 30 | Not ready yet | Study the track from the start before retrying |

Also note timing: a question that took more than twice its budget counts as a clarity gap even if the answer was right.

---

<!-- footnav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · [2-week shortlist](./INTERVIEW_2WEEK_SHORTLIST.md) →
<!-- /footnav -->
