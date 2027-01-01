# Classical ML vs Deep Learning: A Decision Guide

<!-- nav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · [Roadmap](../ROADMAP.md) · [Related repositories](README_DETAILED.md#related-repositories)
<!-- /nav -->

Deep learning is not automatically the right tool. This short guide helps you decide between classical machine learning and deep learning, and shows where the two work together.

The classical side is covered in the companion repository [ml-core-notes](https://github.com/yash9614/ml-core-notes), especially [Calibration, cost-sensitive thresholds, multi-label problems, and classical ML vs deep learning](https://github.com/yash9614/ml-core-notes/blob/main/notes/21-calibration-cost-multilabel-classical-vs-dl.md#4-when-classical-ml-still-wins-over-deep-learning).

## How AI, machine learning and deep learning relate

- **Artificial intelligence (AI)** is the broad field of building systems that perform tasks associated with human intelligence. It also includes systems that do not learn from data, such as hand-written rules and search.
- **Machine learning (ML)** is the part of AI in which systems learn patterns from data or experience instead of relying only on hand-written rules.
- **Deep learning (DL)** is the part of ML that uses neural networks with several learned layers. Successive layers turn the input into increasingly abstract features; in an image model, early layers often respond to edges and later layers to parts or objects.

So the usual nesting is DL within ML within AI. The main practical difference from classical ML is where the features come from: a classical pipeline usually depends on features designed beforehand, whereas a deep network learns its features together with the task. Deep learning replaces neither rule-based AI nor classical ML in every situation (see the table below).

## Quick decision table

| Factor | Favours classical ML | Favours deep learning |
|---|---|---|
| **Data type** | Tabular data with meaningful columns | Images, audio, raw text, long sequences, video |
| **Data size** | Hundreds to tens of thousands of rows | Large datasets, or a pretrained model to fine-tune |
| **Features** | Good hand-built or domain features exist | Features are hard to design; representation learning helps |
| **Compute and cost** | CPU training and cheap serving | GPUs for training; serving cost matters |
| **Latency** | Very low latency on CPU | Acceptable with batching, quantization or distillation |
| **Interpretability** | Coefficients, shallow trees, mature explanation tools | Needs post-hoc methods (saliency, permutation importance) |
| **Iteration speed** | Fast baselines in minutes | Longer training and tuning cycles |
| **Transfer learning** | Limited | Strong pretrained backbones for vision and language |

## Decision flow

```mermaid
flowchart TD
    START{"What kind<br/>of data?"}
    START -- "tabular" --> TAB["Start with gradient-boosted<br/>trees or linear models"]
    START -- "images, audio,<br/>text, sequences" --> DL["Start with a pretrained<br/>deep model or fine-tune"]
    TAB --> SIZE{"Very large data or<br/>high-cardinality text<br/>or ID features?"}
    SIZE -- no --> CML["Classical ML baseline,<br/>tune and explain"]
    SIZE -- yes --> HYB["Compare: boosted trees vs<br/>embeddings + neural net"]
    DL --> SMALL{"Little labelled<br/>data?"}
    SMALL -- yes --> TRANSFER["Transfer learning,<br/>frozen backbone or LoRA"]
    SMALL -- no --> TRAIN["Fine-tune or train<br/>a deep model"]
    CML -.-> BASE["Always keep a simple<br/>baseline for comparison"]
    HYB -.-> BASE
    TRANSFER -.-> BASE
```

## By question

**1. Is the data tabular or unstructured?**
On tabular data, gradient-boosted trees (XGBoost, LightGBM, CatBoost) and regularized linear models usually match or beat neural networks, with less tuning. On images, audio and raw text, deep models learn useful representations that classical models need hand-built features for.

**2. How much labelled data is there?**
With little data, classical models with strong inductive biases often generalize better. Deep learning becomes attractive with more data, or when a pretrained model can be fine-tuned (transfer learning, LoRA).

**3. What are the latency and cost limits?**
Linear models and small tree ensembles train and score quickly on CPUs. Deep models may need GPUs, batching or compression to meet the same latency budget. Compare quality **and** cost per prediction ([production checklist](./PRODUCTION_CHECKLIST.md#4-cost-vs-latency-when-choosing-an-architecture)).

**4. Does the decision need to be explained?**
Regulated settings often need clear explanations. Linear coefficients and shallow trees are easy to explain; tree ensembles have mature tools such as SHAP. Deep models rely on post-hoc methods, which can mislead with correlated features ([script 15](../concepts_code/15_interpretability_permutation_and_pdp.py)).

**5. Is there a pretrained model for this task?**
For text and vision, pretrained Transformers and CNN backbones are strong defaults even with moderate data.

## Hybrid pipelines

The two approaches often combine:

- **Baseline first:** train a logistic regression or boosted-tree baseline before a deep model; it catches leakage and sets the bar ([D7.243](./DL_INTERVIEW_QUESTIONS.md#d7-diffusion-training-lorapeft-and-experiment-tracking)).
- **Deep features + classical model:** use a pretrained network as a feature extractor, then train a linear model or boosted trees on the embeddings.
- **Tabular + unstructured:** combine tabular features with embeddings from text or images in one model.
- **Distillation:** train a deep teacher, then a smaller or classical student for cheap serving.
- **Ensembles:** average a boosted-tree model and a neural network when their errors differ.

## Interview prompts

- When would you choose gradient-boosted trees over a neural network?
- Why do neural networks often struggle on tabular data?
- How would you build a baseline before training a deep model?
- How do latency, cost and interpretability affect the choice?

## Related material

- [ml-core-notes](https://github.com/yash9614/ml-core-notes) · [classical ML vs DL section](https://github.com/yash9614/ml-core-notes/blob/main/notes/21-calibration-cost-multilabel-classical-vs-dl.md#4-when-classical-ml-still-wins-over-deep-learning)
- [Evaluation beyond accuracy](./EVALUATION_BEYOND_ACCURACY.md) · [How the pieces fit together](./HOW_IT_FITS_TOGETHER.md)
- Interview Q&A: [A8 Broader ML concepts](./DL_INTERVIEW_QUESTIONS.md#a8-broader-ml-concepts)

---

<!-- footnav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · [Roadmap](../ROADMAP.md) →
<!-- /footnav -->
