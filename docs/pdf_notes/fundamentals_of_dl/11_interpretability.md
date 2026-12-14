# 11. Methods in interpretability

<!-- nav -->
**[← Back to README](../../../README.md)** · [Book notes index](./README.md) · [Docs map](../../README.md) · ← Prev: [Ch. 10](./10_generative_models.md)
<!-- /nav -->

> **Source:** *Fundamentals of Deep Learning*, 2nd ed. (Nithin Buduma, Nikhil Buduma, Joe Papa; O'Reilly, 2022), chapter 11 (the supplied PDF ends partway through this chapter). These are paraphrased study notes with added formulas, code pointers and exam angles, not a reproduction of the book. Index: [README](./README.md).

**Repo sections:** [Cheat sheet §26](../../DL_CONCEPTS_CHEATSHEET.md#26-interpretability-methods) · [Diagram 41](../../DL_DIAGRAMS.md#41-choosing-an-interpretability-method) · [Must-know #49](../../MUST_KNOW_CONCEPTS.md#book-derived-extras-4150) · existing note: [GENERATIVE_AND_INTERPRETABILITY.md](../../../Krish_Naik_Bootcamp_DL/GENERATIVE_AND_INTERPRETABILITY.md) · code: [15](../../../concepts_code/15_interpretability_permutation_and_pdp.py)

> **Coverage note:** the PDF supplied for this extraction stops in the "Extractive Rationalization" section, so LIME and SHAP (the last sections of the chapter) are not in the extracted pages. They appear below only as one-line pointers, not as book content.

## Why interpretability

Deep models are accurate but opaque, and in high-stakes areas (a model flagging cancer) users want an explanation to confirm the conclusion. Two scopes: **global** (what matters overall?) and **example-level** (why *this* prediction?).

## Built-in interpretable models

- **Decision trees:** follow the yes/no conditions from root to leaf. Splits are chosen by **information gain**, the drop in label entropy (chapter 2) after splitting, which also gives a global **feature importance** for free. **Random forests** (ensembles of trees voting or averaging) remain inspectable: you know exactly how each tree voted.
- **Linear/logistic regression:** each coefficient states the effect of a feature (with the caveat that features must be on comparable scales and not strongly correlated).

## Model-agnostic feature importance

**Permutation feature importance.** Shuffle one feature's values across examples and measure the drop in accuracy; a big drop means the model relied on it. **Pitfall (the book's ice-cream example):** two strongly correlated features (two nearby temperature sensors) each look unimportant, because when one is shuffled the other still carries the information. Check feature correlations first (e.g. a pairwise plot of z-scored features).

**Partial dependence plots (PDP).** The marginal effect of a feature subset $S$: $f_S(x_S)=\mathbb E_{x_{\setminus S}}[f(x_S,x_{\setminus S})]$, estimated by fixing $x_S$ at a value, averaging predictions over the dataset's other features, and sweeping $x_S$ (e.g. precipitation vs expected traffic). **Caveats:** it assumes the features in $S$ are independent of the rest, so it evaluates the model on unrealistic "franken-samples" that may lie outside the data distribution (like feeding a dog photo to an MNIST net), and it is only readable for at most two features at a time.

## Extractive rationalization (start of the section)

A built-in, example-level approach: the model must select a concise portion of the input (a "rationale") that retains the information needed for its prediction.

## Pointers (not extracted from the PDF)

LIME (local linear surrogate around one prediction) and SHAP (Shapley-value attributions) are the other standard tools; see the existing note [GENERATIVE_AND_INTERPRETABILITY.md](../../../Krish_Naik_Bootcamp_DL/GENERATIVE_AND_INTERPRETABILITY.md) and the free links in [RESOURCES.md](../../RESOURCES.md).

## Gotchas and interview angles

- *"Permutation importance says none of my correlated features matter. Why?"* Redundancy; permute groups or drop one.
- *"Why can PDPs mislead?"* Independence assumption and unrealistic samples.
- *"Is a decision tree always interpretable?"* A shallow one is; a 40-level tree or a 500-tree forest is only *inspectable*.

**Practice:** [15_interpretability_permutation_and_pdp.py](../../../concepts_code/15_interpretability_permutation_and_pdp.py) reproduces the correlated-sensor pitfall.

---

<!-- footnav -->
**[← Back to README](../../../README.md)** · [Book notes index](./README.md) · [Docs map](../../README.md) · ← Prev: [Ch. 10](./10_generative_models.md)
<!-- /footnav -->
