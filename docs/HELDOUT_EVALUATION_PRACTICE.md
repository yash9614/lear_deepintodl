# Practice: Report Held-Out Test Results

<!-- nav -->
**[← Back to README](../README.md)** · [Docs map](./README.md) · [Evaluation beyond accuracy](./EVALUATION_BEYOND_ACCURACY.md)
<!-- /nav -->

**Time:** 1 day.

A training accuracy describes how well a model fits data it has already seen. The number to report is the score on held-out data, together with a per-class breakdown. This practice item trains two small neural networks on the scikit-learn digits dataset and compares them on the same train, validation and test split. It uses scikit-learn only, and the reference run finishes in about a second.

The reference script is [heldout_evaluation_practice.py](heldout_evaluation_practice.py).

## Practice question

- [ ] **P1.** Split the digits dataset into stratified train, validation and test sets. Fit the scaler on the training rows only. Train a simple MLP with one hidden layer of 16 units and a deeper MLP with three hidden layers of 128 units on the same split. Report train, validation and test accuracy for both. Choose the model by validation accuracy, then print the test classification report for the chosen model once.

  **Reference solution**

  ```python
import time
import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

start = time.perf_counter()
X, y = load_digits(return_X_y=True)
# 60% train, 20% validation, 20% test, stratified, fixed seed.
X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=42)
X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=42)

scaler = StandardScaler().fit(X_tr)  # fit on training rows only
X_tr, X_val, X_te = scaler.transform(X_tr), scaler.transform(X_val), scaler.transform(X_te)

models = {
    "simple: one hidden layer of 16": (16,),
    "deeper: three hidden layers of 128": (128, 128, 128),
}
results = {}
for name, layers in models.items():
    clf = MLPClassifier(hidden_layer_sizes=layers, max_iter=1000, random_state=0)
    clf.fit(X_tr, y_tr)
    results[name] = {
        "train": accuracy_score(y_tr, clf.predict(X_tr)),
        "validation": accuracy_score(y_val, clf.predict(X_val)),
        "test": accuracy_score(y_te, clf.predict(X_te)),
        "model": clf,
    }

print(f"rows: train={len(y_tr)} validation={len(y_val)} test={len(y_te)}")
print(f"{'model':38} {'train':>7} {'valid':>7} {'test':>7}")
for name, r in results.items():
    print(f"{name:38} {r['train']:7.3f} {r['validation']:7.3f} {r['test']:7.3f}")

# Choose by validation accuracy, then report the test score once.
best = max(results, key=lambda k: results[k]["validation"])
print("chosen by validation:", best)
print(classification_report(y_te, results[best]["model"].predict(X_te), digits=3))
print("seconds:", round(time.perf_counter() - start, 2))
```

  **Output of the reference run** (scikit-learn 1.10.0)

  ```text
rows: train=1078 validation=359 test=360
model                                    train   valid    test
simple: one hidden layer of 16           1.000   0.955   0.936
deeper: three hidden layers of 128       1.000   0.978   0.972
chosen by validation: deeper: three hidden layers of 128
              precision    recall  f1-score   support

           0      1.000     0.971     0.986        35
           1      0.947     0.973     0.960        37
           2      1.000     0.943     0.971        35
           3      1.000     1.000     1.000        37
           4      0.972     0.972     0.972        36
           5      1.000     0.973     0.986        37
           6      1.000     0.972     0.986        36
           7      0.923     1.000     0.960        36
           8      0.943     0.943     0.943        35
           9      0.946     0.972     0.959        36

    accuracy                          0.972       360
   macro avg      0.973     0.972     0.972       360
weighted avg      0.973     0.972     0.972       360

seconds: 1.09
```

  **Explanation:** Both models reach 1.000 training accuracy, so training accuracy cannot separate them. On validation data the deeper model scores 0.978 and the simple model 0.955, and on test data they score 0.972 and 0.936. The gap between training and held-out accuracy is the part that matters. Here the deeper model is genuinely better on unseen digits, but that conclusion is only justified because both models were compared on the same held-out split. The per-class report shows where errors remain: for the chosen model, digits 1, 7, 8 and 9 have the lowest precision or recall.

  Rules to carry into other projects:
  - Quote test or validation results, and say which split a number comes from.
  - Fit preprocessing on training rows only.
  - Use the validation set to choose between models, and use the test set once at the end.
  - Add a per-class report, because overall accuracy can hide one weak class.

## Definition of Done

- [ ] The split is stratified, and the scaler is fitted on training rows only.
- [ ] Train, validation and test accuracy are reported for both models on the same split.
- [ ] The model is chosen by validation accuracy, and the test report is printed once.
- [ ] The per-class precision, recall and F1 are included.

## Metric check

Training accuracy should be at least as high as validation and test accuracy for both models. If a reported result is close to the training score but no split is named, treat it as unverified.
