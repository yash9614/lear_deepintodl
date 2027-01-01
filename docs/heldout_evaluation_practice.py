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
