# Demonstrates: permutation importance and partial dependence, and why correlated features mislead both (needs scikit-learn).
# Related note: docs/DL_CONCEPTS_CHEATSHEET.md section 26 | docs/DL_DIAGRAMS.md diagram 41
# Related interview Qs: A9.8 (saliency mapping), D4.30 (permutation importance and PDP pitfalls) (docs/DL_INTERVIEW_QUESTIONS.md)
"""
15 - Permutation importance and partial dependence, with the correlated-feature pitfall.

Concepts (Fundamentals of Deep Learning, ch. 11): permutation importance, partial dependence
plots (PDP) by hand, and why correlated features break both.

Target: ice-cream sales driven by temperature. We observe the temperature with SIX nearly
identical sensors. A linear model spreads its weight over them (each ~ 1/6 of the effect), so
permuting ONE sensor at a time looks unimportant (the other five still carry the signal), while
permuting all six together shows the feature group is essential. Then a partial-dependence curve
by hand, and its "franken-sample" caveat. Needs numpy and scikit-learn.

Run:     python 15_interpretability_permutation_and_pdp.py   (~2 s on CPU)
Expect:  one sensor of six: MSE rise ~39; all six together: ~1,400; the PDP slope is ~0.57 per degree
         (the model splits the true effect of 3.0 across the sensors).
Docs:    cheat sheet §26 | diagram 41 | docs/pdf_notes/fundamentals_of_dl/11_interpretability.md
"""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
n, K = 3000, 6
temp = rng.uniform(5, 35, n)
sensors = temp[:, None] + rng.normal(0, 0.3, (n, K))
noise_feat = rng.normal(size=(n, 1))                 # irrelevant feature
sales = 20 + 3.0 * temp + rng.normal(0, 4, n)
X = np.hstack([sensors, noise_feat])
names = [f"sensor_{i}" for i in range(K)] + ["noise"]
Xtr, Xte, ytr, yte = train_test_split(X, sales, test_size=0.3, random_state=0)

lin = Ridge(alpha=1.0).fit(Xtr, ytr)
print("Ridge weights per sensor:", np.round(lin.coef_[:K], 2), "(sum ~ 3 = the true effect)")


def mse(model, Xm):
    return float(np.mean((model.predict(Xm) - yte) ** 2))


def perm_importance(model, cols, repeats=10):
    base = mse(model, Xte)
    out = []
    for _ in range(repeats):
        Xp = Xte.copy()
        idx = rng.permutation(len(Xp))
        Xp[:, cols] = Xp[idx][:, cols]               # one shared shuffle for the whole group
        out.append(mse(model, Xp) - base)
    return float(np.mean(out))


print(f"\nbaseline test MSE = {mse(lin, Xte):.2f}")
print(f"permute one sensor at a time  -> MSE increase ~ {np.mean([perm_importance(lin, [j]) for j in range(K)]):8.2f} each")
print(f"permute the noise feature     -> MSE increase   {perm_importance(lin, [K]):8.2f}")
print(f"permute ALL {K} sensors together -> MSE increase   {perm_importance(lin, list(range(K))):8.2f}   <-- the real importance")

# Partial dependence of ONE sensor (linear model): fix it at v, average over the rest
print("\npartial dependence of sensor_0 (Ridge): slope per degree ~ its own weight, not the full effect")
vals = [10, 20, 30]
pd = []
for v in vals:
    Xp = Xte.copy()
    Xp[:, 0] = v
    pd.append(lin.predict(Xp).mean())
    print(f"  sensor_0 = {v:2d} -> mean prediction {pd[-1]:6.1f}")
print(f"  slope = {(pd[-1] - pd[0]) / (vals[-1] - vals[0]):.2f} per degree (true total effect of temperature is 3.0)")

# PDP caveat with a flexible model: force one sensor to a value that contradicts the others
rf = RandomForestRegressor(n_estimators=60, random_state=0, n_jobs=1).fit(Xtr, ytr)
cold = Xte[Xte[:, 1] < 12].copy()
realistic = rf.predict(cold).mean()
cold[:, 0] = 30                                       # sensor_0 says 30C, the others say ~10C
print(f"\nRF: mean prediction on cold days = {realistic:.1f}; after forcing sensor_0=30 it is {rf.predict(cold).mean():.1f}")
print("That 'franken-sample' (one sensor 20C off the rest) never occurs in the data, so a PDP that averages over such points is evaluating the model where it was never trained.")
