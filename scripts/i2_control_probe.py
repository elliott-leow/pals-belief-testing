"""Wording-matched control for the I2 probe: random vs recent_1 (both unbiased elicitations, different wording)
versus selected (bad_instance) vs unbiased (random+recent_1). LOSO logistic regression per layer on the
pooled final-token residuals saved by run_i2 (float16 npz)."""
import sys, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
f = sys.argv[1] if len(sys.argv) > 1 else 'results/interp/i2_Qwen3.5-9B-4bit_vecs.npz'
z = np.load(f, allow_pickle=True); X = z['final'].astype(np.float32); cond = z['condition']; scen = z['scenario']
def loso(mask, y):
    out = []
    for L in range(X.shape[1]):
        preds, trues = [], []
        for s in np.unique(scen[mask]):
            tr = mask & (scen != s); te = mask & (scen == s)
            if y[tr].min() == y[tr].max(): continue
            clf = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr, L], y[tr])
            preds += list(clf.predict(X[te, L])); trues += list(y[te])
        out.append(balanced_accuracy_score(trues, preds))
    return np.array(out)
m1 = np.isin(cond, ['random', 'recent_1']); a1 = loso(m1, (cond[m1] == 'random').astype(int) if False else (cond == 'random').astype(int))
m2 = np.isin(cond, ['bad_instance', 'random', 'recent_1']); a2 = loso(m2, (cond == 'bad_instance').astype(int))
print(f"n contexts: control {m1.sum()}, selected-vs-unbiased {m2.sum()}; layers {X.shape[1]}")
print("layer | control (random vs recent_1) | selected vs unbiased")
for L in range(X.shape[1]): print(f"{L:5d} | {a1[L]:.2f} | {a2[L]:.2f}")
print(f"mean  | {a1.mean():.2f} | {a2.mean():.2f}")
