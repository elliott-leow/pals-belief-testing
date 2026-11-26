"""Permutation-corrected mutual information I(Y;A) per question, from closed-form labels. Stable on small samples; no prior, no LLM. Usage: form_mi.py <S> <catalog> <ids.json> name=path ..."""
import json
import sys

import numpy as np
from scipy.stats import spearmanr

S_, cf, idf = sys.argv[1:4]; C_ = json.load(open(cf)); T = len(C_); St = {k: json.load(open(v)) for k, v in (x.split("=") for x in sys.argv[4:])}; E = np.load(f"{S_}/cache/eval_state.npz"); pos = {int(i): a for a, i in enumerate(E["S"])}; ids = [int(i) for i in json.load(open(idf)) if all(str(i) in v for v in St.values())]; n = len(ids); y = E["yS"][[pos[i] for i in ids]]; C = int(E["yS"].max()) + 1; ns = np.array([len(c["o"]) for c in C_]); isq = np.array([c["kind"] != "control" for c in C_]); idx = np.where(isq)[0]; print("posts", n)
L = {k: np.array([[v[str(i)][str(j)] for j in range(T)] for i in ids]) for k, v in St.items()}; r = np.random.default_rng(0)
def mi(a, b):
    t = np.zeros((C, a.max() + 1)); np.add.at(t, (b, a), 1); t /= t.sum(); py = t.sum(1, keepdims=True); pa = t.sum(0, keepdims=True); m = t > 0; return float((t[m] * np.log(t[m] / (py @ pa)[m])).sum())
def cmi(A):
    o = np.zeros(T); nul = np.zeros((T, 200))
    for j in range(T):
        o[j] = mi(A[:, j], y)
        for s in range(200):
            nul[j, s] = mi(A[:, j], r.permutation(y))
    return o - nul.mean(1), nul.std(1), (o[None, :] >= nul.T).mean(0)
Res = {k: cmi(a) for k, a in L.items()}; v = {k: Res[k][0][isq] for k in Res}; names = list(L)
for k in names:
    print(f"{k}: mean corrected MI {v[k].mean():+.4f}; significant at 1% {np.sum(Res[k][2][isq] >= .99)} of {isq.sum()}; controls {Res[k][0][~isq].round(4).tolist()}")
for ii, a in enumerate(names):
    for b in names[ii + 1:]:
        ja, jb = idx[v[a].argmax()], idx[v[b].argmax()]; print(f"{a},{b}: r {np.corrcoef(v[a], v[b])[0, 1]:.3f}; spearman {spearmanr(v[a], v[b]).statistic:.3f}; top of {a} on {b} ratio {Res[b][0][ja] / Res[b][0][jb]:.3f}")
a = names[0]; o = np.argsort(-v[a]); print("question: corrected MI by pass; stated rate; top communities for the first answer option")
cl = ["adhd", "alcoholism", "anxiety", "autism", "bipolar", "bpd", "depression", "healthanx", "lonely", "ptsd", "schizo", "socanx"]
for k_ in o[:18]:
    j = idx[k_]; first = (L[a][:, j] == 0); rate = [first[y == c].mean() for c in range(C)]; top = np.argsort(rate)[::-1][:2]; print(f"  {' '.join(f'{Res[k][0][j]:+.3f}' for k in names)} stated {(L[a][:, j] != ns[j]).mean():.2f} {C_[j]['kind']:8s} {C_[j]['q'][:48]} | {[(cl[t], round(float(rate[t]), 2)) for t in top]}")
print("evidence and feeling questions:"); [print(f"  {' '.join(f'{Res[k][0][j]:+.3f}' for k in names)} {C_[j]['q'][:56]}") for j in idx if C_[j]["kind"] in ("evidence", "feeling")]
