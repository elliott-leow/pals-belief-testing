"""Checks B-E and the question filter for batched form labels (docs/QUOTE_MODEL_TEST.md). No LLM. Usage: form_check.py <S> <catalog> <ids.json> <h1.json> <s1.json> <h2.json> <retest_ids.json>"""
import json
import sys

import numpy as np
from scipy.stats import spearmanr

S, cf, idf, fh, fs, fh2, rf = sys.argv[1:8]; C = json.load(open(cf)); T = len(C); ns = np.array([len(c["o"]) for c in C]); sets = np.array([c.get("set") for c in C]); isq = sets != "control"
ld = lambda f: {i: v["lab"] for i, v in json.load(open(f)).items()}; H, Sn, H2 = ld(fh), ld(fs), ld(fh2); E = np.load(f"{S}/cache/eval_state.npz"); pos = {int(i): a for a, i in enumerate(E["S"])}
ids = [str(i) for i in json.load(open(idf)) if str(i) in H and str(i) in Sn]; n = len(ids); y = E["yS"][[pos[int(i)] for i in ids]]; print("posts with both models", n)
A = np.array([[H[i][str(j)] for j in range(T)] for i in ids]); B = np.array([[Sn[i][str(j)] for j in range(T)] for i in ids]); rr = [str(i) for i in json.load(open(rf)) if str(i) in H and str(i) in H2]; A1 = np.array([[H[i][str(j)] for j in range(T)] for i in rr]); A2 = np.array([[H2[i][str(j)] for j in range(T)] for i in rr])
def kap(a, b):
    a = a.ravel(); b = b.ravel(); po = (a == b).mean(); pe = sum((a == v).mean() * (b == v).mean() for v in set(a.tolist()) | set(b.tolist())); return (po - pe) / (1 - pe) if pe < 1 else float("nan")
print("controls stated: Haiku", float((A != ns)[:, ~isq].mean()), "Sonnet", float((B != ns)[:, ~isq].mean()))
kb = kap(A1[:, isq], A2[:, isq]); kc = kap(A[:, isq], B[:, isq]); both = (A != ns) & (B != ns) & isq[None, :]; sa = (A == B)[both].mean()
print(f"B: Haiku retest kappa {kb:.3f} on {len(rr)} posts (need 0.80) {'PASS' if kb >= .8 else 'FAIL'}"); print(f"C: Haiku-Sonnet kappa {kc:.3f} (need 0.70), same answer {sa:.3f} n={both.sum()} (need 0.85) {'PASS' if kc >= .7 and sa >= .85 else 'FAIL'}")
r = np.random.default_rng(0)
def cmi(M, j):
    a = M[:, j]
    def mi(u):
        t = np.zeros((12, ns[j] + 1)); np.add.at(t, (u, a), 1); t /= t.sum(); py = t.sum(1, keepdims=True); pa = t.sum(0, keepdims=True); k = t > 0; return float((t[k] * np.log(t[k] / (py @ pa)[k])).sum())
    return mi(y) - np.mean([mi(r.permutation(y)) for _ in range(200)])
vh = np.array([cmi(A, j) for j in range(T)]); vs = np.array([cmi(B, j) for j in range(T)]); k = np.array([kap(A[:, j], B[:, j]) for j in range(T)]); sh = (A != ns).mean(0); ss = (B != ns).mean(0)
m = sets == "kept"; ia = np.where(m)[0]; ja, jb = ia[vh[m].argmax()], ia[vs[m].argmax()]; rD, sD, rE = np.corrcoef(vh[m], vs[m])[0, 1], spearmanr(vh[m], vs[m]).statistic, vs[ja] / vs[jb]
print(f"D: kept questions r {rD:.3f} (need 0.90), spearman {sD:.3f} (need 0.80) {'PASS' if rD >= .9 and sD >= .8 else 'FAIL'}"); print(f"E: Haiku top '{C[ja]['q'][:40]}', Sonnet top '{C[jb]['q'][:40]}', ratio {rE:.3f} (need 0.90) {'PASS' if rE >= .9 else 'FAIL'}")
join = isq & ~m & (k >= .6) & (np.minimum(sh, ss) >= .05); final = m | join
print("set kappa stated H S value H S question")
for j in np.argsort(-vh):
    if isq[j]:
        print(f"  {sets[j]:7s} {k[j]:+.2f} {sh[j]:.2f} {ss[j]:.2f} {vh[j]:+.3f} {vs[j]:+.3f} {'IN' if final[j] else '--'} {C[j]['q'][:54]}")
print(f"final catalog {final.sum()} questions: r {np.corrcoef(vh[final], vs[final])[0, 1]:.3f}, spearman {spearmanr(vh[final], vs[final]).statistic:.3f}"); json.dump([int(j) for j in np.where(final)[0]], open(f"{S}/form/final_v4.json", "w"))
