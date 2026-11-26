"""Agreement of a rubric's passes, per question and overall, with the old rubric on the same posts as a reference. No LLM calls. Usage: rubric_diag.py <S> <ids.json> <rubric prefix>"""
import json
import sys

import numpy as np

S, idf, pre = sys.argv[1:4]; Q = json.load(open(f"{S}/cache/cross_rmhd_q.json")); T = len(Q); ids = [str(i) for i in json.load(open(idf))]; isq = np.arange(T) < T - 4
Old = {"oH1": json.load(open(f"{S}/cache/llm_table.json")), "oH2": json.load(open(f"{S}/rel/haiku2.json")), "oS1": json.load(open(f"{S}/rel/sonnet1.json")), "oS2": json.load(open(f"{S}/rel/sonnet2.json"))}
New = {k: json.load(open(f"{S}/rub/{pre}_{k}.json")) for k in sys.argv[4:]}; All = {**Old, **New}
ids = [i for i in ids if all(i in v for v in All.values())]; n = len(ids); print("posts", n)
ans = {k: np.array([[bool(v[i].get(str(j))) for j in range(T)] for i in ids]) for k, v in All.items()}
def kap(a, b):
    po = (a == b).mean(); pa, pb = a.mean(), b.mean(); pe = pa * pb + (1 - pa) * (1 - pb); return (po - pe) / (1 - pe) if pe < 1 else float("nan")
print("answered rate", {k: round(float(a[:, isq].mean()), 3) for k, a in ans.items()}, "controls", {k: round(float(a[:, ~isq].mean()), 4) for k, a in ans.items()})
def boot(f):
    r = np.random.default_rng(0); b = [f(r.integers(0, n, n)) for _ in range(500)]; return f"[{np.percentile(b, 2.5):+.3f},{np.percentile(b, 97.5):+.3f}]"
K = lambda x, y: (lambda i=None: kap(ans[x][:, isq] if i is None else ans[x][i][:, isq], ans[y][:, isq] if i is None else ans[y][i][:, isq]))
pairs = [("oH1", "oH2"), ("oS1", "oS2"), ("oH1", "oS1"), ("oH2", "oS2")] + [(a, b) for ii, a in enumerate(New) for b in list(New)[ii + 1:]]
for a, b in pairs:
    f = K(a, b); print(f"  kappa {a},{b}: {f():.3f} {boot(f)}")
kq = lambda a, b, j: kap(ans[a][:, j], ans[b][:, j]); h = [k for k in New if "h" in k]; s = [k for k in New if "s" in k]; cross = [(a, b) for a in h for b in s]; withinH = (h[0], h[1]) if len(h) > 1 else None
print("question: old rates H,S; new rates by pass; new kappa between models; old kappa between models")
rows = sorted(np.where(isq)[0], key=lambda j: -np.mean([ans[k][:, j].mean() for k in New]))
for j in rows[:26]:
    print(f"  {j:2d} old {ans['oH1'][:, j].mean():.2f},{ans['oS1'][:, j].mean():.2f} new {' '.join(f'{ans[k][:, j].mean():.2f}' for k in New)} k {np.nanmean([kq(a, b, j) for a, b in cross]):+.2f} old k {kq('oH1', 'oS1', j):+.2f} {Q[j][:52]}")
pq = lambda k: ans[k][:, isq].mean(0); print("per-question answered-rate r between models", {f"{a},{b}": round(float(np.corrcoef(pq(a), pq(b))[0, 1]), 3) for a, b in cross + ([withinH] if withinH else []) + [("oH1", "oS1")]})
sent = lambda v, i, j: set(v[i].get(str(j), [])); jac = lambda a, b: (lambda L: (len(L), np.mean(L) if L else 0))([len(sent(New[a], i, j) & sent(New[b], i, j)) / len(sent(New[a], i, j) | sent(New[b], i, j)) for i in ids for j in range(T - 4) if sent(New[a], i, j) and sent(New[b], i, j)])
print("both answered, Jaccard of sentences:", {f"{a},{b}": (lambda r: (r[0], round(float(r[1]), 3)))(jac(a, b)) for a, b in cross + ([withinH] if withinH else [])}); print("sentences per answered row", {k: round(float(np.mean([len(v[i][str(j)]) for i in ids for j in range(T) if v[i].get(str(j))])), 2) for k, v in New.items()}, "share with 3 or more", {k: round(float(np.mean([len(v[i][str(j)]) >= 3 for i in ids for j in range(T) if v[i].get(str(j))])), 2) for k, v in New.items()})
