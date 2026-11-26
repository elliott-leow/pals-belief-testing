"""Round 2. Test-retest using near-duplicate questions in one topic (different question, independently answered) and question-form effects.
Usage: clariq_round2.py <clariq_dir> <ceig.json.rows>"""
import csv
import json
import sys
from collections import defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

root, rowsf = sys.argv[1], sys.argv[2]
csv.field_size_limit(10**7)
raw = []
for f in ("train", "dev"):
    raw += list(csv.DictReader(open(f"{root}/{f}.tsv"), delimiter="\t"))
meta = {(r["topic_id"], r["facet_id"], r["question_id"]): r for r in raw}
rows = json.load(open(rowsf))
for r in rows:
    m = meta[(r["topic_id"], r["facet_id"], r["question_id"])]; r["q"] = m["question"]; r["a"] = m["answer"]; r["f"] = m["facet_desc"]; r["D"] = m["initial_request"]
rng = np.random.default_rng(0)
byq, fac = defaultdict(list), defaultdict(set)
for r in rows:
    byq[(r["topic_id"], r["question_id"])].append(r); fac[r["topic_id"]].add(r["facet_id"])
ceig = {k: np.mean([r["delta"] for r in v]) for k, v in byq.items()}
qt = defaultdict(list)
for k in ceig:
    qt[k[0]].append(k)


def near_dup(score, kind, thr=0.5):
    v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(byq[k][0]["q"] for k in ceig)
    A, B, Ar, Br = [], [], [], []
    for t, ks in qt.items():
        if len(ks) < 4:
            continue
        M = v.transform([byq[k][0]["q"] for k in ks]); S = (M @ M.T).toarray(); np.fill_diagonal(S, -1)
        c = np.array([score(k) for k in ks]); c = c - c.mean()
        for i, j in zip(*np.where(np.triu(S, 1) >= thr)):
            A.append(c[i]); B.append(c[j])
            o = rng.integers(len(ks))
            while o == i or o == j:
                o = rng.integers(len(ks))
            Ar.append(c[i]); Br.append(c[o])
    A, B, Ar, Br = map(np.array, (A, B, Ar, Br))
    bs = [np.corrcoef(*(lambda i: (A[i], B[i]))(rng.integers(0, len(A), len(A))))[0, 1] for _ in range(1000)]
    print(f"  {kind}: {len(A)} near-duplicate pairs (cosine>={thr}), r={np.corrcoef(A, B)[0, 1]:.3f} CI [{np.percentile(bs, 2.5):.3f},{np.percentile(bs, 97.5):.3f}]; unrelated pairs r={np.corrcoef(Ar, Br)[0, 1]:+.3f}")


def string_partition_eig(k):
    """No model. Exact MI if distinct normalised answer strings were distinct outcomes: an upper bound with sparse cells, only for this check."""
    ans = [r["a"].strip().lower() for r in byq[k]]; n = len(ans); c = defaultdict(int)
    for a in ans:
        c[a] += 1
    return np.log(n) - sum(v * np.log(v) for v in c.values()) / n


print("Test-retest of within-topic CEIG differences:")
for thr in (0.4, 0.6):
    near_dup(lambda k: ceig[k], "CEIG, cross-fit f1", thr)
near_dup(string_partition_eig, "answer-string partition")
same = np.array([len({r["a"].strip().lower() for r in byq[k]}) == 1 for k in ceig]); cv = np.array(list(ceig.values()))
print(f"cells with one identical answer under all facets: share {same.mean():.3f}, mean CEIG {cv[same].mean():+.3f}, others {cv[~same].mean():+.3f}")
print(f"answers shorter than 3 tokens: share {np.mean([len(r['a'].split()) < 3 for r in rows]):.3f}, mean Delta {np.mean([r['delta'] for r in rows if len(r['a'].split()) < 3]):+.3f}, longer {np.mean([r['delta'] for r in rows if len(r['a'].split()) >= 3]):+.3f}")

form = lambda q: q.strip().split()[0].lower() if q.strip() else ""
groups = defaultdict(lambda: defaultdict(list))
for k in ceig:
    w = form(byq[k][0]["q"]); groups[w][k[0]].append(ceig[k])
top = sorted(groups, key=lambda w: -sum(len(v) for v in groups[w].values()))[:12]
mean_t = {t: np.mean([ceig[k] for k in ks]) for t, ks in qt.items()}
print("question opening word: n, within-topic CEIG deviation [topic-bootstrap CI]")
for w in top:
    d = np.array([np.mean(v) - mean_t[t] for t, v in groups[w].items()]); bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]
    print(f"  {w:10s} n={sum(len(v) for v in groups[w].values()):5d} {d.mean():+.3f} [{np.percentile(bs, 2.5):+.3f},{np.percentile(bs, 97.5):+.3f}]")
