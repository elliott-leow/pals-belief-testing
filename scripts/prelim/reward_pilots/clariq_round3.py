"""Round 3. Is the null an evaluator limit? Add offline NLI features to f1 (a small pretrained entailment model, diagnostic only). Then measure:
replicate cells (human multi-turn file vs main table), split-half at the level of question types across topics, test-retest on near-duplicates.
Usage: clariq_round3.py <clariq_dir> <cache_dir>"""
import csv
import os
import sys
from collections import defaultdict

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from transformers import AutoModelForSequenceClassification, AutoTokenizer

root, cache = sys.argv[1], sys.argv[2]
csv.field_size_limit(10**7)
rows = []
for f in ("train", "dev"):
    rows += list(csv.DictReader(open(f"{root}/{f}.tsv"), delimiter="\t"))
rows = [r for r in rows if (r["question"] or "").strip() and (r["answer"] or "").strip()]
fac = defaultdict(dict); cell = defaultdict(dict)
for r in rows:
    fac[r["topic_id"]][r["facet_id"]] = r["facet_desc"]; cell[(r["topic_id"], r["question_id"])][r["facet_id"]] = r
main = {(r["topic_id"], r["facet_id"], r["question"].strip().lower()): r["answer"].strip().lower() for r in rows}
rows = [r for k, v in cell.items() if set(v) == set(fac[k[0]]) and len(fac[k[0]]) >= 2 for r in v.values()]
print("rows", len(rows))

mt = list(csv.DictReader(open(f"{root}/multi_turn_human_generated_data.tsv"), delimiter="\t"))
same = tot = 0; ex = []
for r in mt:
    for i in (1, 2, 3):
        k = (r["topic_id"], r["facet_id"], (r.get(f"question{i}") or "").strip().lower())
        if k in main:
            tot += 1; a = (r.get(f"answer{i}") or "").strip().lower(); same += a == main[k]
            if len(ex) < 6 and a != main[k]:
                ex.append((k[2][:50], main[k][:50], a[:50]))
print(f"human replicate cells found in main table: {tot}; identical answers {same}"); [print("   ", e) for e in ex]

fn = f"{cache}/nli.npy"
pairs = [(f"Question: {r['question']} Answer: {r['answer']}", f"The person wants: {fac[r['topic_id']][f]}") for r in rows for f in fac[r["topic_id"]]]
if os.path.exists(fn):
    N = np.load(fn)
else:
    name = "cross-encoder/nli-MiniLM2-L6-H768"; tok = AutoTokenizer.from_pretrained(name); dev = "mps" if torch.backends.mps.is_available() else "cpu"
    m = AutoModelForSequenceClassification.from_pretrained(name).to(dev); m.train(False); out = []
    with torch.no_grad():
        for i in range(0, len(pairs), 128):
            b = tok([p[0] for p in pairs[i:i + 128]], [p[1] for p in pairs[i:i + 128]], padding=True, truncation=True, max_length=96, return_tensors="pt").to(dev)
            out.append(torch.log_softmax(m(**b).logits, -1).cpu().numpy())
            if i % 12800 == 0:
                print("nli", i, len(pairs), flush=True)
    N = np.concatenate(out); np.save(fn, N); print("id2label", m.config.id2label)

tid = np.array([r["topic_id"] for r in rows]); g = []; y = []
for r in rows:
    fs = list(fac[r["topic_id"]]); g.append(len(fs)); y.append(fs.index(r["facet_id"]))
g, y = np.array(g), np.array(y)
st = np.r_[0, np.cumsum(g)[:-1]]


def tfidf_feats(tr_rows, all_rows):
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit([r["question"] for r in tr_rows] + [r["answer"] for r in tr_rows] + [d for t in {r["topic_id"] for r in tr_rows} for d in fac[t].values()])
    A = v.transform([r["answer"] for r in all_rows]); Q = v.transform([r["question"] for r in all_rows]); out = []
    for i, r in enumerate(all_rows):
        Fm = v.transform(list(fac[r["topic_id"]].values())); ca = (A[i] @ Fm.T).toarray().ravel(); cq = (Q[i] @ Fm.T).toarray().ravel()
        out.append(np.stack([ca, cq, ca * cq], 1))
    return np.concatenate(out)


def fit(X, gg, yy, l2=1e-3):
    X = torch.tensor(X, dtype=torch.float32); w = torch.zeros(X.shape[1], requires_grad=True); ss = torch.tensor(np.r_[0, np.cumsum(gg)[:-1]]); o = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")

    def c():
        o.zero_grad(); s = X @ w; pad = torch.nn.utils.rnn.pad_sequence(list(torch.split(s, gg.tolist())), batch_first=True, padding_value=-1e4)
        l = -(s[ss + torch.tensor(yy)] - torch.logsumexp(pad, 1)).mean() + l2 * (w ** 2).sum(); l.backward(); return l
    o.step(c); return w.detach().numpy()


def lp(X, gg, yy, w, T=1.0):
    s = X @ w / T; r = np.zeros(len(gg)); at = 0
    for i, n in enumerate(gg):
        v = s[at:at + n]; r[i] = v[yy[i]] - np.logaddexp.reduce(v); at += n
    return r


def crossfit(use_nli):
    delta, cor = np.zeros(len(rows)), np.zeros(len(rows))
    for tr, te in GroupKFold(5, shuffle=True, random_state=0).split(y, groups=tid):
        X = tfidf_feats([rows[i] for i in tr], rows)
        if use_nli:
            X = np.concatenate([X, N], 1)
        at = 0; X = X.copy()
        for n in g:
            X[at:at + n] -= X[at:at + n].mean(0); at += n
        idx = [np.arange(st[i], st[i] + g[i]) for i in range(len(rows))]
        ts = sorted(set(tid[tr])); cal = set(np.random.default_rng(0).choice(ts, len(ts) // 6, replace=False))
        f = np.array([i for i in tr if tid[i] not in cal]); c = np.array([i for i in tr if tid[i] in cal])
        w = fit(np.concatenate([X[idx[i]] for i in f]), g[f], y[f])
        Xc = np.concatenate([X[idx[i]] for i in c]); Ts = np.exp(np.linspace(-1.5, 2.5, 41)); T = Ts[np.argmax([lp(Xc, g[c], y[c], w, t).mean() for t in Ts])]
        Xe = np.concatenate([X[idx[i]] for i in te]); delta[te] = lp(Xe, g[te], y[te], w, T) + np.log(g[te])
        at = 0
        for k, i in enumerate(te):
            cor[i] = float((Xe[at:at + g[i]] @ w).argmax() == y[i]); at += g[i]
    return delta, cor


rng = np.random.default_rng(0)
qs = [(r["topic_id"], r["question_id"]) for r in rows]
uq = sorted(set(qs)); qi = {k: i for i, k in enumerate(uq)}; qix = np.array([qi[k] for k in qs])
qtext = {}
for r, k in zip(rows, qs):
    qtext[k] = r["question"]
Vq = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(qtext.values()); Z = TruncatedSVD(50, random_state=0).fit_transform(Vq.transform([qtext[k] for k in uq]))
types = {K: KMeans(K, n_init=5, random_state=0).fit_predict(Z) for K in (12, 30)}
topic_of = np.array([k[0] for k in uq]); ts_all = sorted(set(topic_of))


def report(name, delta, cor):
    ce = np.bincount(qix, delta) / np.bincount(qix)
    dev = ce.copy()
    for t in ts_all:
        m = topic_of == t; dev[m] -= ce[m].mean()
    M = Vq.transform([qtext[k] for k in uq]); A, B, Ar, Br = [], [], [], []
    for t in ts_all:
        i = np.where(topic_of == t)[0]
        if len(i) < 4:
            continue
        S = (M[i] @ M[i].T).toarray()
        for a, b in zip(*np.where(np.triu(S, 1) >= 0.4)):
            A.append(dev[i[a]]); B.append(dev[i[b]]); o = i[rng.integers(len(i))]; Ar.append(dev[i[a]]); Br.append(dev[o])
    print(f"\n{name}: gain {delta.mean():.3f}, top-1 {cor.mean():.3f}; within-topic sd {np.mean([ce[topic_of == t].std() for t in ts_all]):.3f}; near-dup r {np.corrcoef(A, B)[0, 1]:+.3f} vs unrelated {np.corrcoef(Ar, Br)[0, 1]:+.3f} (n={len(A)})")
    for K, lab in types.items():
        rs = []
        for s in range(100):
            p = np.random.default_rng(s).permutation(ts_all); h = set(p[:len(p) // 2]); a = np.full(K, np.nan); b = np.full(K, np.nan)
            mk = np.array([t in h for t in topic_of])
            for c in range(K):
                u = lab == c
                if (u & mk).sum() >= 5 and (u & ~mk).sum() >= 5:
                    a[c] = dev[u & mk].mean(); b[c] = dev[u & ~mk].mean()
            ok = ~np.isnan(a) & ~np.isnan(b); rs.append(np.corrcoef(a[ok], b[ok])[0, 1])
        print(f"   {K} question types, split across topics: r={np.mean(rs):+.3f} [{np.percentile(rs, 5):+.3f},{np.percentile(rs, 95):+.3f}]; between-type sd {np.nanstd([dev[lab == c].mean() for c in range(K)]):.3f}")


report("TF-IDF f1", *crossfit(False))
d, c = crossfit(True); report("TF-IDF + NLI f1", d, c)
np.save(f"{cache}/delta_nli.npy", d)
short = np.array([len(r["answer"].split()) < 3 for r in rows]); print(f"with NLI: short answers Delta {d[short].mean():+.3f}, longer {d[~short].mean():+.3f}")
