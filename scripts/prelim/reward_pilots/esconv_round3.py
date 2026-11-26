"""Stress tests on ESConv. Y = the seeker's own pre-chat situation among K candidates with the same problem type.
Tests: strata; replies after non-questions; shuffled-reply negative control; K sensitivity; predicting gain from question text on held-out dialogues; matched-context ranking; seeker feedback vs gain.
Usage: esconv_round3.py <ESConv.json>"""
import json
import sys
from collections import defaultdict

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

E = json.load(open(sys.argv[1])); rng = np.random.default_rng(0)
all_rows = []
for di, e in enumerate(E):
    turns = []
    for t in e["dialog"]:
        a = t.get("annotation", {})
        if turns and turns[-1]["s"] == t["speaker"]:
            turns[-1]["x"] += " " + t["content"].strip()
            if a.get("strategy"):
                turns[-1]["st"].append(a["strategy"])
            if a.get("feedback"):
                turns[-1]["fb"] = a["feedback"]
        else:
            turns.append(dict(s=t["speaker"], x=t["content"].strip(), st=[a["strategy"]] if a.get("strategy") else [], fb=a.get("feedback")))
    for i in range(1, len(turns) - 1):
        if turns[i]["s"] != "supporter":
            continue
        D = " ".join(x["x"] for x in turns[:i] if x["s"] == "seeker")
        if not D.strip():
            continue
        isq = "Question" in turns[i]["st"] and "?" in turns[i]["x"]
        fb = next((x["fb"] for x in turns[i + 1:i + 4] if x["s"] == "seeker" and x["fb"]), None)
        prev_fb = next((x["fb"] for x in reversed(turns[:i]) if x["s"] == "seeker" and x["fb"]), None)
        all_rows.append(dict(d=di, D=D, q=turns[i]["x"], a=turns[i + 1]["x"], pos=i, isq=isq, prob=e["problem_type"], sit=e["situation"], st=turns[i]["st"], fb=int(fb) if fb else None, pfb=int(prev_fb) if prev_fb else None))
byp = defaultdict(list)
for di, e in enumerate(E):
    if (e.get("situation") or "").strip():
        byp[e["problem_type"]].append(di)
all_rows = [r for r in all_rows if r["sit"].strip()]


def build(K, seed=0, shuffle_replies=False):
    r2 = np.random.default_rng(seed)
    R = [dict(r) for r in all_rows if len(byp[r["prob"]]) >= K]
    if shuffle_replies:
        for p in {r["prob"] for r in R}:                                   # derangement across dialogues within a problem type
            qi = [i for i, r in enumerate(R) if r["isq"] and r["prob"] == p]; order = r2.permutation(qi); replies = [R[i]["a"] for i in order]
            for k, i in enumerate(order):
                j = (k + 1) % len(order)
                while R[order[j]]["d"] == R[i]["d"]:
                    j = (j + 1) % len(order)
                R[i]["a"] = replies[j]
    for r in R:
        o = [x for x in byp[r["prob"]] if x != r["d"]]; c = [E[x]["situation"] for x in r2.choice(o, K - 1, replace=False)]; c.insert(int(r2.integers(K)), r["sit"]); r["cand"] = c; r["y"] = c.index(r["sit"])
    return R


def X_for(v, batch, kind):
    out = []
    for r in batch:
        C = v.transform(r["cand"]); fD = (v.transform([r["D"]]) @ C.T).toarray().ravel()
        if kind == "D":
            x = np.stack([fD], 1)
        else:
            fa = (v.transform([r["a"]]) @ C.T).toarray().ravel(); fq = (v.transform([r["q"]]) @ C.T).toarray().ravel(); x = np.stack([fD, fa, fD * fa, fq, fq * fa], 1)
        out.append(x - x.mean(0))
    return np.stack(out)


def fit(X, yy, l2=1e-3):
    X = torch.tensor(X, dtype=torch.float32); w = torch.zeros(X.shape[2], requires_grad=True); o = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe"); Y = torch.tensor(yy)

    def c():
        o.zero_grad(); l = torch.nn.functional.cross_entropy(X @ w, Y) + l2 * (w ** 2).sum(); l.backward(); return l
    o.step(c); return w.detach()


def gains(R):
    y = np.array([r["y"] for r in R]); g = np.array([r["d"] for r in R]); d0, d1 = np.zeros(len(R)), np.zeros(len(R))
    for tr, te in GroupKFold(5, shuffle=True, random_state=0).split(y, groups=g):
        trr = [R[i] for i in tr]; ter = [R[i] for i in te]
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit([r["D"] for r in trr] + [r["a"] for r in trr] + [r["q"] for r in trr] + [r["sit"] for r in trr])
        for kind, store in (("D", d0), ("full", d1)):
            w = fit(X_for(v, trr, kind), y[tr]); s = torch.tensor(X_for(v, ter, kind), dtype=torch.float32) @ w
            store[te] = torch.log_softmax(s, -1)[torch.arange(len(te)), torch.tensor(y[te])].numpy()
    return d0, d1, g


def ci(x, g):
    ds = np.unique(g); by = {d: np.where(g == d)[0] for d in ds}; b = [x[np.concatenate([by[d] for d in rng.choice(ds, len(ds))])].mean() for _ in range(600)]
    return f"{x.mean():+.3f} [{np.percentile(b, 2.5):+.3f},{np.percentile(b, 97.5):+.3f}]"


R = build(8); d0, d1, g = gains(R); gain = d1 - d0; isq = np.array([r["isq"] for r in R]); pos = np.array([r["pos"] for r in R])
print(f"rows {len(R)}; question rows {isq.sum()}. gain after real questions {ci(gain[isq], g[isq])}, after non-question supporter turns {ci(gain[~isq], g[~isq])}")
for lo, hi in ((1, 3), (3, 7), (7, 15), (15, 99)):
    m = (pos >= lo) & (pos < hi); mq = m & isq; mn = m & ~isq
    print(f"  turn {lo}-{hi}: remaining {-d0[m].mean():.3f}; question {gain[mq].mean():+.3f} (n={mq.sum()}), non-question {gain[mn].mean():+.3f} (n={mn.sum()})")

for K in (4, 16):
    Rk = build(K); a, b, gk = gains(Rk); m = np.array([r["isq"] for r in Rk]); print(f"K={K}: entropy {np.log(K):.2f}, remaining after D {-a.mean():.3f}, gain after questions {ci((b - a)[m], gk[m])}")
Rs = build(8, shuffle_replies=True); a, b, gs = gains(Rs); m = np.array([r["isq"] for r in Rs]); print(f"negative control, replies swapped between dialogues with the same problem: gain {ci((b - a)[m], gs[m])}")

idx = np.where(isq)[0]; Q = [R[i] for i in idx]; G = gain[idx]; D0 = d0[idx]; P = pos[idx]; dg = g[idx]
qv = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2).fit(r["q"] for r in Q); Z = TruncatedSVD(50, random_state=0).fit_transform(qv.transform(r["q"] for r in Q))
A = np.c_[np.ones(len(Q)), D0, np.log1p(P)]; res = G - A @ np.linalg.lstsq(A, G, rcond=None)[0]
for name, mask in (("all", np.ones(len(Q), bool)), ("turn>=5", P >= 5), ("turn>=9", P >= 9)):
    for K2 in (12, 30):
        lab = KMeans(K2, n_init=5, random_state=0).fit_predict(Z); rs = []; ds = np.unique(dg[mask])
        for s in range(100):
            p = np.random.default_rng(s).permutation(ds); h = set(p[:len(p) // 2]); m = np.array([x in h for x in dg]); a = []; b = []
            for c in range(K2):
                u = (lab == c) & mask
                if (u & m).sum() >= 8 and (u & ~m).sum() >= 8:
                    a.append(res[u & m].mean()); b.append(res[u & ~m].mean())
            rs.append(np.corrcoef(a, b)[0, 1])
        print(f"  type reliability {name}, {K2} types: r={np.mean(rs):+.3f} [{np.percentile(rs, 5):+.3f},{np.percentile(rs, 95):+.3f}] ({len(a)} types usable)")

# Predict gain for new dialogues from question text and context summary, no reply used.
pred = np.zeros(len(Q))
for tr, te in GroupKFold(5, shuffle=True, random_state=1).split(G, groups=dg):
    vv = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2).fit(Q[i]["q"] for i in tr); sv = TruncatedSVD(60, random_state=0).fit(vv.transform(Q[i]["q"] for i in tr))
    F = lambda ii: np.c_[sv.transform(vv.transform(Q[i]["q"] for i in ii)), D0[ii], np.log1p(P[ii])]
    pred[te] = Ridge(alpha=30).fit(F(tr), G[tr]).predict(F(te))
print(f"\npredict gain from question text on new dialogues: spearman {spearmanr(pred, G).statistic:.3f}")
base = np.zeros(len(Q))
for tr, te in GroupKFold(5, shuffle=True, random_state=1).split(G, groups=dg):
    F = lambda ii: np.c_[D0[ii], np.log1p(P[ii])]; base[te] = Ridge(alpha=1).fit(F(tr), G[tr]).predict(F(te))
print(f"context summary alone: spearman {spearmanr(base, G).statistic:.3f}; residual gain vs residual prediction spearman {spearmanr(pred - base, G - base).statistic:.3f}")
q5 = np.quantile(pred - base, [.2, .8]); hi = (pred - base) >= q5[1]; lo = (pred - base) <= q5[0]
print(f"top vs bottom quintile of question effect, held out: {(G - base)[hi].mean():+.3f} vs {(G - base)[lo].mean():+.3f}, difference {(G - base)[hi].mean() - (G - base)[lo].mean():+.3f}")
# Matched pairs: different dialogues, same problem type, position within 1, remaining entropy within 0.1.
wins = tot = 0; prob = np.array([r["prob"] for r in Q])
for i in rng.choice(len(Q), 2500):
    c = np.where((prob == prob[i]) & (np.abs(P - P[i]) <= 1) & (np.abs(D0 - D0[i]) < 0.1) & (dg != dg[i]))[0]
    if len(c) == 0:
        continue
    j = rng.choice(c)
    if abs((pred - base)[i] - (pred - base)[j]) < 1e-6:
        continue
    tot += 1; wins += ((pred - base)[i] > (pred - base)[j]) == (G[i] > G[j])
print(f"matched-context ranking accuracy {wins / tot:.3f} over {tot} pairs (0.5 = chance)")
fb = np.array([r["fb"] if r["fb"] else np.nan for r in Q], float); pf = np.array([r["pfb"] if r["pfb"] else np.nan for r in Q], float); ok = ~np.isnan(fb) & ~np.isnan(pf)
print(f"seeker feedback after the question, change from previous rating, mean {(fb - pf)[ok].mean():+.3f}; n={ok.sum()}; spearman with held-out question effect {spearmanr((pred - base)[ok], (fb - pf)[ok]).statistic:+.3f}; with feedback level {spearmanr((pred - base)[ok], fb[ok]).statistic:+.3f}")
lab = KMeans(12, n_init=5, random_state=0).fit_predict(Z)
print("types: mean residual gain, feedback change, example")
for c in np.argsort([res[lab == c].mean() for c in range(12)]):
    i = np.where(lab == c)[0]; ex = Q[i[np.argmin(np.linalg.norm(Z[i] - Z[i].mean(0), axis=1))]]["q"][:60]; m = ok[i]
    print(f"  {res[i].mean():+.3f} fb {(fb - pf)[i][m].mean():+.3f} n={len(i):4d} {ex}")
