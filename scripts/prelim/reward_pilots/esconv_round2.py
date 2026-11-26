"""ESConv with a richer pre-chat target: which person's recorded situation is this? Y = the seeker's own pre-chat free-text situation among K candidates:
the true one plus K-1 from other dialogues with the same problem type. Uniform design over K is the prior given problem type only; f0 scores D, f1 scores D+reply.
Then split-half reliability of question types across dialogues. No LLM. Usage: esconv_round2.py <ESConv.json>"""
import json
import sys
from collections import defaultdict

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold

E = json.load(open(sys.argv[1])); rng = np.random.default_rng(0); K = 8
rows = []
for di, e in enumerate(E):
    turns = []
    for t in e["dialog"]:
        if turns and turns[-1][0] == t["speaker"]:
            turns[-1][1] += " " + t["content"].strip()
            if t["speaker"] == "supporter":
                turns[-1][2].append(t.get("annotation", {}).get("strategy"))
        else:
            turns.append([t["speaker"], t["content"].strip(), [t.get("annotation", {}).get("strategy")]])
    for i in range(1, len(turns) - 1):
        if turns[i][0] == "supporter" and "Question" in turns[i][2] and "?" in turns[i][1]:
            D = " ".join(x[1] for x in turns[:i] if x[0] == "seeker")
            if D.strip():
                rows.append(dict(d=di, D=D, q=turns[i][1], a=turns[i + 1][1], pos=i, prob=e["problem_type"], sit=e["situation"]))
byp = defaultdict(list)
for di, e in enumerate(E):
    if (e.get("situation") or "").strip():
        byp[e["problem_type"]].append(di)
rows = [r for r in rows if len(byp[r["prob"]]) >= K and r["sit"].strip()]
print("rows", len(rows), "dialogues", len({r["d"] for r in rows}))
for r in rows:
    others = [x for x in byp[r["prob"]] if x != r["d"]]; c = list(rng.choice(others, K - 1, replace=False)); r["cand"] = [E[x]["situation"] for x in c]; r["cand"].insert(int(rng.integers(K)), r["sit"]); r["y"] = r["cand"].index(r["sit"])
y = np.array([r["y"] for r in rows]); g = np.array([r["d"] for r in rows])


def feats(v, texts, r):
    T = v.transform(texts); C = v.transform(r["cand"]); return (T @ C.T).toarray()


def X_for(v, batch, kind):
    out = []
    for r in batch:
        fD = feats(v, [r["D"]], r).ravel(); fa = feats(v, [r["a"]], r).ravel(); fq = feats(v, [r["q"]], r).ravel()
        x = np.stack([fD] if kind == "D" else [fD, fa, fD * fa, fq, fq * fa], 1); out.append(x - x.mean(0))
    return np.stack(out)


def fit(X, yy, l2=1e-3):
    X = torch.tensor(X, dtype=torch.float32); w = torch.zeros(X.shape[2], requires_grad=True); o = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe"); Y = torch.tensor(yy)

    def c():
        o.zero_grad(); l = torch.nn.functional.cross_entropy(X @ w, Y) + l2 * (w ** 2).sum(); l.backward(); return l
    o.step(c); return w.detach()


d0, d1, cor0, cor1 = [np.zeros(len(rows)) for _ in range(4)]
for tr, te in GroupKFold(5, shuffle=True, random_state=0).split(y, groups=g):
    trr = [rows[i] for i in tr]; ter = [rows[i] for i in te]
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit([r["D"] for r in trr] + [r["a"] for r in trr] + [r["q"] for r in trr] + [r["sit"] for r in trr])
    for kind, store, cs in (("D", d0, cor0), ("full", d1, cor1)):
        w = fit(X_for(v, trr, kind), y[tr]); s = torch.tensor(X_for(v, ter, kind), dtype=torch.float32) @ w
        store[te] = torch.log_softmax(s, -1)[torch.arange(len(te)), torch.tensor(y[te])].numpy(); cs[te] = (s.argmax(1).numpy() == y[te])
gain = d1 - d0; ds = np.unique(g); by = {d: np.where(g == d)[0] for d in ds}
bs = [gain[np.concatenate([by[d] for d in rng.choice(ds, len(ds))])].mean() for _ in range(1000)]
print(f"K={K}: chance {1 / K:.3f}, entropy {np.log(K):.3f}. After D: top-1 {cor0.mean():.3f}, remaining {-d0.mean():.3f}. After reply: top-1 {cor1.mean():.3f}. Gain {gain.mean():+.3f} CI [{np.percentile(bs, 2.5):+.3f},{np.percentile(bs, 97.5):+.3f}]")
qv = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2).fit(r["q"] for r in rows); Z = TruncatedSVD(50, random_state=0).fit_transform(qv.transform(r["q"] for r in rows))
# adjust for how much D has already settled and position, so type comparisons are not simply earlier-versus-later
A = np.c_[np.ones(len(rows)), d0, np.log1p([r["pos"] for r in rows])]; res = gain - A @ np.linalg.lstsq(A, gain, rcond=None)[0]
for K2 in (12, 30):
    lab = KMeans(K2, n_init=5, random_state=0).fit_predict(Z); rs = []
    for s in range(100):
        p = np.random.default_rng(s).permutation(ds); h = set(p[:len(p) // 2]); m = np.array([x in h for x in g]); a = np.array([res[(lab == c) & m].mean() for c in range(K2)]); b = np.array([res[(lab == c) & ~m].mean() for c in range(K2)]); ok = ~np.isnan(a) & ~np.isnan(b); rs.append(np.corrcoef(a[ok], b[ok])[0, 1])
    print(f"  {K2} question types, split across dialogues: r={np.mean(rs):+.3f} [{np.percentile(rs, 5):+.3f},{np.percentile(rs, 95):+.3f}]; between-type sd {np.std([res[lab == c].mean() for c in range(K2)]):.3f}")
    if K2 == 12:
        for c in np.argsort([res[lab == c].mean() for c in range(K2)]):
            i = np.where(lab == c)[0]; ex = rows[i[np.argmin(np.linalg.norm(Z[i] - Z[i].mean(0), axis=1))]]["q"][:70]
            print(f"    {res[i].mean():+.3f} n={len(i):4d} {ex}")
