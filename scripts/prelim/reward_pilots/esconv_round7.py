"""Second scorer on ESConv: TF-IDF cosines plus offline entailment features from a small pretrained NLI model. Run before RL only.
Questions: do type rankings agree with the first scorer, does the first band's result survive, and does a stronger scorer reveal signal in later turns?
Usage: esconv_round7.py <base.npz> <rows.json> <feats.npz> <cache_dir>"""
import json
import os
import sys

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

B = np.load(sys.argv[1]); rows = json.load(open(sys.argv[2])); Zf = np.load(sys.argv[3]); cache = sys.argv[4]; n = len(rows)
F, y, g, fold, pos = [Zf[k] for k in ("F", "y", "g", "fold", "pos")]; K = F.shape[1]; isq = np.array([r["isq"] for r in rows]); tb = np.digitize(pos, [4, 8, 14]); gain1 = B["d1"] - B["d0"]
print("keys in first row", list(rows[0].keys()))
E = json.load(open(sys.argv[5])); byp = {}
for di, e in enumerate(E):
    if (e.get("situation") or "").strip():
        byp.setdefault(e["problem_type"], []).append(di)
rng = np.random.default_rng(0); cands = []                                    # same draws, in the same order, as esconv_round4 and round5
for r in rows:
    o = [x for x in byp[r["prob"]] if x != int(r["d"])]; c = [E[x]["situation"] for x in rng.choice(o, K - 1, replace=False)]; c.insert(int(rng.integers(K)), r["sit"]); cands.append(c)
assert all(c[int(t)] == r["sit"] for c, t, r in zip(cands, y, rows)), "candidate sets do not match the cached targets"
print("candidate sets match cached targets")

fn = f"{cache}/esconv_nli.npz"
if os.path.exists(fn):
    z = np.load(fn); ND, NA = z["ND"], z["NA"]
else:
    name = "cross-encoder/nli-MiniLM2-L6-H768"; tok = AutoTokenizer.from_pretrained(name); dev = "mps" if torch.backends.mps.is_available() else "cpu"
    m = AutoModelForSequenceClassification.from_pretrained(name).to(dev); m.train(False)

    def run(prem):
        out = []
        pairs = [(p, c) for p, cs in zip(prem, cands) for c in cs]
        with torch.no_grad():
            for i in range(0, len(pairs), 256):
                b = tok([x[0] for x in pairs[i:i + 256]], [x[1] for x in pairs[i:i + 256]], padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
                out.append(torch.log_softmax(m(**b).logits, -1).cpu().numpy())
                if i % 51200 == 0:
                    print("nli", i, len(pairs), flush=True)
        return np.concatenate(out).reshape(n, K, 3)
    ND = run([" ".join(r["D"].split()[-90:]) for r in rows]); NA = run([r["q"][:200] + " " + r["a"] for r in rows]); np.savez(fn, ND=ND, NA=NA)


def fitscore(X):
    X = X - X.mean(1, keepdims=True); lp = np.zeros(n); X = X.astype(np.float32)
    for k in range(5):
        tr = fold != k; te = fold == k; Xt = torch.tensor(X[tr]); w = torch.zeros(X.shape[2], requires_grad=True); o = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe"); Y = torch.tensor(y[tr])

        def c():
            o.zero_grad(); l = torch.nn.functional.cross_entropy(Xt @ w, Y) + 1e-3 * (w ** 2).sum(); l.backward(); return l
        o.step(c); s = torch.log_softmax(torch.tensor(X[te]) @ w.detach(), -1); lp[te] = s[torch.arange(te.sum()), torch.tensor(y[te])].numpy()
    return lp


fD, fa, fq = F[:, :, 0], F[:, :, 1], F[:, :, 2]
d0 = fitscore(np.concatenate([fD[..., None], ND], 2)); d1 = fitscore(np.concatenate([fD[..., None], ND, fa[..., None], (fD * fa)[..., None], fq[..., None], (fq * fa)[..., None], NA], 2)); gain = d1 - d0
print(f"remaining after D: first scorer {-B['d0'].mean():.3f}, second {-d0.mean():.3f}. Mean gain: first {gain1.mean():+.3f}, second {gain.mean():+.3f}; row correlation {np.corrcoef(gain1, gain)[0, 1]:.3f}")
print("gain by band, question / continue, second scorer:", [(round(float(gain[(tb == b) & isq].mean()), 3), round(float(gain[(tb == b) & ~isq].mean()), 3)) for b in range(4)])

qi = np.where(isq)[0]; Zq = TruncatedSVD(50, random_state=0).fit_transform(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2).fit_transform(rows[i]["q"] for i in qi))
for T in (12, 30):
    lab = KMeans(T, n_init=5, random_state=0).fit_predict(Zq); act = np.full(n, T); act[qi] = lab
    for b in range(4):
        m = (tb == b) & isq; ts = [t for t in range(T) if ((act == t) & m).sum() >= 20]
        m1 = np.array([gain1[(act == t) & m].mean() for t in ts]); m2 = np.array([gain[(act == t) & m].mean() for t in ts]); rs = []; ds = np.unique(g[m])
        for s in range(60):
            h = set(np.random.default_rng(s).permutation(ds)[:len(ds) // 2]); x = np.array([d in h for d in g]); a, c = [], []
            for t in range(T):
                u = (act == t) & m
                if (u & x).sum() >= 8 and (u & ~x).sum() >= 8:
                    a.append(gain[u & x].mean()); c.append(gain[u & ~x].mean())
            if len(a) >= 3:
                rs.append(np.corrcoef(a, c)[0, 1])
        print(f"  {T} types, band {b}: {len(ts)} usable; rank agreement between scorers {spearmanr(m1, m2).statistic if len(ts) > 2 else float('nan'):+.3f}; second-scorer reliability r {np.mean(rs) if rs else float('nan'):+.3f} [5th {np.percentile(rs, 5) if rs else float('nan'):+.3f}]")
    if T == 12:
        print("  type 7, second scorer, band 0:", round(float(gain[(act == 7) & (tb == 0)].mean()), 3), "n", int(((act == 7) & (tb == 0)).sum()), "; continue", round(float(gain[(act == T) & (tb == 0)].mean()), 3))
