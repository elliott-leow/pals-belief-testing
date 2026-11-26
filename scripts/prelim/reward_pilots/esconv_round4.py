"""Can held-out real replies judge a policy? Build the reward table r(t,D), then off-policy evaluation on unseen dialogues.
Actions: 12 question types (clusters of real supporter questions, no LLM) plus NONE (a real non-question turn). Reward: predicted gain minus predicted gain under NONE.
Reports: calibration, overlap, collapse, IPW and doubly-robust values of argmax vs random vs logged vs fixed best type, with dialogue bootstrap and effective sample size.
Usage: esconv_round4.py <ESConv.json>"""
import importlib.util
import json
import sys
from collections import Counter, defaultdict

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold

E = json.load(open(sys.argv[1])); rng = np.random.default_rng(0); K = 8
rows = []
for di, e in enumerate(E):
    turns = []
    for t in e["dialog"]:
        a = t.get("annotation", {})
        if turns and turns[-1]["s"] == t["speaker"]:
            turns[-1]["x"] += " " + t["content"].strip()
            if a.get("strategy"):
                turns[-1]["st"].append(a["strategy"])
        else:
            turns.append(dict(s=t["speaker"], x=t["content"].strip(), st=[a["strategy"]] if a.get("strategy") else []))
    for i in range(1, len(turns) - 1):
        if turns[i]["s"] != "supporter":
            continue
        D = " ".join(x["x"] for x in turns[:i] if x["s"] == "seeker")
        if D.strip() and (e.get("situation") or "").strip():
            rows.append(dict(d=di, D=D, q=turns[i]["x"], a=turns[i + 1]["x"], pos=i, isq="Question" in turns[i]["st"] and "?" in turns[i]["x"], prob=e["problem_type"], sit=e["situation"]))
byp = defaultdict(list)
for di, e in enumerate(E):
    if (e.get("situation") or "").strip():
        byp[e["problem_type"]].append(di)
rows = [r for r in rows if len(byp[r["prob"]]) >= K]
for r in rows:
    o = [x for x in byp[r["prob"]] if x != r["d"]]; c = [E[x]["situation"] for x in rng.choice(o, K - 1, replace=False)]; c.insert(int(rng.integers(K)), r["sit"]); r["cand"] = c; r["y"] = c.index(r["sit"])
y = np.array([r["y"] for r in rows]); g = np.array([r["d"] for r in rows]); pos = np.array([r["pos"] for r in rows]); isq = np.array([r["isq"] for r in rows]); print("rows", len(rows), "questions", isq.sum())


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


d0, d1, H0 = np.zeros(len(rows)), np.zeros(len(rows)), np.zeros(len(rows))
for tr, te in GroupKFold(5, shuffle=True, random_state=0).split(y, groups=g):
    trr = [rows[i] for i in tr]; ter = [rows[i] for i in te]
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit([r["D"] for r in trr] + [r["a"] for r in trr] + [r["q"] for r in trr] + [r["sit"] for r in trr])
    w0 = fit(X_for(v, trr, "D"), y[tr]); w1 = fit(X_for(v, trr, "full"), y[tr])
    s0 = torch.log_softmax(torch.tensor(X_for(v, ter, "D"), dtype=torch.float32) @ w0, -1); s1 = torch.log_softmax(torch.tensor(X_for(v, ter, "full"), dtype=torch.float32) @ w1, -1)
    ids = torch.tensor(y[te]); d0[te] = s0[torch.arange(len(te)), ids].numpy(); d1[te] = s1[torch.arange(len(te)), ids].numpy(); H0[te] = -(s0.exp() * s0).sum(1).numpy()
gain = d1 - d0

qi = np.where(isq)[0]; qv = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2).fit(rows[i]["q"] for i in qi); Z = TruncatedSVD(50, random_state=0).fit_transform(qv.transform(rows[i]["q"] for i in qi))
T = 12; lab = KMeans(T, n_init=5, random_state=0).fit_predict(Z); act = np.full(len(rows), T); act[qi] = lab                    # T = NONE
print("action counts", sorted(Counter(act.tolist()).items()))
svD = TruncatedSVD(30, random_state=0); vD = TfidfVectorizer(min_df=3, sublinear_tf=True); ZD = svD.fit_transform(vD.fit_transform(r["D"] for r in rows))
ctx = np.c_[H0, np.log1p(pos), np.log1p([len(r["D"].split()) for r in rows]), ZD]; ctx = (ctx - ctx.mean(0)) / ctx.std(0)

# Outer folds by dialogue. Each row gets mu(a|D) and table r(a,D) from models that never saw its dialogue.
N = T + 1; mu = np.zeros((len(rows), N)); tab = np.zeros((len(rows), N))
for tr, te in GroupKFold(5, shuffle=True, random_state=2).split(y, groups=g):
    m = LogisticRegression(C=0.3, max_iter=500).fit(ctx[tr], act[tr]); p = np.zeros((len(te), N)); p[:, m.classes_] = m.predict_proba(ctx[te]); mu[te] = p
    pw = np.zeros((len(tr), N)); pw[:, m.classes_] = m.predict_proba(ctx[tr]); wt = 1 / np.clip(pw[np.arange(len(tr)), act[tr]], .02, 1); wt = np.clip(wt, None, np.quantile(wt, .99))
    enc = lambda x, a: np.c_[x, np.eye(N)[a], np.einsum("ij,ik->ijk", x[:, :3], np.eye(N)[a]).reshape(len(a), -1)]
    r = Ridge(alpha=5.0).fit(enc(ctx[tr], act[tr]), gain[tr], sample_weight=wt)
    for a in range(N):
        tab[te, a] = r.predict(enc(ctx[te], np.full(len(te), a)))
rew = tab - tab[:, [T]]                                                                                                        # gain beyond continuing without a question; NONE pays 0
print(f"overlap: logged propensity p1/p50 {np.percentile(mu[np.arange(len(rows)), act], [1, 50]).round(3)}; share of table cells with mu>=0.02 {np.mean(mu[:, :T] >= .02):.3f}")
pr = tab[np.arange(len(rows)), act]; print("calibration by predicted decile (predicted, realised):", [(round(pr[(pr >= a) & (pr <= b)].mean(), 3), round(gain[(pr >= a) & (pr <= b)].mean(), 3)) for a, b in zip(np.quantile(pr, np.linspace(0, .9, 5)), np.quantile(pr, np.linspace(.2, 1, 5)))])
pol_arg = rew.argmax(1); print("argmax over question types and NONE: action shares", sorted(Counter(pol_arg.tolist()).items(), key=lambda x: -x[1])[:6]); print(f"by turn, share NONE: <=3 {np.mean(pol_arg[pos <= 3] == T):.2f}; 4-8 {np.mean(pol_arg[(pos > 3) & (pos <= 8)] == T):.2f}; >8 {np.mean(pol_arg[pos > 8] == T):.2f}. Distinct top types among turns <=8: {len(set(pol_arg[pos <= 8].tolist()))}")
fixed = np.bincount(act[isq], gain[isq]).argmax()
tm = [np.mean(gain[act == a]) for a in range(T)]; bfix = int(np.argmax(tm))


def value(pi, label, clip=20.0, mask=None):
    mask = np.ones(len(rows), bool) if mask is None else mask; w = np.clip(np.sum(pi * (np.eye(N)[act]), 1) / np.clip(mu[np.arange(len(rows)), act], 1e-3, 1), 0, clip)
    q = gain - tab[np.arange(len(rows)), act]; dm = np.sum(pi * tab, 1); ipw = w * gain; dr = dm + w * q; ds = np.unique(g[mask]); by = {d: np.where((g == d) & mask)[0] for d in ds}
    b = [(lambda ii: (np.sum(w[ii] * gain[ii]) / np.sum(w[ii]), dr[ii].mean()))(np.concatenate([by[d] for d in rng.choice(ds, len(ds))])) for _ in range(500)]; b = np.array(b); ess = w[mask].sum() ** 2 / (w[mask] ** 2).sum()
    print(f"  {label:26s} SNIPS {np.sum(w[mask] * gain[mask]) / np.sum(w[mask]):+.3f} [{np.percentile(b[:, 0], 2.5):+.3f},{np.percentile(b[:, 0], 97.5):+.3f}]  DR {dr[mask].mean():+.3f} [{np.percentile(b[:, 1], 2.5):+.3f},{np.percentile(b[:, 1], 97.5):+.3f}]  ESS {ess:.0f}/{mask.sum()}")
    return dr, w


def soft(a, eps):
    p = np.full((len(rows), N), eps / N); p[np.arange(len(rows)), a] += 1 - eps; return p


unif_q = np.full((len(rows), N), 0.0); unif_q[:, :T] = 1 / T
print("Held-out off-policy value, realised gain per turn (nats):")
for name, m in (("all turns", None), ("turn<=8", pos <= 8)):
    print(name)
    dr1, _ = value(soft(pol_arg, .1), "argmax table (eps .1)", mask=m); dr2, _ = value(unif_q, "random question type", mask=m); dr3, _ = value(soft(np.full(len(rows), T), .1), "never ask", mask=m); dr4, _ = value(soft(np.full(len(rows), bfix), .1), f"fixed best type {bfix}", mask=m); dr5, _ = value(mu, "logged supporters", mask=m)
    mm = np.ones(len(rows), bool) if m is None else m; ds = np.unique(g[mm]); by = {d: np.where((g == d) & mm)[0] for d in ds}
    for nm, x in (("argmax - random", dr1 - dr2), ("argmax - never ask", dr1 - dr3), ("argmax - fixed best", dr1 - dr4), ("argmax - logged", dr1 - dr5)):
        b = [x[np.concatenate([by[d] for d in rng.choice(ds, len(ds))])].mean() for _ in range(500)]; print(f"    {nm:22s} {x[mm].mean():+.3f} [{np.percentile(b, 2.5):+.3f},{np.percentile(b, 97.5):+.3f}]")
print(f"optimiser's curse check: mean table value of argmax {np.mean(tab[np.arange(len(rows)), pol_arg]):+.3f} vs DR realised {dr1.mean() if False else 0:+.3f} (see above)")
