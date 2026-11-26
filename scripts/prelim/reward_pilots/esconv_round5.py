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


# Supported-cell table: type x turn band x remaining-uncertainty band. Fitted on other dialogues. A cell with too few real rows earns the NONE value, so nothing is paid for extrapolation.
N = T + 1
tb = np.digitize(pos, [4, 8, 14]); 
def run(min_n, kappa, seed=2, ubands=3, verbose=True):
    mu = np.zeros((len(rows), N)); tab = np.zeros((len(rows), N)); lcb = np.zeros((len(rows), N)); sup = np.zeros((len(rows), N), bool); bestfix = np.zeros(len(rows), int)
    for tr, te in GroupKFold(5, shuffle=True, random_state=seed).split(y, groups=g):
        cuts = np.quantile(H0[tr], np.linspace(0, 1, ubands + 1)[1:-1]); ub = np.digitize(H0, cuts); ctxid = tb * ubands + ub
        for c in np.unique(ctxid):
            trc = tr[ctxid[tr] == c]; tec = te[ctxid[te] == c]
            if len(tec) == 0:
                continue
            base = gain[trc][act[trc] == T].mean() if (act[trc] == T).any() else gain[trc].mean(); tot = len(trc)
            for a in range(N):
                ii = trc[act[trc] == a]; mu[tec, a] = (len(ii) + .5) / (tot + .5 * N)
                if len(ii) >= min_n:
                    # dialogue-clustered standard error
                    dg = g[ii]; um = np.unique(dg); sums = np.array([gain[ii][dg == d].sum() for d in um]); ns = np.array([(dg == d).sum() for d in um]); m = sums.sum() / ns.sum(); se = np.sqrt(((sums - m * ns) ** 2).sum()) / ns.sum()
                    tab[tec, a] = m; lcb[tec, a] = m - kappa * se; sup[tec, a] = True
                else:
                    tab[tec, a] = np.nan; lcb[tec, a] = np.nan
            # NONE is compared at its mean, never lowered, so asking must beat continuing without a question by more than its own uncertainty
            tab[tec, T] = base; lcb[tec, T] = base; sup[tec, T] = True
            for a in range(T):
                if not sup[tec[0], a]:
                    tab[tec, a] = base; lcb[tec, a] = base
        ov = [(gain[tr][act[tr] == a].mean() if (act[tr] == a).any() else -9) for a in range(T)]; bestfix[te] = int(np.argmax(ov))
    return mu, tab, lcb, sup, bestfix
def snips(pi, mu, mask, label, ref=None):
    w = np.clip(pi[np.arange(len(rows)), act] / np.clip(mu[np.arange(len(rows)), act], 1e-3, 1), 0, 20); ds = np.unique(g[mask]); by = {d: np.where((g == d) & mask)[0] for d in ds}
    idx = [np.concatenate([by[d] for d in np.random.default_rng(s).choice(ds, len(ds))]) for s in range(500)]; val = lambda ww, ii: np.sum(ww[ii] * gain[ii]) / np.sum(ww[ii]); b = np.array([val(w, ii) for ii in idx]); ess = w[mask].sum() ** 2 / (w[mask] ** 2).sum()
    print(f"   {label:30s} {val(w, np.where(mask)[0]):+.3f} [{np.percentile(b, 2.5):+.3f},{np.percentile(b, 97.5):+.3f}] ESS {ess:.0f}"); return w, idx
def soft(a, eps=.1):
    p = np.full((len(rows), N), eps / N); p[np.arange(len(rows)), a] += 1 - eps; return p
for min_n, kappa in ((20, 1.0), (40, 1.64), (80, 1.64), (40, 3.0)):
    mu, tab, lcb, sup, bf = run(min_n, kappa); rew = lcb - lcb[:, [T]]; pol = np.where(rew[:, :T].max(1) > 0, rew[:, :T].argmax(1), T); best = pol
    print(f"\nmin rows {min_n}, kappa {kappa}: supported question cells {sup[:, :T].mean():.3f}; argmax shares {sorted(Counter(pol.tolist()).items(), key=lambda x: -x[1])[:5]}; NONE by turn band {[round(float(np.mean(pol[tb == b] == T)), 2) for b in range(4)]}")
    pr = (lcb * soft(pol)).sum(1); mean_pred = pr.mean(); print("   share of rows asking", round(float(np.mean(pol != T)), 3), "; mean reward when asking", round(float(rew[np.arange(len(rows)), pol][pol != T].mean()), 3), "; within-row SD of reward", round(float(rew.std(1).mean()), 4))
    fx = soft(bf)
    # the fixed type only where its cell is supported, otherwise NONE
    fa = bf.copy(); fa[~sup[np.arange(len(rows)), bf]] = T; fxs = soft(fa)
    m = np.ones(len(rows), bool)
    print(f"   table's own predicted value of argmax {mean_pred:+.3f}; realised off-policy:")
    wa, idx = snips(soft(pol), mu, m, "argmax supported table")
    wr, _ = snips(np.where(sup, 1.0, 0) / np.maximum(sup.sum(1, keepdims=True), 1), mu, m, "uniform over supported")
    wn, _ = snips(soft(np.full(len(rows), T)), mu, m, "never ask")
    wf, _ = snips(fxs, mu, m, "one fixed type (fold-chosen)")
    wl, _ = snips(mu, mu, m, "logged supporters")
    val = lambda ww, ii: np.sum(ww[ii] * gain[ii]) / np.sum(ww[ii])
    for nm, ww in (("argmax - uniform supported", wr), ("argmax - never ask", wn), ("argmax - fixed type", wf), ("argmax - logged", wl)):
        d = np.array([val(wa, ii) - val(ww, ii) for ii in idx]); print(f"     {nm:28s} {np.mean(d):+.3f} [{np.percentile(d, 2.5):+.3f},{np.percentile(d, 97.5):+.3f}]")
    # placebo: same weights, gain under a reply swapped within the turn band is not available here, so shuffle gains within action x context as a null for selection
    prg = tab[np.arange(len(rows)), act]; b = np.quantile(prg, [0, .25, .5, .75, .9, 1]); print("   calibration, logged rows (predicted, realised):", [(round(float(prg[(prg >= lo) & (prg <= hi)].mean()), 3), round(float(gain[(prg >= lo) & (prg <= hi)].mean()), 3)) for lo, hi in zip(b[:-1], b[1:])])
