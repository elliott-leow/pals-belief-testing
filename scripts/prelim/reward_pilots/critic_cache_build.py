"""Critic: rebuild esconv_round5's evaluator and cache arrays, plus a placebo-candidate leak test and an alternative vocabulary."""
import json, sys
from collections import defaultdict
import numpy as np, torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold

path, out = sys.argv[1], sys.argv[2]
E = json.load(open(path)); rng = np.random.default_rng(0); K = 8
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
y = np.array([r["y"] for r in rows]); g = np.array([r["d"] for r in rows])


def X_for(v, batch, kind):
    res = []
    for r in batch:
        C = v.transform(r["cand"]); fD = (v.transform([r["D"]]) @ C.T).toarray().ravel()
        if kind == "D":
            x = np.stack([fD], 1)
        else:
            fa = (v.transform([r["a"]]) @ C.T).toarray().ravel(); fq = (v.transform([r["q"]]) @ C.T).toarray().ravel(); x = np.stack([fD, fa, fD * fa, fq, fq * fa], 1)
        res.append(x - x.mean(0))
    return np.stack(res)


def fit(X, yy, l2=1e-3):
    X = torch.tensor(X, dtype=torch.float32); w = torch.zeros(X.shape[2], requires_grad=True); o = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe"); Y = torch.tensor(yy)
    def c():
        o.zero_grad(); l = torch.nn.functional.cross_entropy(X @ w, Y) + l2 * (w ** 2).sum(); l.backward(); return l
    o.step(c); return w.detach()


def crossfit(fit_texts, placebo=False):
    d0, d1, H0, top0 = np.zeros(len(rows)), np.zeros(len(rows)), np.zeros(len(rows)), np.zeros(len(rows))
    pd0, pd1 = np.full(len(rows), np.nan), np.full(len(rows), np.nan); wts = []
    for tr, te in GroupKFold(5, shuffle=True, random_state=0).split(y, groups=g):
        trr = [rows[i] for i in tr]; ter = [rows[i] for i in te]
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(fit_texts(trr))
        w0 = fit(X_for(v, trr, "D"), y[tr]); w1 = fit(X_for(v, trr, "full"), y[tr]); wts.append((w0.numpy().round(2).tolist(), w1.numpy().round(2).tolist()))
        s0 = torch.log_softmax(torch.tensor(X_for(v, ter, "D"), dtype=torch.float32) @ w0, -1); s1 = torch.log_softmax(torch.tensor(X_for(v, ter, "full"), dtype=torch.float32) @ w1, -1)
        ids = torch.tensor(y[te]); d0[te] = s0[torch.arange(len(te)), ids].numpy(); d1[te] = s1[torch.arange(len(te)), ids].numpy(); H0[te] = -(s0.exp() * s0).sum(1).numpy(); top0[te] = (s0.argmax(1) == ids).numpy()
        if placebo:
            # Replace the TRUE candidate with the situation of a DIFFERENT held-out dialogue with the same problem type. It carries no truth, but has the same out-of-vocabulary status as the truth.
            tes = set(g[te].tolist()); r3 = np.random.default_rng(7)
            P = []; keep = []
            for k, r in enumerate(ter):
                o = [x for x in byp[r["prob"]] if x != r["d"] and x in tes and E[x]["situation"] not in r["cand"]]
                if o:
                    r2 = dict(r); c = list(r["cand"]); c[r["y"]] = E[int(r3.choice(o))]["situation"]; r2["cand"] = c; P.append(r2); keep.append(k)
            s0p = torch.log_softmax(torch.tensor(X_for(v, P, "D"), dtype=torch.float32) @ w0, -1); s1p = torch.log_softmax(torch.tensor(X_for(v, P, "full"), dtype=torch.float32) @ w1, -1)
            idp = torch.tensor([r["y"] for r in P]); kk = te[np.array(keep)]
            pd0[kk] = s0p[torch.arange(len(P)), idp].numpy(); pd1[kk] = s1p[torch.arange(len(P)), idp].numpy()
    return d0, d1, H0, top0, pd0, pd1, wts


base = lambda trr: [r["D"] for r in trr] + [r["a"] for r in trr] + [r["q"] for r in trr] + [r["sit"] for r in trr]
d0, d1, H0, top0, pd0, pd1, wts = crossfit(base, placebo=True)
print("script vocab: mean -d0", round(float(-d0.mean()), 3), "top1 f0", round(float(top0.mean()), 3), "gain", round(float((d1 - d0).mean()), 4))
ok = ~np.isnan(pd0)
print("PLACEBO candidate (held-out, not the truth): n", ok.sum(), "mean log f0", round(float(pd0[ok].mean()), 3), "vs chance", round(float(-np.log(8)), 3), "; mean log f1", round(float(pd1[ok].mean()), 3), "; placebo gain", round(float((pd1 - pd0)[ok].mean()), 4))
print("weights f0,f1 per fold", wts[:2])
allsit = sorted({r["sit"] for r in rows})
alt = lambda trr: [r["D"] for r in trr] + [r["a"] for r in trr] + [r["q"] for r in trr] + allsit
a0, a1, aH, at, *_ = crossfit(alt)
print("vocab includes all situations once: mean -d0", round(float(-a0.mean()), 3), "top1 f0", round(float(at.mean()), 3), "gain", round(float((a1 - a0).mean()), 4))
np.savez(out, d0=d0, d1=d1, H0=H0, a0=a0, a1=a1, aH=aH, pd0=pd0, pd1=pd1)
json.dump([dict(d=int(r["d"]), pos=int(r["pos"]), isq=bool(r["isq"]), q=r["q"], a=r["a"], D=r["D"], sit=r["sit"], prob=r["prob"]) for r in rows], open(out + ".rows.json", "w"))
