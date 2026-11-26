"""Are answers taken from a person's own later text like what people actually reply when asked? ESConv has both: the real reply to a real question, and the seeker's text after that reply.
No LLM. Compares the extracted answer with the real reply, against a random sentence from the same seeker, and compares information about the seeker's pre-chat situation from each.
Also, on the RMHD table: value of choosing by D using only training folds, and ask or continue at workable costs.
Usage: sim2real.py <ESConv.json> <cross_rmhd.npz> <hf unused>"""
import json
import re
import sys
from collections import defaultdict

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from transformers import AutoModel, AutoTokenizer

E = json.load(open(sys.argv[1])); rng = np.random.default_rng(0); K = 8
dev = "mps" if torch.backends.mps.is_available() else "cpu"; name = "sentence-transformers/all-MiniLM-L6-v2"; tok = AutoTokenizer.from_pretrained(name); enc = AutoModel.from_pretrained(name).to(dev); enc.train(False)


@torch.no_grad()
def emb(texts, bs=256):
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=96, return_tensors="pt").to(dev); h = enc(**b).last_hidden_state; m = b["attention_mask"].unsqueeze(-1); v = (h * m).sum(1) / m.sum(1); out.append(torch.nn.functional.normalize(v, dim=1).cpu().numpy())
    return np.concatenate(out)


split = lambda t: [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", t) if len(s.split()) >= 3]
byp = defaultdict(list)
for di, e in enumerate(E):
    if (e.get("situation") or "").strip():
        byp[e["problem_type"]].append(di)
rows = []
for di, e in enumerate(E):
    if len(byp[e["problem_type"]]) < K or not (e.get("situation") or "").strip():
        continue
    turns = []
    for t in e["dialog"]:
        a = t.get("annotation", {})
        if turns and turns[-1]["s"] == t["speaker"]:
            turns[-1]["x"] += " " + t["content"].strip(); turns[-1]["st"] += [a.get("strategy")]
        else:
            turns.append(dict(s=t["speaker"], x=t["content"].strip(), st=[a.get("strategy")]))
    for i in range(1, len(turns) - 1):
        if turns[i]["s"] == "supporter" and "Question" in turns[i]["st"] and "?" in turns[i]["x"]:
            later = [s for x in turns[i + 2:] if x["s"] == "seeker" for s in split(x["x"])]; D = " ".join(x["x"] for x in turns[:i] if x["s"] == "seeker")
            qs = [s for s in re.split(r"(?<=[.!?])\s+", turns[i]["x"]) if s.endswith("?")]
            if len(later) >= 3 and D.strip() and qs and len(turns[i + 1]["x"].split()) >= 3:
                rows.append(dict(d=di, D=D, q=qs[-1], a=turns[i + 1]["x"], later=later, sit=e["situation"], prob=e["problem_type"]))
print("rows", len(rows), "dialogues", len({r["d"] for r in rows}))
eQ = emb([r["q"] for r in rows]); eReal = emb([r["a"] for r in rows]); eD = emb([" ".join(r["D"].split()[-90:]) for r in rows]); ex = np.zeros_like(eReal); rd = np.zeros_like(eReal); cosq = np.zeros(len(rows))
for i, r in enumerate(rows):
    Es = emb(r["later"]); sim = Es @ eQ[i]; t2 = np.argsort(-sim)[:2]; v = Es[t2].mean(0); ex[i] = v / (np.linalg.norm(v) + 1e-9); cosq[i] = sim.max(); rd[i] = Es[rng.integers(len(Es))]
se, sr = (ex * eReal).sum(1), (rd * eReal).sum(1); d = se - sr; dg = np.array([r["d"] for r in rows]); u = np.unique(dg); by = {x: np.where(dg == x)[0] for x in u}; b = [d[np.concatenate([by[x] for x in rng.choice(u, len(u))])].mean() for _ in range(800)]
print(f"similarity to the real reply: extracted {se.mean():.3f}, random sentence by the same seeker {sr.mean():.3f}, difference {d.mean():+.3f} [{np.percentile(b, 2.5):+.3f},{np.percentile(b, 97.5):+.3f}]; closer in {np.mean(d > 0):.3f} of rows")
tau = np.quantile(cosq, .5); hi = cosq >= tau; print(f"when the question matches well (top half of match): extracted {se[hi].mean():.3f}, random {sr[hi].mean():.3f}; bottom half: extracted {se[~hi].mean():.3f}, random {sr[~hi].mean():.3f}")
# Information about the pre-chat situation from each answer, same evaluator trained on real replies.
cand = []; yy = []
for r in rows:
    o = [x for x in byp[r["prob"]] if x != r["d"]]; c = [E[x]["situation"] for x in rng.choice(o, K - 1, replace=False)]; p = int(rng.integers(K)); c.insert(p, r["sit"]); cand.append(c); yy.append(p)
yy = np.array(yy); eC = emb([c for cs in cand for c in cs]).reshape(len(rows), K, -1)
cD = (eC * eD[:, None]).sum(2); cR = (eC * eReal[:, None]).sum(2); cE = (eC * ex[:, None]).sum(2); cN = (eC * rd[:, None]).sum(2)


def fit_score(train_X, test_Xs, tr, te):
    Xt = torch.tensor(train_X[tr] - train_X[tr].mean(1, keepdims=True), dtype=torch.float32); w = torch.zeros(Xt.shape[2], requires_grad=True); o = torch.optim.LBFGS([w], max_iter=150, line_search_fn="strong_wolfe"); Y = torch.tensor(yy[tr])

    def c():
        o.zero_grad(); l = torch.nn.functional.cross_entropy(Xt @ w, Y) + 1e-3 * (w ** 2).sum(); l.backward(); return l
    o.step(c); out = []
    for X in test_Xs:
        s = torch.log_softmax(torch.tensor(X[te] - X[te].mean(1, keepdims=True), dtype=torch.float32) @ w.detach(), -1); out.append(s[torch.arange(len(te)), torch.tensor(yy[te])].numpy())
    return out


mk = lambda a: np.stack([cD, a, cD * a], 2); d0 = np.zeros(len(rows)); gR, gE, gN = [np.zeros(len(rows)) for _ in range(3)]
for tr, te in GroupKFold(5, shuffle=True, random_state=0).split(yy, groups=dg):
    d0[te] = fit_score(np.stack([cD], 2), [np.stack([cD], 2)], tr, te)[0]; a, b_, c_ = fit_score(mk(cR), [mk(cR), mk(cE), mk(cN)], tr, te); gR[te] = a - d0[te]; gE[te] = b_ - d0[te]; gN[te] = c_ - d0[te]
print(f"gain about the situation: real reply {gR.mean():+.3f}; extracted {gE.mean():+.3f}; random sentence {gN.mean():+.3f}")
Zq = eQ; lab = KMeans(12, n_init=5, random_state=0).fit_predict(Zq); mr = [gR[lab == c].mean() for c in range(12)]; me = [gE[lab == c].mean() for c in range(12)]; mn = [gN[lab == c].mean() for c in range(12)]
print(f"by question type, 12 types: real vs extracted spearman {spearmanr(mr, me).statistic:+.3f}; real vs random-sentence spearman {spearmanr(mr, mn).statistic:+.3f}; row-level correlation real vs extracted {np.corrcoef(gR, gE)[0, 1]:+.3f}")
lab = KMeans(30, n_init=5, random_state=0).fit_predict(Zq); mr = [gR[lab == c].mean() for c in range(30)]; me = [gE[lab == c].mean() for c in range(30)]; mn = [gN[lab == c].mean() for c in range(30)]; print(f"30 types: real vs extracted {spearmanr(mr, me).statistic:+.3f}; real vs random {spearmanr(mr, mn).statistic:+.3f}")

# RMHD table: can D choose the question? Train a classifier on D for the community, choose each predicted community's best question, on training folds only. Ask or continue at workable costs.
Z = np.load(sys.argv[2]); G, KL, y, eDr = Z["G"], Z["KL"], Z["y"], Z["eD"]; n, T = G.shape; Q = json.load(open(sys.argv[2].replace("cross_rmhd.npz", "cross_rmhd_q.json"))); folds = list(GroupKFold(5, shuffle=True, random_state=0).split(eDr, groups=np.arange(n))); bst = lambda x: (lambda s: f"{x.mean():+.4f} [{np.percentile(s, 2.5):+.4f},{np.percentile(s, 97.5):+.4f}]")([x[rng.integers(0, len(x), len(x))].mean() for _ in range(800)]); ctx = np.zeros(n); fx = np.zeros(n)
for tr, te in folds:
    clf = LogisticRegression(C=3, max_iter=300).fit(eDr[tr], y[tr]); P = clf.predict_proba(eDr[te]); QbyC = np.stack([KL[tr][y[tr] == c].mean(0) for c in range(12)]); ch = (P @ QbyC).argmax(1); ctx[te] = G[te, ch]; fx[te] = G[te, KL[tr].mean(0).argmax()]
print(f"\nchoose by predicted community, training folds only: {bst(ctx)}; best fixed {bst(fx)}; difference {bst(ctx - fx)}")
for c in (0.01, 0.03, 0.05, 0.08):
    A = np.c_[KL - c, np.zeros(n)]; Gc = np.c_[G, np.zeros(n)]; rl = np.zeros(n); pask = np.zeros(n); tot = 0; pp = np.zeros((n, T + 1))
    for tr, te in folds:
        W = torch.zeros((eDr.shape[1] + 1, T + 1), requires_grad=True); X = torch.tensor(np.c_[eDr, np.ones(n)], dtype=torch.float32); Rt = torch.tensor(A, dtype=torch.float32); o_ = torch.optim.Adam([W], lr=.03); r2 = np.random.default_rng(1)
        for step in range(500):
            b_ = r2.choice(tr, 64); lp = torch.log_softmax(X[b_] @ W, -1); a_ = torch.multinomial(lp.exp(), 8, True); rw = Rt[torch.tensor(b_)[:, None], a_]; adv = (rw - rw.mean(1, keepdim=True)) / (rw.std(1, keepdim=True) + 1e-3); ent = (lp.exp() * (lp + np.log(T + 1))).sum(1).mean(); loss = -(adv * lp.gather(1, a_)).mean() + .02 * ent; o_.zero_grad(); loss.backward(); o_.step()
        with torch.no_grad():
            p = torch.softmax(X[torch.tensor(te)] @ W, -1).numpy()
        pp[te] = p; rl[te] = (p * Gc[te]).sum(1); pask[te] = 1 - p[:, -1]
    print(f"ask or continue, cost {c:.2f}: ask rate {pask.mean():.2f}, measured gain per post {rl.mean():+.3f}, per ask {rl.sum() / max(pask.sum(), 1e-9):+.3f}, top questions {[Q[j][:34] for j in np.argsort(-pp[:, :-1].mean(0))[:3]]}")
