"""Is the dataset the limit? Same table build as llm_table5.py, using cached quotes only, then: answer rates, the information ceiling in the whole post, how the choice of question improves with table size, and eligible posts per community. Usage: dataset_limits.py <rmhd_dir> <cross_rmhd_q.json> <cache_dir>"""
import csv
import glob
import json
import os
import re
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from transformers import AutoModel, AutoTokenizer

root, qf, cache = sys.argv[1], sys.argv[2], sys.argv[3]; PC = 400
csv.field_size_limit(10**8); rng = np.random.default_rng(0); Q = json.load(open(qf)); T = len(Q); isctrl = np.arange(T) >= T - 4; isdisc = (np.arange(T) >= 44) & ~isctrl; isq = ~isctrl
split = lambda t: [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", t) if len(s.split()) >= 4]
MASK = re.compile(r"\b(adhd|add|alcohol\w*|drink\w*|sober\w*|anxi\w*|autis\w*|aspergers?|asd|bipolar|manic|mania|bpd|borderline|depress\w*|health ?anxiety|hypochondri\w*|lonel\w*|ptsd|c-?ptsd|trauma\w*|schizo\w*|psychos\w*|social ?anxiety)\b", re.I)
posts = []; labels = []; authors = []; classes = sorted(os.path.basename(f).split("_")[0] for f in glob.glob(f"{root}/*.csv"))
for ci, c in enumerate(classes):
    rows = list(csv.DictReader(open(f"{root}/{c}_2019_features_tfidf_256.csv", newline="", errors="replace"))); rng.shuffle(rows); got = 0; seen = set()
    for r in rows:
        ss = split(re.sub(r"\br/\w+", "", r.get("post") or "")); a = r.get("author") or ""
        if got >= PC or a in seen or a in ("", "[deleted]") or not (6 <= len(ss) <= 60):
            continue
        posts.append(ss); labels.append(ci); authors.append(a); seen.add(a); got += 1
y = np.array(labels); au = np.array(authors); n = len(posts); C = len(classes)
store = json.load(open(f"{cache}/llm_table.json"))
dev = "mps" if torch.backends.mps.is_available() else "cpu"; name = "sentence-transformers/all-MiniLM-L6-v2"; tok = AutoTokenizer.from_pretrained(name); enc = AutoModel.from_pretrained(name).to(dev); enc.train(False)


@torch.no_grad()
def emb(texts, bs=256):
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=96, return_tensors="pt").to(dev); h = enc(**b).last_hidden_state; m_ = b["attention_mask"].unsqueeze(-1); v = (h * m_).sum(1) / m_.sum(1); out.append(torch.nn.functional.normalize(v, dim=1).cpu().numpy())
    return np.concatenate(out)


S = np.array([int(k) for k in store]); inS = np.zeros(n, bool); inS[S] = True; sa = set(au[S]); train = np.array([i for i in range(n) if not inS[i] and au[i] not in sa]); print("table posts", len(S), "train posts", len(train), flush=True)
M = lambda t: MASK.sub("this", t); eD = emb([M(p[0]) for p in posts]); dim = eD.shape[1]
rows_x, rows_y = [], []
for i in train:
    Es = emb([M(x) for x in posts[i][1:]])
    for _ in range(6):
        k = rng.integers(1, 3); v = Es[rng.choice(len(Es), min(k, len(Es)), replace=False)].mean(0); v = v / (np.linalg.norm(v) + 1e-9); rows_x.append(np.r_[eD[i], v, 1.0]); rows_y.append(y[i])
    rows_x.append(np.r_[eD[i], np.zeros(dim), 0.0]); rows_y.append(y[i])
X = np.array(rows_x); Y = np.array(rows_y); grp = np.repeat(train, 7); ca = set(np.random.default_rng(0).choice(train, len(train) // 8, replace=False)); cm = np.array([g in ca for g in grp])
clf0 = LogisticRegression(C=3, max_iter=400).fit(eD[train[~np.isin(train, list(ca))]], y[train[~np.isin(train, list(ca))]]); clf1 = LogisticRegression(C=3, max_iter=400).fit(X[~cm], Y[~cm])
lsm = lambda z: z - np.logaddexp.reduce(z, axis=1, keepdims=True)
def temp(s, yy):
    Ts = np.exp(np.linspace(-1.5, 2, 36)); return Ts[np.argmax([lsm(s / t)[np.arange(len(yy)), yy].mean() for t in Ts])]
ci = np.array(sorted(ca)); T0 = temp(clf0.decision_function(eD[ci]), y[ci]); T1 = temp(clf1.decision_function(X[cm]), Y[cm])
m = len(S); yS = y[S]; s0 = lsm(clf0.decision_function(eD[S]) / T0); D0 = s0[np.arange(m), yS]; G = np.zeros((m, T)); ans = np.zeros((m, T), bool); LR = np.zeros((m, T, C))
for a, i in enumerate(S):
    rec = store[str(i)]; xs = np.tile(np.r_[eD[i], np.zeros(dim), 0.0], (T, 1)); body = " ".join(posts[i])
    for k, qt in rec.items():
        qt = [q for q in qt if q.strip() and q in body]
        if qt:
            j = int(k); v = emb([M(q) for q in qt]).mean(0); xs[j, dim:2 * dim] = v / (np.linalg.norm(v) + 1e-9); xs[j, -1] = 1.0; ans[a, j] = True
    s1 = lsm(clf1.decision_function(xs) / T1); no = ~ans[a]; s1[no] = s0[a]; LR[a] = s1 - s0[a]; G[a] = s1[np.arange(T), yS[a]] - D0[a]
print("table built", flush=True)

# Coherent evaluator: P(y|D,a) is proportional to P(y|D) x exp(tau * E_a(y)). E_a is f1's logit with the answer minus f1's logit with no answer, at the same opening, so the opening cancels exactly and E_a depends on the answer alone. No answer: E = 0.
from scipy.stats import spearmanr
boot = lambda x: (lambda b: f"{x.mean():+.4f} [{np.percentile(b, 2.5):+.4f},{np.percentile(b, 97.5):+.4f}]")([x[rng.integers(0, len(x), len(x))].mean() for _ in range(800)])
lsmv = lambda z: z - np.logaddexp.reduce(z, axis=-1, keepdims=True); ix = np.arange(m); aS = au[S]; folds = list(GroupKFold(5, shuffle=True, random_state=0).split(ix, groups=aS))
w = clf1.coef_; print("f1 coefficient block norms: D", round(float(np.linalg.norm(w[:, :dim])), 1), "answer", round(float(np.linalg.norm(w[:, dim:2 * dim])), 1), "flag", round(float(np.linalg.norm(w[:, -1])), 2))
def evidence(v, flag=1.0):
    """v: answers x dim. Exactly linear: the D block and the intercept cancel."""
    return (v @ w[:, dim:2 * dim].T + flag * w[:, -1]) / T1
# Scale tau: fitted on evaluator calibration authors, who fit neither f0 nor f1.
ci_ = np.array(sorted(ca)); sc0 = lsm(clf0.decision_function(eD[ci_]) / T0); Ev = []; Yv = []; Pv = []
for i, s0_ in zip(ci_, sc0):
    Es = emb([M(x) for x in posts[i][1:]]); r_ = np.random.default_rng(int(i))
    for _ in range(6):
        k = r_.integers(1, 3); v = Es[r_.choice(len(Es), min(k, len(Es)), replace=False)].mean(0); Ev.append(evidence((v / (np.linalg.norm(v) + 1e-9))[None])[0]); Yv.append(y[i]); Pv.append(s0_)
Ev = np.array(Ev); Yv = np.array(Yv); Pv = np.array(Pv); taus = np.exp(np.linspace(-2, 1.5, 36)); ll = [lsm(Pv + t * Ev)[np.arange(len(Yv)), Yv].mean() for t in taus]; tau = float(taus[int(np.argmax(ll))]); print(f"tau fitted on calibration authors {tau:.3f}; log-likelihood gain at tau {max(ll) - Pv[np.arange(len(Yv)), Yv].mean():+.4f}, at 1 {lsm(Pv + Ev)[np.arange(len(Yv)), Yv].mean() - Pv[np.arange(len(Yv)), Yv].mean():+.4f}", flush=True)
# Answer embeddings per row, plus two controls with the same answered pattern.
Aemb = np.zeros((m, T, dim)); Arand = np.zeros((m, T, dim)); rr = np.random.default_rng(9)
for a, i in enumerate(S):
    body = " ".join(posts[i]); Es = emb([M(x) for x in posts[i][1:]]); Arand[a] = Es[rr.integers(0, len(Es), T)]
    for k, qt in store[str(i)].items():
        qt = [q for q in qt if q.strip() and q in body]
        if qt:
            v = emb([M(q) for q in qt]).mean(0); Aemb[a, int(k)] = v / (np.linalg.norm(v) + 1e-9)
const = Aemb[ans].mean(0); const = const / np.linalg.norm(const)
def table(A_, t_):
    L = np.zeros((m, T, C)); L[ans] = t_ * evidence(A_[ans]) if A_.ndim == 3 else t_ * evidence(np.tile(A_, (ans.sum(), 1))); return L
def score(a, rows, L):
    lp = s0[a]; p = np.exp(lp); out = np.zeros(T)
    for c in range(C):
        r_ = rows[(yS[rows] == c) & (aS[rows] != aS[a])]
        if len(r_) and p[c] >= 1e-4:
            q_ = lsmv(lp[None, None, :] + L[r_]); out += p[c] * (q_[:, :, c] - lp[c]).mean(0)
    return out
measured = lambda L: lsmv(s0[:, None, :] + L)[ix[:, None], np.arange(T)[None, :], yS[:, None]] - s0[ix, yS][:, None]

def both(a, rows, L):
    lp = s0[a]; p = np.exp(lp); k_ = np.zeros(T); l_ = np.zeros(T)
    for c in range(C):
        r_ = rows[(yS[rows] == c) & (aS[rows] != aS[a])]
        if len(r_) and p[c] >= 1e-4:
            q_ = lsmv(lp[None, None, :] + L[r_]); k_ += p[c] * (np.exp(q_) * (q_ - lp[None, None, :])).sum(2).mean(0); l_ += p[c] * (q_[:, :, c] - lp[c]).mean(0)
    return k_, l_
L = table(Aemb, tau); Gm = measured(L); LK = table(const, tau); fx = np.zeros(m); F_ = {"KL": 0, "log-score": 1}
E = {n_: np.zeros((m, T)) for n_ in F_}; EK = {n_: np.zeros((m, T)) for n_ in F_}; mq = {n_: np.zeros(m) for n_ in F_}; pick = {n_: [] for n_ in F_}
for tr, te in folds:
    v = Gm[tr].mean(0).copy(); v[isctrl] = -1e9; jf = int(v.argmax()); fx[te] = Gm[te, jf]; res = np.array([both(a, tr, L) for a in tr])
    for n_, i_ in F_.items():
        tm = res[:, i_].mean(0).copy(); tm[isctrl] = -1e9; jm = int(tm.argmax()); mq[n_][te] = Gm[te, jm]; pick[n_].append(Q[jm][:26])
    for a in te:
        r1 = both(a, tr, L); r2 = both(a, tr, LK)
        for n_, i_ in F_.items():
            E[n_][a] = r1[i_]; EK[n_][a] = r2[i_]
for n_, i_ in F_.items():
    I = E[n_]; e = I.copy(); e[:, isctrl] = -1e9; ch = e.argmax(1); vm = Gm[ix, ch]; qe, qg = I.mean(0)[isq], Gm.mean(0)[isq]
    print(f"\n=== {n_}: chosen {boot(vm)}; minus fixed {boot(vm - fx)}; distinct {len(set(ch.tolist()))}; predicted of chosen {I[ix, ch].mean():.4f}")
    print(f"Collapse cost {boot(mq[n_] - fx)}; I_hat top by fold {pick[n_]}")
    print(f"Calibration: slope {np.polyfit(qe, qg, 1)[0]:.2f}, r {np.corrcoef(qe, qg)[0, 1]:.3f}, spearman {spearmanr(qe, qg).statistic:+.3f}; top 3 predicted/measured {[(Q[j][:22], round(float(I.mean(0)[j]), 4), round(float(Gm.mean(0)[j]), 4)) for j in np.argsort(-I.mean(0))[:3]]}")
    print(f"Constant answer, same answered pattern: mean {EK[n_][:, isq].mean():+.4f} against real {I[:, isq].mean():+.4f}; share of real kept {EK[n_][:, isq].mean() / I[:, isq].mean():.2f}; within-person spearman {np.nanmean([spearmanr(I[a][isq], Gm[a][isq]).statistic for a in ix]):+.3f}")
    st = []
    for s_ in range(30):
        p_ = np.random.default_rng(s_).permutation(m); A_, B_ = p_[:m // 3], p_[m // 3:2 * m // 3]; Te = p_[2 * m // 3:][:60]; e1 = np.array([both(a, A_, L)[i_] for a in Te]); e2 = np.array([both(a, B_, L)[i_] for a in Te]); st.append(np.nanmean([np.corrcoef((e1 - e1.mean(0))[k][isq], (e2 - e2.mean(0))[k][isq])[0, 1] for k in range(60)]))
    print(f"Stable r {np.mean(st):+.3f} [{np.percentile(st, 5):+.3f},{np.percentile(st, 95):+.3f}]", flush=True)
# Content over several random-sentence draws.
for draw in range(4):
    rd = np.random.default_rng(20 + draw); Ar = np.zeros((m, T, dim))
    for a, i in enumerate(S):
        Es = emb([M(x) for x in posts[i][1:]]); Ar[a] = Es[rd.integers(0, len(Es), T)]
    LC = table(Ar, tau); Er = {n_: np.zeros((m, T)) for n_ in F_}
    for tr, te in folds:
        for a in te:
            r3 = both(a, tr, LC)
            for n_, i_ in F_.items():
                Er[n_][a] = r3[i_]
    out = []
    for n_ in F_:
        e = E[n_].copy(); e[:, isctrl] = -1e9; er = Er[n_].copy(); er[:, isctrl] = -1e9; d = Gm[ix, e.argmax(1)] - Gm[ix, er.argmax(1)]; out.append(f"{n_} real minus random {boot(d)}, mean prediction difference {boot((E[n_] - Er[n_])[:, isq].mean(1))}, r {np.corrcoef(Er[n_].mean(0)[isq], Gm.mean(0)[isq])[0, 1]:+.3f}")
    print(f"draw {draw}: " + " | ".join(out), flush=True)
