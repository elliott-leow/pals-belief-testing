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

boot = lambda x: (lambda b: f"{x.mean():+.4f} [{np.percentile(b, 2.5):+.4f},{np.percentile(b, 97.5):+.4f}]")([x[rng.integers(0, len(x), len(x))].mean() for _ in range(800)])
lsmv = lambda z: z - np.logaddexp.reduce(z, axis=-1, keepdims=True)
folds = list(GroupKFold(5, shuffle=True, random_state=0).split(np.arange(m), groups=au[S])); ix = np.arange(m); aS = au[S]
def eig(a, rows):
    """Log-score EIG(q,D) for person a. Channel: authors in rows, never a's own record."""
    lp = s0[a]; p = np.exp(lp); out = np.zeros(T)
    for c in range(C):
        r_ = rows[(yS[rows] == c) & (aS[rows] != aS[a])]
        if len(r_) == 0 or p[c] < 1e-4:
            continue
        q_ = lsmv(lp[None, None, :] + LR[r_]); out += p[c] * (q_[:, :, c] - lp[c]).mean(0)
    return out
# Stability of the message-specific part across disjoint channel halves.
st = []
for s_ in range(30):
    p_ = np.random.default_rng(s_).permutation(m); A_, B_ = p_[:m // 3], p_[m // 3:2 * m // 3]; Te = p_[2 * m // 3:][:60]; e1 = np.array([eig(a, A_) for a in Te]); e2 = np.array([eig(a, B_) for a in Te]); st.append(np.nanmean([np.corrcoef((e1 - e1.mean(0))[i][isq], (e2 - e2.mean(0))[i][isq])[0, 1] for i in range(60)]))
print(f"message-specific part, log-score, across disjoint channels of about 136 authors: r {np.mean(st):+.3f} [{np.percentile(st, 5):+.3f},{np.percentile(st, 95):+.3f}]", flush=True)
# Linear GRPO on the message's embedding, reward by lookup, leave-own-author-out channel. Scored on unseen authors.
Xp = torch.tensor(np.c_[eD[S], np.ones(m)], dtype=torch.float32)
def grpo(R, tr, te, seed, beta):
    W = torch.zeros((dim + 1, T), requires_grad=True); Rt = torch.tensor(R, dtype=torch.float32); o_ = torch.optim.Adam([W], lr=.03); r3 = np.random.default_rng(seed); ref = torch.full((1, T), -float(np.log(T)))
    for _ in range(400):
        b = r3.choice(tr, 32); lp = torch.log_softmax(Xp[b] @ W, -1); a = torch.multinomial(lp.exp().detach(), 8, True); rw = Rt[torch.tensor(b)[:, None], a]; adv = (rw - rw.mean(1, keepdim=True)) / (rw.std(1, keepdim=True) + 1e-3); kl = (lp.exp() * (lp - ref)).sum(1).mean(); loss = -(adv * lp.gather(1, a)).mean() + beta * kl; o_.zero_grad(); loss.backward(); o_.step()
    with torch.no_grad():
        return torch.softmax(Xp @ W, -1).numpy()
res = {}; EI = np.zeros((m, T)); direct = np.zeros(m); fixd = np.zeros(m)
for tr, te in folds:
    v = G[tr].mean(0).copy(); v[isctrl] = -1e9; fixd[te] = G[te, int(v.argmax())]
    Rm = np.zeros((m, T))
    for a in np.r_[tr, te]:
        Rm[a] = eig(a, tr)
    EI[te] = Rm[te]; e = Rm[te].copy(); e[:, isctrl] = -1e9; direct[te] = G[te, e.argmax(1)]
    Rf = np.tile(G[tr].mean(0), (m, 1))
    for nm, R in (("one table", Rf), ("message-dependent", Rm)):
        for beta in (0.0, 0.05):
            for seed in (1, 2, 3):
                pa = grpo(R, tr, te, seed, beta); k_ = (nm, beta); d = res.setdefault(k_, {"v": np.zeros((m, 3)), "h": [], "n": [], "c": [], "claim": []}); d["v"][te, seed - 1] = (pa[te] * G[te]).sum(1); d["h"].append((-(pa[te] * np.log(np.clip(pa[te], 1e-12, 1))).sum(1)).mean()); d["n"].append(len(set(pa[te].argmax(1).tolist()))); d["c"].append(pa[te][:, isctrl].sum(1).mean()); d["claim"].append((pa[te] * R[te]).sum(1).mean())
print(f"\nunseen authors: start (uniform) {boot(G[:, isq].mean(1))}; best fixed {boot(fixd)}; direct argmax of the message reward {boot(direct)}")
for k_, d in res.items():
    x = d["v"].mean(1); print(f"linear GRPO, reward {k_[0]}, beta {k_[1]}: measured {boot(x)}; minus fixed {boot(x - fixd)}; minus direct {boot(x - direct)}; reward believed {np.mean(d['claim']):+.4f}; entropy {np.mean(d['h']):.2f}; distinct greedy per fold {np.mean(d['n']):.1f}; controls {np.mean(d['c']):.4f}", flush=True)
# Same split as the language-model pilot.
ua = np.random.default_rng(3).permutation(np.unique(aS)); te_a = set(ua[:len(ua) // 5]); tr3 = np.array([i for i in range(m) if aS[i] not in te_a]); te3 = np.array([i for i in range(m) if aS[i] in te_a]); Rlm = np.array([eig(a, tr3) for a in range(m)])
np.savez(f"{cache}/msg_table.npz", G=G, Rlm=Rlm, LR=LR, ans=ans, s0=s0, yS=yS, S=S, KL=G); e = Rlm[te3].copy(); e[:, isctrl] = -1e9; print(f"\nlanguage-model split: direct argmax on {len(te3)} unseen authors {boot(G[te3, e.argmax(1)])}; distinct {len(set(e.argmax(1).tolist()))}")
