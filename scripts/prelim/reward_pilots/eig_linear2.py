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

Z = np.load(f"{cache}/msg_table2.npz"); Gt, Rm = Z["G"], Z["Rlm"]; assert np.array_equal(Z["S"], S); aS = au[S]
boot = lambda x: (lambda b: f"{x.mean():+.4f} [{np.percentile(b, 2.5):+.4f},{np.percentile(b, 97.5):+.4f}]")([x[rng.integers(0, len(x), len(x))].mean() for _ in range(800)])
ua = np.random.default_rng(3).permutation(np.unique(aS)); te_a = set(ua[:len(ua) // 5]); tr = np.array([i for i in range(m) if aS[i] not in te_a]); te = np.array([i for i in range(m) if aS[i] in te_a])
folds = list(GroupKFold(5, shuffle=True, random_state=0).split(np.arange(m), groups=aS)); fx = np.zeros(m)
for a_, b_ in folds:
    v = Gt[a_].mean(0).copy(); v[isctrl] = -1e9; fx[b_] = Gt[b_, int(v.argmax())]
print(f"Room, best fixed minus random, all table authors, cross-fitted: {boot(fx - Gt[:, isq].mean(1))}; best fixed {boot(fx)}; random {boot(Gt[:, isq].mean(1))}")
Rf = np.tile(Gt[tr].mean(0), (m, 1)); SC = {"message-dependent": 0.5 / Rm[tr].std(1).mean(), "one table": 0.5 / Rf[tr].std(1).mean()}; print("scale for within-group SD 0.5 at the start:", {k: round(float(v), 1) for k, v in SC.items()}, "raw SD", round(float(Rm[tr].std(1).mean()), 4), round(float(Rf[tr].std(1).mean()), 4), flush=True)
Xp = torch.tensor(np.c_[eD[S], np.ones(m)], dtype=torch.float32)
def grpo(R, s_, seed, beta, stdscale=False):
    W = torch.zeros((dim + 1, T), requires_grad=True); Rt = torch.tensor(R, dtype=torch.float32); o_ = torch.optim.AdamW([W], lr=.03, weight_decay=0.0); r3 = np.random.default_rng(seed); ref = torch.full((1, T), -float(np.log(T)))
    for _ in range(400):
        b = r3.choice(tr, 32); lp = torch.log_softmax(Xp[b] @ W, -1); a = torch.multinomial(lp.exp().detach(), 8, True); rw = Rt[torch.tensor(b)[:, None], a]; adv = s_ * (rw - rw.mean(1, keepdim=True)); kl = (lp.exp() * (lp - ref)).sum(1).mean(); loss = -(adv * lp.gather(1, a)).mean() + beta * kl; o_.zero_grad(); loss.backward(); o_.step()
    with torch.no_grad():
        return torch.softmax(Xp @ W, -1).numpy()
e = Rm.copy(); e[:, isctrl] = -1e9; print(f"on {len(te)} unseen authors: start {boot(Gt[te][:, isq].mean(1))}; direct argmax {boot(Gt[te, e[te].argmax(1)])} distinct {len(set(e[te].argmax(1).tolist()))}")
for nm, R in (("one table", Rf), ("message-dependent", Rm)):
    for s_, lab in ((1.0, "raw nats"), (SC[nm], "scaled")):
        for beta in (0.05,):
            vs = []; ds = []; tp = []; cc = []
            for seed in (1, 2, 3):
                pa = grpo(R, s_, seed, beta); vs.append((pa[te] * Gt[te]).sum(1)); ds.append(len(set(pa[te].argmax(1).tolist()))); tp.append(pa[te].max(1).mean()); cc.append(pa[te][:, isctrl].sum(1).mean())
            print(f"linear GRPO, A = s(R - group mean), {nm}, {lab}, beta {beta}: measured {boot(np.mean(vs, 0))}; distinct greedy {np.mean(ds):.1f}; top prob {np.mean(tp):.3f}; controls {np.mean(cc):.4f}", flush=True)
