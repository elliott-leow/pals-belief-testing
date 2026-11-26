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
print(f"\nprior leaves {-D0.mean():.3f} of {np.log(C):.3f} nats; mean prior entropy {(-(np.exp(s0) * s0).sum(1)).mean():.3f}; mean top prior prob {np.exp(s0).max(1).mean():.3f}")

print("\nA. ANSWER RATES")
rate = ans.mean(0)
print(f"open and real {rate[:36].mean():.3f}; menu {rate[36:44].mean():.3f}; discriminating {rate[isdisc].mean():.3f}; controls {rate[isctrl].mean():.3f}; per post answered of {isq.sum()}: {ans[:, isq].sum(1).mean():.1f}")
print("highest:"); [print(f"  {rate[j]:.2f} {Q[j][:60]}") for j in np.argsort(-rate)[:6]]
print(f"questions under 10% answered: {(rate[isq] < .10).sum()} of {isq.sum()}; median answered posts per question per community at 34 posts {np.median(rate[isq]) * 34:.1f}")

print("\nB. SILENCE TOP 10 BY MEASURED")
lsmv = lambda z: z - np.logaddexp.reduce(z, axis=-1, keepdims=True)
folds = list(GroupKFold(5, shuffle=True, random_state=0).split(np.arange(m), groups=au[S]))
def channel(tr):
    pa = np.stack([(ans[tr][yS[tr] == c].sum(0) + 1) / ((yS[tr] == c).sum() + 2) for c in range(C)], 1); return np.log(pa), np.log(1 - pa)
def evid(a, L1, L0):
    return np.where(ans[a][:, None], L1 + LR[a], L0)
Gs = np.zeros((m, T))
for tr, te in folds:
    L1, L0 = channel(tr)
    for a in te:
        post = lsmv(s0[a][None, :] + evid(a, L1, L0)); Gs[a] = post[np.arange(T), yS[a]] - s0[a][yS[a]]
qs = Gs.mean(0); [print(f"  {r + 1:2d}. {qs[j]:+.3f} answered {rate[j]:.2f} {Q[j][:60]}") for r, j in enumerate(np.argsort(-qs)[:10])]

print("\nC. CEILING: WHOLE REST OF THE POST, SAME MASKING, UNSEEN AUTHORS", flush=True)
idx = np.r_[train, S]; ES = np.stack([(lambda v: v / (np.linalg.norm(v) + 1e-9))(emb([M(x) for x in posts[i][1:]]).mean(0)) for i in idx]); Xw = np.c_[eD[idx], ES]; ntr = len(train)
cut = ntr * 7 // 8; pm = np.random.default_rng(1).permutation(ntr); fit, cal = pm[:cut], pm[cut:]; cw = LogisticRegression(C=3, max_iter=400).fit(Xw[fit], y[train[fit]]); Tw = temp(cw.decision_function(Xw[cal]), y[train[cal]]); sw = lsm(cw.decision_function(Xw[ntr:]) / Tw)
print(f"whole post gain {boot(sw[np.arange(m), yS] - D0)}; best question quote-only {G.mean(0).max():+.4f}; top-1 accuracy prior {(s0.argmax(1) == yS).mean():.3f}, with whole post {(sw.argmax(1) == yS).mean():.3f}")

print("\nD. CHOICE BY TABLE SIZE (posts per community on the table's training side; f0 and f1 unchanged)", flush=True)
def eig(lp, by, ev):
    p = np.exp(lp); tot = np.zeros(T)
    for c in range(C):
        if p[c] < 1e-4 or len(by[c]) == 0:
            continue
        E = ev(by[c]); q_ = lsmv(lp[None, None, :] + E); tot += p[c] * (np.exp(q_) * (q_ - lp[None, None, :])).sum(2).mean(1)
    return tot
for k in (7, 14, 20, 27):
    out = []
    for seed in range(6):
        r = np.random.default_rng(100 + seed); fq = np.zeros(m); mq = np.zeros(m); fs = np.zeros(m); ms = np.zeros(m); cl = np.zeros(m); nd = set(); rq = np.zeros(m); rs = np.zeros(m)
        for tr, te in folds:
            sub = np.concatenate([r.choice(tr[yS[tr] == c], min(k, (yS[tr] == c).sum()), replace=False) for c in range(C)]); by = [sub[yS[sub] == c] for c in range(C)]
            vq = G[sub].mean(0); vq[isctrl] = -1e9; fq[te] = G[te, int(vq.argmax())]; rq[te] = G[te][:, isq].mean(1)
            evq = lambda rows: LR[rows].transpose(1, 0, 2)
            for a in te:
                e = eig(s0[a], by, evq); e[isctrl] = -1; mq[a] = G[a, e.argmax()]
            L1, L0 = channel(sub); vals = np.zeros(T)
            for a in sub:
                vals += lsmv(s0[a][None, :] + evid(a, L1, L0))[np.arange(T), yS[a]] - s0[a][yS[a]]
            vals[isctrl] = -1e9; j = int(vals.argmax()); gt = np.zeros((len(te), T)); evs = lambda rows: np.stack([evid(x, L1, L0) for x in rows], 1)
            for n_, a in enumerate(te):
                gt[n_] = lsmv(s0[a][None, :] + evid(a, L1, L0))[np.arange(T), yS[a]] - s0[a][yS[a]]; e = eig(s0[a], by, evs); e[isctrl] = -1; c_ = int(e.argmax()); ms[a] = gt[n_, c_]; cl[a] = e[c_]; nd.add(c_)
            fs[te] = gt[:, j]; rs[te] = gt[:, isq].mean(1)
        out.append((fq.mean(), mq.mean(), rq.mean(), fs.mean(), ms.mean(), rs.mean(), cl.mean(), len(nd), (ms - fs).mean(), (mq - fq).mean()))
    o = np.mean(out, 0); sd = np.std(out, 0)
    print(f"k={k:2d}: quote-only fixed {o[0]:+.4f} message {o[1]:+.4f} diff {o[9]:+.4f} (seed SD {sd[9]:.4f}) random {o[2]:+.4f} | silence fixed {o[3]:+.4f} message {o[4]:+.4f} diff {o[8]:+.4f} (seed SD {sd[8]:.4f}) random {o[5]:+.4f} claimed {o[6]:.4f} overclaim {o[6] - o[4]:+.4f} distinct {o[7]:.0f}", flush=True)

print("\nE. ELIGIBLE POSTS PER COMMUNITY (distinct authors, 6-60 sentences)", flush=True)
for c in classes:
    seen = set(); tot = 0
    for r_ in csv.DictReader(open(f"{root}/{c}_2019_features_tfidf_256.csv", newline="", errors="replace")):
        tot += 1; a_ = r_.get("author") or ""
        if a_ not in ("", "[deleted]") and 6 <= len(split(re.sub(r"\br/\w+", "", r_.get("post") or ""))) <= 60:
            seen.add(a_)
    print(f"  {c}: posts {tot}; eligible authors {len(seen)}")
