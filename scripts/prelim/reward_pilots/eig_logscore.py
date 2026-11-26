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

from scipy.stats import spearmanr
boot = lambda x: (lambda b: f"{x.mean():+.4f} [{np.percentile(b, 2.5):+.4f},{np.percentile(b, 97.5):+.4f}]")([x[rng.integers(0, len(x), len(x))].mean() for _ in range(800)])
lsmv = lambda z: z - np.logaddexp.reduce(z, axis=-1, keepdims=True)
folds = list(GroupKFold(5, shuffle=True, random_state=0).split(np.arange(m), groups=au[S])); ix = np.arange(m)
# Same answered mask, a random sentence from the same post instead of the quote.
LRc = np.zeros((m, T, C)); rr = np.random.default_rng(9)
for a, i in enumerate(S):
    Es = emb([M(x) for x in posts[i][1:]]); xs = np.tile(np.r_[eD[i], np.zeros(dim), 0.0], (T, 1)); xs[:, dim:2 * dim] = Es[rr.integers(0, len(Es), T)]; xs[:, -1] = 1.0; s1 = lsm(clf1.decision_function(xs) / T1); s1[~ans[a]] = s0[a]; LRc[a] = s1 - s0[a]
def score(lp, by, L):
    """Both forms of EIG(q,D), averaged over training authors r in community y, weighted by P(y|D). L: authors x T x C evidence."""
    p = np.exp(lp); k_ = np.zeros(T); l_ = np.zeros(T)
    for c in range(C):
        if len(by[c]) == 0 or p[c] < 1e-4:
            continue
        q_ = lsmv(lp[None, None, :] + L[by[c]]); k_ += p[c] * (np.exp(q_) * (q_ - lp[None, None, :])).sum(2).mean(0); l_ += p[c] * (q_[:, :, c] - lp[c]).mean(0)
    return k_, l_
def run(L, Gm, lab):
    Ek = np.zeros((m, T)); El = np.zeros((m, T)); fx = np.zeros(m)
    for tr, te in folds:
        by = [tr[yS[tr] == c] for c in range(C)]; v = Gm[tr].mean(0).copy(); v[isctrl] = -1e9; fx[te] = Gm[te, int(v.argmax())]
        for a in te:
            Ek[a], El[a] = score(s0[a], by, L)
    print(f"\n{lab}: random {boot(Gm[:, isq].mean(1))}; best fixed {boot(fx)}")
    for nm, E in (("KL form", Ek), ("log-score form", El)):
        e = E.copy(); e[:, isctrl] = -1e9; ch = e.argmax(1); v = Gm[ix, ch]; top = np.argsort(-np.bincount(ch, minlength=T))[:5]
        q_e, q_g = E.mean(0)[isq], Gm.mean(0)[isq]; sl, _ = np.polyfit(q_e, q_g, 1)
        print(f"  {nm}: choose by message {boot(v)}; minus fixed {boot(v - fx)}; predicted of chosen {E[ix, ch].mean():.4f}; distinct {len(set(ch.tolist()))}; per-question measured on predicted slope {sl:.2f}, r {np.corrcoef(q_e, q_g)[0, 1]:.3f}; within-person spearman {np.nanmean([spearmanr(E[a][isq], Gm[a][isq]).statistic for a in ix]):+.3f}; within-question SD {E.std(0).mean():.4f}, between {E.mean(0)[isq].std():.4f}")
        print("    chosen:", [(Q[int(j)][:36], int((ch == j).sum())) for j in top])
    return Ek, El
Ek, El = run(LR, G, "QUOTES, NO ANSWER = 0")
Eck, Ecl = run(LRc, G, "CONTROL: RANDOM SENTENCE IN THE CHANNEL, SCORED ON REAL QUOTES")
print(f"\nquote minus random sentence, predicted EIG averaged over messages and questions: KL {boot((Ek - Eck)[:, isq].mean(1))}; log-score {boot((El - Ecl)[:, isq].mean(1))}")
# Silence, log-score form.
Ls = np.zeros((m, T)); Gs = np.zeros((m, T)); fx = np.zeros(m)
for tr, te in folds:
    pa = np.stack([(ans[tr][yS[tr] == c].sum(0) + 1) / ((yS[tr] == c).sum() + 2) for c in range(C)], 1); L1, L0 = np.log(pa), np.log(1 - pa); Ev = np.stack([np.where(ans[a][:, None], L1 + LR[a], L0) for a in range(m)]); by = [tr[yS[tr] == c] for c in range(C)]
    val = (lsmv(s0[tr][:, None, :] + Ev[tr])[np.arange(len(tr)), :, yS[tr]] - s0[tr, yS[tr]][:, None]).mean(0); val[isctrl] = -1e9; j = int(val.argmax())
    Gs[te] = lsmv(s0[te][:, None, :] + Ev[te])[np.arange(len(te)), :, yS[te]] - s0[te, yS[te]][:, None]; fx[te] = Gs[te, j]
    for a in te:
        _, Ls[a] = score(s0[a], by, Ev)
e = Ls.copy(); e[:, isctrl] = -1e9; ch = e.argmax(1); v = Gs[ix, ch]; print(f"\nSILENCE, LOG-SCORE: choose by message {boot(v)}; best fixed {boot(fx)}; minus fixed {boot(v - fx)}; random {boot(Gs[:, isq].mean(1))}; predicted of chosen {Ls[ix, ch].mean():.4f}; distinct {len(set(ch.tolist()))}; within-person spearman {np.nanmean([spearmanr(Ls[a][isq], Gs[a][isq]).statistic for a in ix]):+.3f}")
print("chosen:", [(Q[int(j)][:36], int((ch == j).sum())) for j in np.argsort(-np.bincount(ch, minlength=T))[:6]])
