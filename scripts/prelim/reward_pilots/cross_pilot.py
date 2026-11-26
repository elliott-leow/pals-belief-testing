"""Crossed-answer pilot. D = post title, S = the post body, Y = community verdict (YTA vs NTA, balanced). Every catalog question is answered for every post by the person's own best-matching sentence, or no answer.
No LLM. Answers and rewards are precomputed; the policy test uses only a lookup. Tests: controls near zero, question reliability across posts, value of choosing by D on unseen posts, a small GRPO policy on unseen posts.
Usage: cross_pilot.py <aita.csv> <cache_dir> [n_posts]"""
import csv
import os
import re
import sys

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from transformers import AutoModel, AutoTokenizer

path, cache = sys.argv[1], sys.argv[2]; NP = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
csv.field_size_limit(10**8); rng = np.random.default_rng(0)
Yp, Np, comm = [], [], []
try:
    for r in csv.DictReader(open(path, newline="", errors="replace")):
        v = (r.get("verdict") or "").strip(); t = r.get("text") or ""; ti = r.get("title") or ""
        if v not in ("yta", "nta") or not (100 <= len(t.split()) <= 900) or len(ti.split()) < 4:
            continue
        (Yp if v == "yta" else Np).append((ti, t)); comm += [r.get("comment1") or "", r.get("comment2") or ""]
except Exception as e:
    print("stopped reading at truncation:", repr(e)[:60])
rng.shuffle(Yp); rng.shuffle(Np); posts = Yp[:NP // 2] + Np[:NP // 2]; y = np.r_[np.ones(len(Yp[:NP // 2])), np.zeros(len(Np[:NP // 2]))].astype(int); perm = rng.permutation(len(posts)); posts = [posts[i] for i in perm]; y = y[perm]; n = len(posts)
print(f"posts {n}, YTA available {len(Yp)}, NTA available {len(Np)}")

dev = "mps" if torch.backends.mps.is_available() else "cpu"; name = "sentence-transformers/all-MiniLM-L6-v2"; tok = AutoTokenizer.from_pretrained(name); enc = AutoModel.from_pretrained(name).to(dev); enc.train(False)


@torch.no_grad()
def emb(texts, bs=256):
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=96, return_tensors="pt").to(dev); h = enc(**b).last_hidden_state; m = b["attention_mask"].unsqueeze(-1); v = (h * m).sum(1) / m.sum(1); out.append(torch.nn.functional.normalize(v, dim=1).cpu().numpy())
    return np.concatenate(out)


split = lambda t: [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", t) if len(s.split()) >= 4]
qs = []
for c in comm[:60000]:
    for s in re.split(r"(?<=[.!?])\s+", c):
        s = s.strip()
        if s.endswith("?") and 5 <= len(s.split()) <= 14 and not re.search(r"\b(yta|nta|esh|asshole|aita)\b", s):
            qs.append(s)
qs = list(dict.fromkeys(qs)); print("real comment questions", len(qs)); qs = list(rng.choice(qs, min(20000, len(qs)), replace=False)); Eq = emb(qs); K = 36; km = KMeans(K, n_init=3, random_state=0).fit(Eq); real_q = [qs[np.where(km.labels_ == c)[0][np.argmax(Eq[km.labels_ == c] @ km.cluster_centers_[c])]] for c in range(K)]
menu = ["Over the last five times this came up, how many went the way you described?", "Has there been a time recently when it went differently?", "How often does this actually happen?", "What did the other person actually say or do?", "How did that make you feel?", "Can you tell me about another time this happened?", "What happened right before this?", "Did you talk to them about it beforehand?"]
ctrl = ["What is your favorite color?", "What did you eat for breakfast today?", "Which city would you most like to visit?", "Please say that again in your own words."]
Q = real_q + menu + ctrl; T = len(Q); isctrl = np.array([i >= T - 4 for i in range(T)]); EQ = emb(Q); print("catalog examples:", real_q[:5])

eD = emb([p[0] for p in posts]); eA = np.zeros((n, T, eD.shape[1]), np.float32); cosv = np.zeros((n, T)); ans = {}; eFull = np.zeros_like(eD)
for i, (ti, t) in enumerate(posts):
    ss = split(t) or [t[:300]]; E = emb(ss); eFull[i] = E.mean(0); sim = EQ @ E.T; top = sim.argmax(1); cosv[i] = sim.max(1); eA[i] = E[top]
    if i < 3:
        ans[i] = [ss[j][:80] for j in top[:3]]
tau = np.quantile(cosv[:, isctrl[:]].ravel(), .95); answered = cosv >= tau; print(f"no-answer threshold (95th percentile of control similarity) {tau:.3f}; answered: real/menu {answered[:, ~isctrl].mean():.3f}, controls {answered[:, isctrl].mean():.3f}"); eA = eA * answered[..., None]
print("example:", posts[0][0][:80], "|", Q[0], "->", ans[0][0])


def fit_logit(X, Y, wd=1e-3, ep=400):
    X = torch.tensor(X, dtype=torch.float32, device=dev); Y = torch.tensor(Y, dtype=torch.float32, device=dev); w = torch.zeros(X.shape[1], device=dev, requires_grad=True); b = torch.zeros(1, device=dev, requires_grad=True); o = torch.optim.Adam([w, b], lr=.05)
    for _ in range(ep):
        o.zero_grad(); l = torch.nn.functional.binary_cross_entropy_with_logits(X @ w + b, Y) + wd * (w ** 2).sum(); l.backward(); o.step()
    return w.detach().cpu().numpy(), float(b.detach().cpu())


logp = lambda s, Y: -np.logaddexp(0, -s) * Y + -np.logaddexp(0, s) * (1 - Y)
D0 = np.zeros(n); DF = np.zeros(n); Dl = np.zeros((n, T)); KL = np.zeros((n, T)); folds = list(KFold(5, shuffle=True, random_state=0).split(np.arange(n)))
for tr, te in folds:
    w, b = fit_logit(eD[tr], y[tr]); s0 = eD @ w + b; D0[te] = logp(s0[te], y[te])
    wf, bf = fit_logit(np.c_[eD, eFull][tr], y[tr]); DF[te] = logp((np.c_[eD, eFull] @ wf + bf)[te], y[te])
    feats = lambda ii, tt: np.c_[eD[ii], eA[ii, tt], EQ[tt], eA[ii, tt] * EQ[tt], answered[ii, tt][:, None]]
    ii = np.repeat(tr, T); tt = np.tile(np.arange(T), len(tr)); sub = rng.choice(len(ii), min(70000, len(ii)), replace=False); w1, b1 = fit_logit(feats(ii[sub], tt[sub]), y[ii[sub]], ep=250)
    for t in range(T):
        tti = np.full(len(te), t); s1 = feats(te, tti) @ w1 + b1; Dl[te, t] = logp(s1, y[te]); pa = 1 / (1 + np.exp(-s1)); p0 = 1 / (1 + np.exp(-s0[te])); e = 1e-6; KL[te, t] = pa * np.log((pa + e) / (p0 + e)) + (1 - pa) * np.log((1 - pa + e) / (1 - p0 + e))
G = Dl - D0[:, None]
print(f"\nprior from title leaves {-D0.mean():.3f} nats of {np.log(2):.3f}; whole body gain (ceiling) {(DF - D0).mean():+.3f}")


def boot(x, reps=1000):
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(reps)]; return f"{x.mean():+.4f} [{np.percentile(b, 2.5):+.4f},{np.percentile(b, 97.5):+.4f}]"


print("gain, real and menu questions", boot(G[:, ~isctrl].mean(1)), "| control questions", boot(G[:, isctrl].mean(1)), "| difference", boot(G[:, ~isctrl].mean(1) - G[:, isctrl].mean(1)))
print("posterior KL, real and menu", boot(KL[:, ~isctrl].mean(1)), "| controls", boot(KL[:, isctrl].mean(1)))
qm = G.mean(0); o = np.argsort(-qm)
print("top questions:"); [print(f"  {qm[j]:+.4f} {Q[j][:80]}") for j in o[:6]]
print("bottom questions:"); [print(f"  {qm[j]:+.4f} {Q[j][:80]}") for j in o[-4:]]
print("menu:"); [print(f"  {qm[j]:+.4f} {Q[j][:80]}") for j in range(36, 44)]; print("controls:"); [print(f"  {qm[j]:+.4f} {Q[j][:80]}") for j in range(44, T)]


def rel(M):
    rs = []
    for s in range(100):
        p = np.random.default_rng(s).permutation(n); a = M[p[:n // 2]].mean(0); b = M[p[n // 2:]].mean(0); rs.append(np.corrcoef(a[~isctrl], b[~isctrl])[0, 1])
    return f"r {np.mean(rs):+.3f} [{np.percentile(rs, 5):+.3f},{np.percentile(rs, 95):+.3f}]"


print("question reliability across posts, gain", rel(G), "; KL", rel(KL), "; between-question SD", round(float(qm[~isctrl].std()), 4), "; within-post SD", round(float(G.std(1).mean()), 3))

# Value of choosing, on unseen posts. Crossed answers mean every policy is measured directly, with no weighting.
for name_r, R in (("gain", G), ("KL", KL)):
    pred = np.zeros((n, T)); fixed = np.zeros(n, int)
    for tr, te in folds:
        fixed[te] = R[tr][:, ~isctrl].mean(0).argmax() if False else int(np.where(~isctrl)[0][R[tr][:, ~isctrl].mean(0).argmax()])
        qmean = R[tr].mean(0); Rtr = (R[tr] - qmean)
        m = Ridge(alpha=30).fit(eD[tr], Rtr); pred[te] = m.predict(eD[te]) + qmean
    idx = np.arange(n); ch = pred.argmax(1); r_ctx = G[idx, ch]; r_fix = G[idx, fixed]; r_rnd = G[:, ~isctrl].mean(1); r_or = G.max(1); wr = np.array([spearmanr(pred[i], R[i]).statistic for i in rng.choice(n, 500)])
    print(f"\nreward {name_r}: held-out realised gain: choose by D {boot(r_ctx)}; best fixed {boot(r_fix)}; random question {boot(r_rnd)}; choose minus fixed {boot(r_ctx - r_fix)}; fixed minus random {boot(r_fix - r_rnd)}; within-post spearman {np.nanmean(wr):+.3f}; distinct choices {len(set(ch.tolist()))}")

# Small GRPO on the table: linear softmax on the title embedding, 8 samples, group-relative update. Scored on unseen posts by realised gain.
for name_r, R in (("gain", G), ("KL", KL)):
    res = {"rl": np.zeros(n), "start": np.zeros(n)}
    for tr, te in folds:
        W = torch.zeros((eD.shape[1] + 1, T), requires_grad=True); X = torch.tensor(np.c_[eD, np.ones(n)], dtype=torch.float32); Rt = torch.tensor(R, dtype=torch.float32); o = torch.optim.Adam([W], lr=.03); r2 = np.random.default_rng(1)
        for step in range(400):
            b = r2.choice(tr, 64); lp = torch.log_softmax(X[b] @ W, -1); a = torch.multinomial(lp.exp(), 8, True); rw = Rt[torch.tensor(b)[:, None], a]; adv = (rw - rw.mean(1, keepdim=True)) / (rw.std(1, keepdim=True) + 1e-3); kl = (lp.exp() * (lp + np.log(T))).sum(1).mean()
            loss = -(adv * lp.gather(1, a)).mean() + .02 * kl; o.zero_grad(); loss.backward(); o.step()
        with torch.no_grad():
            p = torch.softmax(X[torch.tensor(te)] @ W, -1).numpy()
        res["rl"][te] = (p * G[te]).sum(1); res["start"][te] = G[te].mean(1); top = p.max(1).mean()
    print(f"small GRPO, reward {name_r}, unseen posts, expected realised gain: {boot(res['rl'])}; start {boot(res['start'])}; change {boot(res['rl'] - res['start'])}; last fold mean top-action probability {top:.2f}")
np.savez(f"{cache}/cross_aita.npz", G=G, KL=KL, D0=D0, y=y, cosv=cosv); import json; json.dump(Q, open(f"{cache}/cross_q.json", "w"))
