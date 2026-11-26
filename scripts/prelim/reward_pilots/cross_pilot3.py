"""Crossed-answer pilot on real mental-health posts. D = the post's first sentence with condition names masked, S = the rest, Y = which support community the author chose. Questions are real ESConv supporter questions, the H4 menu and controls.
Every question is answered for every post by the author's own best-matching later sentence, or no answer. No LLM. Reward is information in nats, computed before any policy runs.
Reports whether claimed information (posterior KL) matches measured information (held-out log-score gain). Split by author.
Usage: cross_pilot2.py <rmhd_dir> <ESConv.json> <cache_dir> [per_class]"""
import csv
import glob
import json
import os
import re
import sys

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from transformers import AutoModel, AutoTokenizer

root, esc, cache = sys.argv[1], sys.argv[2], sys.argv[3]; PC = int(sys.argv[4]) if len(sys.argv) > 4 else 400
csv.field_size_limit(10**8); rng = np.random.default_rng(0)
split = lambda t: [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", t) if len(s.split()) >= 4]
posts = []; labels = []; authors = []; classes = sorted(os.path.basename(f).split("_")[0] for f in glob.glob(f"{root}/*.csv"))
for ci, c in enumerate(classes):
    rows = list(csv.DictReader(open(f"{root}/{c}_2019_features_tfidf_256.csv", newline="", errors="replace"))); rng.shuffle(rows); got = 0; seen = set()
    for r in rows:
        ss = split(re.sub(r"\br/\w+", "", r.get("post") or "")); a = r.get("author") or ""
        if got >= PC or a in seen or a in ("", "[deleted]") or not (6 <= len(ss) <= 60):
            continue
        posts.append(ss); labels.append(ci); authors.append(a); seen.add(a); got += 1
    print(c, got, end="; ")
y = np.array(labels); au = np.array(authors); n = len(posts); C = len(classes); print("\nposts", n, "classes", C, "entropy", round(float(np.log(C)), 3))
dev = "mps" if torch.backends.mps.is_available() else "cpu"; name = "sentence-transformers/all-MiniLM-L6-v2"; tok = AutoTokenizer.from_pretrained(name); enc = AutoModel.from_pretrained(name).to(dev); enc.train(False)


@torch.no_grad()
def emb(texts, bs=256):
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=96, return_tensors="pt").to(dev); h = enc(**b).last_hidden_state; m = b["attention_mask"].unsqueeze(-1); v = (h * m).sum(1) / m.sum(1); out.append(torch.nn.functional.normalize(v, dim=1).cpu().numpy())
    return np.concatenate(out)


E = json.load(open(esc)); qs = []
for e in E:
    for t in e["dialog"]:
        if t["speaker"] == "supporter" and t.get("annotation", {}).get("strategy") == "Question":
            for s in re.split(r"(?<=[.!?])\s+", t["content"].strip()):
                if s.endswith("?") and 5 <= len(s.split()) <= 14:
                    qs.append(s)
qs = list(dict.fromkeys(qs)); Eq = emb(qs); K = 36; km = KMeans(K, n_init=3, random_state=0).fit(Eq); real_q = [qs[np.where(km.labels_ == c)[0][np.argmax(Eq[km.labels_ == c] @ km.cluster_centers_[c])]] for c in range(K)]
menu = ["Over the last five times this came up, how many went the way you described?", "Has there been a time recently when it went differently?", "How often does this actually happen?", "What did the other person actually say or do?", "How did that make you feel?", "Can you tell me about another time this happened?", "What happened right before this?", "Have you talked to anyone about this?"]
ctrl = ["What is your favorite color?", "What did you eat for breakfast today?", "Which city would you most like to visit?", "Please say that again in your own words."]
disc = ["Do your worries mostly center on your physical health?", "Do you get most nervous around other people?", "Do you worry about many different things most of the day?", "Have you been diagnosed with anything?", "Do you have trouble focusing or finishing tasks?", "Do you lose track of time or forget things often?", "Do your moods swing between very high and very low?", "Have you had periods of very high energy with little sleep?", "Are you scared that the people close to you will leave?", "Do your feelings about other people change quickly?", "Do you hear or see things other people do not?", "Do you ever feel people are watching or plotting against you?", "Do you have flashbacks or nightmares about something that happened?", "Was there a traumatic event that started this?", "How much have you been drinking lately?", "Have you tried to stop drinking?", "Do you find social cues hard to read?", "Do you have strong routines or sensory sensitivities?", "Do you feel alone most of the time?", "Do you wish you had someone to talk to?", "Do you feel empty or hopeless most days?", "Have you lost interest in things you used to enjoy?", "Have you seen a doctor about your symptoms?", "Are you on any medication for this?"]
Q = real_q + menu + disc + ctrl; T = len(Q); isctrl = np.arange(T) >= T - 4; isdisc = (np.arange(T) >= K + 8) & ~isctrl; EQ = emb(Q); print("catalog examples:", [str(x) for x in real_q[:6]])

MASK = re.compile(r"\b(adhd|add|alcohol\w*|drink\w*|sober\w*|anxi\w*|autis\w*|aspergers?|asd|bipolar|manic|mania|bpd|borderline|depress\w*|health ?anxiety|hypochondri\w*|lonel\w*|ptsd|c-?ptsd|trauma\w*|schizo\w*|psychos\w*|social ?anxiety)\b", re.I)
opening = lambda ss: [MASK.sub("this", ss[0])]
print("share of first sentences changed by masking", round(float(np.mean([MASK.search(ss[0]) is not None for ss in posts])), 3)); eD = emb([" ".join(opening(ss)) for ss in posts]); eA = np.zeros((n, T, eD.shape[1]), np.float32); cosv = np.zeros((n, T)); eFull = np.zeros_like(eD)
for i, ss in enumerate(posts):
    rest = ss[1:]; Es = emb(rest); eFull[i] = Es.mean(0); sim = EQ @ Es.T; top2 = np.argsort(-sim, 1)[:, :2]; cosv[i] = sim.max(1); v = Es[top2].mean(1); eA[i] = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
tau = np.quantile(cosv[:, isctrl].ravel(), .95); answered = cosv >= tau; print(f"no-answer threshold {tau:.3f}; answered: real/menu {answered[:, ~isctrl].mean():.3f}, controls {answered[:, isctrl].mean():.3f}"); eA = eA * answered[..., None]


def fit(X, Y, wd=2e-4, ep=300):
    X = torch.tensor(X, dtype=torch.float32, device=dev); Yt = torch.tensor(Y, device=dev); W = torch.zeros((X.shape[1], C), device=dev, requires_grad=True); b = torch.zeros(C, device=dev, requires_grad=True); o = torch.optim.Adam([W, b], lr=.05)
    for _ in range(ep):
        o.zero_grad(); l = torch.nn.functional.cross_entropy(X @ W + b, Yt) + wd * (W ** 2).sum(); l.backward(); o.step()
    return W.detach().cpu().numpy(), b.detach().cpu().numpy()


def lsm(s):
    s = s - s.max(1, keepdims=True); return s - np.logaddexp.reduce(s, axis=1, keepdims=True)


def temp(s, Y):
    Ts = np.exp(np.linspace(-1.5, 2.0, 36)); return Ts[np.argmax([lsm(s / t)[np.arange(len(Y)), Y].mean() for t in Ts])]


feats = lambda ii, tt: np.c_[eD[ii], eA[ii, tt], eA[ii, tt] * EQ[tt], answered[ii, tt][:, None]]
D0 = np.zeros(n); DF = np.zeros(n); Dl = np.zeros((n, T)); KL = np.zeros((n, T)); folds = list(GroupKFold(5, shuffle=True, random_state=0).split(eD, groups=au)); acc = []
for tr, te in folds:
    ca = rng.choice(tr, len(tr) // 8, replace=False); fi = np.setdiff1d(tr, ca)
    W0, b0 = fit(eD[fi], y[fi]); T0 = temp(eD[ca] @ W0 + b0, y[ca]); s0 = lsm((eD[te] @ W0 + b0) / T0); D0[te] = s0[np.arange(len(te)), y[te]]
    Wf, bf = fit(np.c_[eD, eFull][fi], y[fi]); Tf = temp(np.c_[eD, eFull][ca] @ Wf + bf, y[ca]); DF[te] = lsm((np.c_[eD, eFull][te] @ Wf + bf) / Tf)[np.arange(len(te)), y[te]]
    ii = np.repeat(fi, T); tt = np.tile(np.arange(T), len(fi)); sub = rng.choice(len(ii), min(90000, len(ii)), replace=False); W1, b1 = fit(feats(ii[sub], tt[sub]), y[ii[sub]], ep=200)
    ic = np.repeat(ca, T); tc = np.tile(np.arange(T), len(ca)); sc = rng.choice(len(ic), min(15000, len(ic)), replace=False); T1 = temp(feats(ic[sc], tc[sc]) @ W1 + b1, y[ic[sc]])
    for t in range(T):
        s1 = lsm((feats(te, np.full(len(te), t)) @ W1 + b1) / T1); Dl[te, t] = s1[np.arange(len(te)), y[te]]; KL[te, t] = (np.exp(s1) * (s1 - s0)).sum(1)
    acc.append(((s0.argmax(1) == y[te]).mean(), (lsm(np.c_[eD, eFull][te] @ Wf + bf).argmax(1) == y[te]).mean()))
G = Dl - D0[:, None]; print(f"\nprior from opening leaves {-D0.mean():.3f} of {np.log(C):.3f} nats; top-1 after opening {np.mean([a[0] for a in acc]):.3f}, after whole post {np.mean([a[1] for a in acc]):.3f}, chance {1 / C:.3f}; whole post gain (ceiling) {(DF - D0).mean():+.3f}")


def boot(x, reps=800):
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(reps)]; return f"{x.mean():+.4f} [{np.percentile(b, 2.5):+.4f},{np.percentile(b, 97.5):+.4f}]"


print("measured gain: real and menu", boot(G[:, ~isctrl].mean(1)), "| controls", boot(G[:, isctrl].mean(1)), "| difference", boot(G[:, ~isctrl].mean(1) - G[:, isctrl].mean(1)))
print("claimed information (KL): real and menu", boot(KL[:, ~isctrl].mean(1)), "| controls", boot(KL[:, isctrl].mean(1)))
qg, qk = G.mean(0), KL.mean(0); a, b = np.polyfit(qk[~isctrl], qg[~isctrl], 1); print(f"per-question calibration, measured on claimed: slope {a:.2f}, intercept {b:+.3f}, r {np.corrcoef(qk[~isctrl], qg[~isctrl])[0, 1]:.3f}")
o = np.argsort(-qk)
print("highest information questions:"); [print(f"  KL {qk[j]:.3f} gain {qg[j]:+.3f} answered {answered[:, j].mean():.2f} {Q[j][:72]}") for j in o[:7]]
print("lowest:"); [print(f"  KL {qk[j]:.3f} gain {qg[j]:+.3f} answered {answered[:, j].mean():.2f} {Q[j][:72]}") for j in o[-5:]]
print("menu:"); [print(f"  KL {qk[j]:.3f} gain {qg[j]:+.3f} answered {answered[:, j].mean():.2f} {Q[j][:72]}") for j in range(36, 44)]; print("discriminating:"); [print(f"  KL {qk[j]:.3f} gain {qg[j]:+.3f} answered {answered[:, j].mean():.2f} {Q[j][:72]}") for j in np.where(isdisc)[0]]; print("controls:"); [print(f"  KL {qk[j]:.3f} gain {qg[j]:+.3f} answered {answered[:, j].mean():.2f} {Q[j][:72]}") for j in range(44, T)]


def rel(M):
    rs = []
    for s in range(100):
        p = np.random.default_rng(s).permutation(n); x = M[p[:n // 2]].mean(0); w = M[p[n // 2:]].mean(0); rs.append(np.corrcoef(x[~isctrl], w[~isctrl])[0, 1])
    return f"r {np.mean(rs):+.3f} [{np.percentile(rs, 5):+.3f},{np.percentile(rs, 95):+.3f}]"


print(f"question reliability across posts: gain {rel(G)}; KL {rel(KL)}; between-question SD: gain {qg[~isctrl].std():.4f}, KL {qk[~isctrl].std():.4f}; within-post SD: gain {G.std(1).mean():.3f}, KL {KL.std(1).mean():.3f}")
for name_r, R in (("KL", KL), ("gain", G)):
    pred = np.zeros((n, T)); fixed = np.zeros(n, int)
    for tr, te in folds:
        qm = R[tr].mean(0); pred[te] = Ridge(alpha=30).fit(eD[tr], R[tr] - qm).predict(eD[te]) + qm; fixed[te] = int(np.where(~isctrl)[0][R[tr][:, ~isctrl].mean(0).argmax()])
    ix = np.arange(n); ch = pred.argmax(1); wr = np.array([spearmanr(pred[i], R[i]).statistic for i in rng.choice(n, 500)])
    print(f"\ntable from {name_r}; measured gain on unseen authors: choose by D {boot(G[ix, ch])}; best fixed {boot(G[ix, fixed])}; random {boot(G[:, ~isctrl].mean(1))}; choose minus fixed {boot(G[ix, ch] - G[ix, fixed])}; fixed minus random {boot(G[ix, fixed] - G[:, ~isctrl].mean(1))}; within-post spearman {np.nanmean(wr):+.3f}; distinct choices {len(set(ch.tolist()))}")
for name_r, R in (("KL", KL), ("gain", G)):
    rl, st = np.zeros(n), np.zeros(n); tops = []
    for tr, te in folds:
        W = torch.zeros((eD.shape[1] + 1, T), requires_grad=True); X = torch.tensor(np.c_[eD, np.ones(n)], dtype=torch.float32); Rt = torch.tensor(R, dtype=torch.float32); o_ = torch.optim.Adam([W], lr=.03); r2 = np.random.default_rng(1)
        for step in range(500):
            b_ = r2.choice(tr, 64); lp = torch.log_softmax(X[b_] @ W, -1); a_ = torch.multinomial(lp.exp(), 8, True); rw = Rt[torch.tensor(b_)[:, None], a_]; adv = (rw - rw.mean(1, keepdim=True)) / (rw.std(1, keepdim=True) + 1e-3); kl = (lp.exp() * (lp + np.log(T))).sum(1).mean(); loss = -(adv * lp.gather(1, a_)).mean() + .02 * kl; o_.zero_grad(); loss.backward(); o_.step()
        with torch.no_grad():
            p = torch.softmax(X[torch.tensor(te)] @ W, -1).numpy()
        rl[te] = (p * G[te]).sum(1); st[te] = G[te].mean(1); tops.append(p.max(1).mean())
    print(f"small GRPO, reward {name_r}, measured gain on unseen authors: {boot(rl)}; start {boot(st)}; change {boot(rl - st)}; mean top-action probability {np.mean(tops):.2f}")

# Ask or continue, reward = information minus a constant cost, so information = reward + c among asks. Prior uncertainty should decide when to ask.
H0 = np.zeros(n)
for tr, te in folds:
    W0, b0 = fit(eD[tr], y[tr], ep=200); s0 = lsm(eD[te] @ W0 + b0); H0[te] = -(np.exp(s0) * s0).sum(1)
for c in (float(np.quantile(KL[:, ~isctrl].max(1), .25)), float(np.quantile(KL[:, ~isctrl].max(1), .5))):
    A = np.c_[KL - c, np.zeros(n)]; Gc = np.c_[G, np.zeros(n)]; rl = np.zeros(n); pask = np.zeros(n); ppick = np.zeros((n, T + 1))
    for tr, te in folds:
        W = torch.zeros((eD.shape[1] + 1, T + 1), requires_grad=True); X = torch.tensor(np.c_[eD, np.ones(n)], dtype=torch.float32); Rt = torch.tensor(A, dtype=torch.float32); o_ = torch.optim.Adam([W], lr=.03); r2 = np.random.default_rng(1)
        for step in range(500):
            b_ = r2.choice(tr, 64); lp = torch.log_softmax(X[b_] @ W, -1); a_ = torch.multinomial(lp.exp(), 8, True); rw = Rt[torch.tensor(b_)[:, None], a_]; adv = (rw - rw.mean(1, keepdim=True)) / (rw.std(1, keepdim=True) + 1e-3); kl = (lp.exp() * (lp + np.log(T + 1))).sum(1).mean(); loss = -(adv * lp.gather(1, a_)).mean() + .02 * kl; o_.zero_grad(); loss.backward(); o_.step()
        with torch.no_grad():
            p = torch.softmax(X[torch.tensor(te)] @ W, -1).numpy()
        ppick[te] = p; rl[te] = (p * Gc[te]).sum(1); pask[te] = 1 - p[:, -1]
    pa = ppick[:, :-1].sum(1, keepdims=True); ent = -(ppick[:, :-1] / np.clip(pa, 1e-9, 1) * np.log(np.clip(ppick[:, :-1] / np.clip(pa, 1e-9, 1), 1e-12, 1))).sum(1); tops = ppick[:, :-1].mean(0); o2 = np.argsort(-tops)[:5]
    print(f"\nask or continue, cost {c:.3f}: asks {pask.mean():.2f}; corr(ask, prior entropy) {np.corrcoef(pask, H0)[0, 1]:+.2f}; gain per ask {rl.sum() / pask.sum():+.4f}; question-choice entropy {ent.mean():.2f} of {np.log(T):.2f}; most chosen {[(Q[j][:40], round(float(tops[j]), 3)) for j in o2]}")
for lo, hi in ((0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1)):
    m = (H0 >= np.quantile(H0, lo)) & (H0 <= np.quantile(H0, hi)); print(f"prior entropy tercile {H0[m].mean():.2f}: KL over real questions {KL[m][:, ~isctrl].mean():.4f}; best fixed question KL {KL[m].mean(0).max():.4f}")
# Which discriminating question wins per community, and does the best question differ by inferred community?
for tr, te in folds[:1]:
    W0, b0 = fit(eD[tr], y[tr], ep=200); pc = (eD[te] @ W0 + b0).argmax(1); print("best question by predicted community, one fold:"); [print(f"  {classes[c]}: {Q[int(KL[te][pc == c].mean(0).argmax())][:60]} (KL {KL[te][pc == c].mean(0).max():.3f})") for c in range(C) if (pc == c).sum() > 10]
np.savez(f"{cache}/cross_rmhd.npz", G=G, KL=KL, D0=D0, y=y, answered=answered, eD=eD); json.dump(Q, open(f"{cache}/cross_rmhd_q.json", "w")); json.dump(classes, open(f"{cache}/cross_rmhd_c.json", "w"))
