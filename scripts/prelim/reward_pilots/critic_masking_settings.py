"""Critic rebuild of the LLM reward table (same seeds as llm_table.py), plus falsification controls. No LLM calls: reads cached quotes only."""
import csv, glob, json, os, re, sys
import numpy as np
root, qf, cache = sys.argv[1], sys.argv[2], sys.argv[3]; PS = 34; PC = 400
csv.field_size_limit(10**8); rng = np.random.default_rng(0); Q = json.load(open(qf)); T = len(Q); isctrl = np.arange(T) >= T - 4; isdisc = (np.arange(T) >= 44) & ~isctrl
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
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from transformers import AutoModel, AutoTokenizer
dev = "cpu"; name = "sentence-transformers/all-MiniLM-L6-v2"; tok = AutoTokenizer.from_pretrained(name); enc = AutoModel.from_pretrained(name).to(dev); enc.train(False)
@torch.no_grad()
def emb(texts, bs=128):
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=96, return_tensors="pt").to(dev); h = enc(**b).last_hidden_state; m = b["attention_mask"].unsqueeze(-1); v = (h * m).sum(1) / m.sum(1); out.append(torch.nn.functional.normalize(v, dim=1).cpu().numpy())
    return np.concatenate(out)

S = np.array([int(k) for k in store]); inS = np.zeros(n, bool); inS[S] = True; sa = set(au[S]); train = np.array([i for i in range(n) if not inS[i] and au[i] not in sa]); m = len(S); yS = y[S]; ix = np.arange(m)
print("share of first sentences changed by mask", np.mean([MASK.search(p[0]) is not None for p in posts]))
lsm = lambda z: z - np.logaddexp.reduce(z, axis=1, keepdims=True); Ts = np.exp(np.linspace(-1.5, 2, 36))
def temp(s, yy):
    return Ts[np.argmax([lsm(s / t)[np.arange(len(yy)), yy].mean() for t in Ts])]
nc = ~isctrl; folds = list(GroupKFold(5, shuffle=True, random_state=0).split(ix, groups=au[S]))
ca = set(np.random.default_rng(0).choice(train, len(train) // 8, replace=False)); fi0 = train[~np.isin(train, list(ca))]; ci_ = np.array(sorted(ca))
cache_e = {}
def ee(texts):
    miss = [t for t in texts if t not in cache_e]
    if miss:
        v = emb(miss)
        for t, x in zip(miss, v):
            cache_e[t] = x
    return np.array([cache_e[t] for t in texts])
def run(maskD, maskS, tag):
    r0 = np.random.default_rng(100); mD = (lambda t: MASK.sub("this", t)) if maskD else (lambda t: t); mS = (lambda t: MASK.sub("this", t)) if maskS else (lambda t: t)
    eD = ee([mD(p[0]) for p in posts]); dim = eD.shape[1]; rows_x, rows_y = [], []
    for i in train:
        Es = ee([mS(s) for s in posts[i][1:]])
        for _ in range(6):
            k = r0.integers(1, 3); v = Es[r0.choice(len(Es), min(k, len(Es)), replace=False)].mean(0); v = v / (np.linalg.norm(v) + 1e-9); rows_x.append(np.r_[eD[i], v, 1.0]); rows_y.append(y[i])
        rows_x.append(np.r_[eD[i], np.zeros(dim), 0.0]); rows_y.append(y[i])
    X = np.array(rows_x); Y = np.array(rows_y); grp = np.repeat(train, 7); cm = np.array([g in ca for g in grp])
    clf0 = LogisticRegression(C=3, max_iter=400).fit(eD[fi0], y[fi0]); clf1 = LogisticRegression(C=3, max_iter=400).fit(X[~cm], Y[~cm]); T0 = temp(clf0.decision_function(eD[ci_]), y[ci_]); T1 = temp(clf1.decision_function(X[cm]), Y[cm])
    s0 = lsm(clf0.decision_function(eD[S]) / T0); D0 = s0[ix, yS]; G = np.zeros((m, T)); KL = np.zeros((m, T)); ans = np.zeros((m, T), bool); P1 = np.zeros((m, T, C)); word = np.zeros((m, T), bool)
    for a, i in enumerate(S):
        xs = np.tile(np.r_[eD[i], np.zeros(dim), 0.0], (T, 1))
        for k, qt in store[str(i)].items():
            qt = [q for q in qt if q.strip()]
            if qt:
                j = int(k); v = ee([mS(q) for q in qt]).mean(0); xs[j, dim:2 * dim] = v / (np.linalg.norm(v) + 1e-9); xs[j, -1] = 1.0; ans[a, j] = True; word[a, j] = any(MASK.search(q) for q in qt)
        s1 = lsm(clf1.decision_function(xs) / T1); s1[~ans[a]] = s0[a]; P1[a] = s1; G[a] = s1[np.arange(T), yS[a]] - D0[a]; KL[a] = (np.exp(s1) * (s1 - s0[a])).sum(1)
    qg, qk = G.mean(0), KL.mean(0); sl, _ = np.polyfit(qk[nc], qg[nc], 1); r = np.corrcoef(qk[nc], qg[nc])[0, 1]; rs = lambda M: np.mean([np.corrcoef(M[p[:m // 2]].mean(0)[nc], M[p[m // 2:]].mean(0)[nc])[0, 1] for p in (np.random.default_rng(s).permutation(m) for s in range(100))])
    fx = np.zeros(m); picks = []
    for tr, te in folds:
        b = KL[tr].mean(0).argmax(); fx[te] = G[te, b]; picks.append(Q[b][:36])
    rnd = G[:, nc].mean(1); d = fx - rnd; rr = np.random.default_rng(9); bb = [d[rr.integers(0, m, m)].mean() for _ in range(2000)]; A = ans[:, nc]
    print(f"\n[{tag}] T0 {T0:.2f} T1 {T1:.2f}; prior remaining {-D0.mean():.3f} top1 {(s0.argmax(1)==yS).mean():.3f}; calibration slope {sl:.2f} r {r:.3f}; answered claimed {KL[:,nc][A].mean():.3f} measured {G[:,nc][A].mean():+.3f}; reliab KL {rs(KL):.3f} gain {rs(G):.3f}; fixed {fx.mean():+.3f} random {rnd.mean():+.3f} room {d.mean():+.3f} [{np.percentile(bb,2.5):+.3f},{np.percentile(bb,97.5):+.3f}]; picks {sorted(set(picks))}")
    w = word[:, nc]
    print(f"   by quote partition: with condition word claimed {KL[:,nc][w].mean():.3f} measured {G[:,nc][w].mean():+.3f} n {w.sum()}; without claimed {KL[:,nc][A & ~w].mean():.3f} measured {G[:,nc][A & ~w].mean():+.3f} n {(A & ~w).sum()}; top Qs: " + "; ".join(f"{qk[j]:.3f}/{qg[j]:+.3f} {Q[j][:28]}" for j in np.argsort(-qk)[:4]))
    return s0, P1, ans, G, KL, D0
out = run(True, False, "plan: D masked, S unmasked")
s0, P1, ans, G, KL, D0 = out
run(True, True, "D masked, S masked everywhere (f1 retrained)")
run(False, False, "natural: D and S unmasked")
# Coherent channel: answered flag is part of A. Cross-fitted empirical l(answered|y,q) with Laplace; Bayes update on the silent branch and on the answered branch.
Gc = np.zeros_like(G); KLc = np.zeros_like(KL)
for tr, te in folds:
    for j in range(T):
        la = np.array([(ans[tr, j][yS[tr] == c].sum() + .5) / ((yS[tr] == c).sum() + 1) for c in range(C)])
        for a in te:
            if ans[a, j]:
                s = P1[a, j] + np.log(la)
            else:
                s = s0[a] + np.log(1 - la)
            s = s - np.logaddexp.reduce(s); Gc[a, j] = s[yS[a]] - s0[a, yS[a]]; KLc[a, j] = (np.exp(s) * (s - s0[a])).sum()
A = ans; qgc, qkc = Gc.mean(0), KLc.mean(0)
print(f"\n[silence as information, cross-fitted] silent rows claimed {KLc[:, nc][~A[:, nc]].mean():.4f} measured {Gc[:, nc][~A[:, nc]].mean():+.4f}; answered rows claimed {KLc[:, nc][A[:, nc]].mean():.4f} measured {Gc[:, nc][A[:, nc]].mean():+.4f}; question means claimed {qkc[nc].mean():.4f} measured {qgc[nc].mean():+.4f} vs plan {KL[:, nc].mean():.4f} {G[:, nc].mean():+.4f}")
print("top by coherent KL:", "; ".join(f"{qkc[j]:.3f}/{qgc[j]:+.3f} (plan {KL[:, j].mean():.3f}) {Q[j][:40]}" for j in np.argsort(-qkc)[:8]))
from scipy.stats import spearmanr
print("rank corr plan KL vs coherent KL across questions", spearmanr(KL.mean(0)[nc], qkc[nc]).statistic, "; plan gain vs coherent gain", spearmanr(G.mean(0)[nc], qgc[nc]).statistic)
print("controls under coherent: KL", qkc[isctrl].round(4), "gain", qgc[isctrl].round(4))
# Natural class shares
sz = {}
for c in classes:
    sz[c] = sum(1 for _ in csv.DictReader(open(f"{root}/{c}_2019_features_tfidf_256.csv", newline="", errors="replace")))
tot = sum(sz.values()); pv = np.array([sz[c] / tot for c in classes]); print("natural post shares", {c: round(sz[c] / tot, 3) for c in classes}, "entropy", round(float(-(pv * np.log(pv)).sum()), 3))
