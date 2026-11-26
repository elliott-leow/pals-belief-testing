"""Corrected reward table (plan v13). Context is the turn band only, which the policy can see. A band pays for asking only if it passes a reliability gate on its own training rows.
Actions: catalog types plus CONTINUE (a real non-question turn). r = LCB(t, band) - mean(CONTINUE, band) - lambda; unsupported or gated-off asks pay -u. Tested on held-out dialogues, across a fixed grid.
Usage: esconv_round6.py <base.npz> <rows.json>. Arrays are the cached per-row gains from the same evaluator as esconv_round5."""
import json
import sys
from collections import Counter

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold

B = np.load(sys.argv[1]); rows = json.load(open(sys.argv[2])); gain = B["d1"] - B["d0"]; n = len(rows)
g = np.array([r["d"] for r in rows]); pos = np.array([r["pos"] for r in rows]); isq = np.array([r["isq"] for r in rows]); tb = np.digitize(pos, [4, 8, 14]); NB = 4
qi = np.where(isq)[0]; qv = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2).fit(rows[i]["q"] for i in qi); QM = qv.transform(rows[i]["q"] for i in qi); Z = TruncatedSVD(50, random_state=0).fit_transform(QM)
idx = {(int(g[i]), int(pos[i])): i for i in range(n)}


def se_mean(x, d):
    u, inv = np.unique(d, return_inverse=True); s = np.bincount(inv, x); c = np.bincount(inv); m = s.sum() / c.sum(); return m, np.sqrt(((s - m * c) ** 2).sum()) / c.sum()


def band_reliability(tr, act, T, b, reps=40, min_cell=8):
    """Split the band's training dialogues in halves; correlate type means. Returns mean r and 5th percentile."""
    m = tr[(tb[tr] == b) & (act[tr] < T)]; ds = np.unique(g[m]); rs = []
    for s in range(reps):
        h = set(np.random.default_rng(s).permutation(ds)[:len(ds) // 2]); x = np.array([d in h for d in g[m]]); a, c = [], []
        for t in range(T):
            u = act[m] == t
            if (u & x).sum() >= min_cell and (u & ~x).sum() >= min_cell:
                a.append(gain[m][u & x].mean()); c.append(gain[m][u & ~x].mean())
        if len(a) >= 3 and np.std(a) > 0 and np.std(c) > 0:
            rs.append(np.corrcoef(a, c)[0, 1])
    return (float(np.mean(rs)), float(np.percentile(rs, 5))) if len(rs) >= 10 else (-1.0, -1.0)


def table(T, lab, min_n, kappa, gate=True, seed=2):
    act = np.full(n, T); act[qi] = lab; N = T + 1
    mu, rew = np.zeros((n, N)), np.zeros((n, N)); folds = GroupKFold(5, shuffle=True, random_state=seed).split(gain, groups=g); info = []
    for tr, te in folds:
        # lambda: upper bound of question minus continue in the last band, floored at a small positive value so it cannot vanish
        lb = tr[tb[tr] == NB - 1]; mq, sq = se_mean(gain[lb][isq[lb]], g[lb][isq[lb]]); mc, sc = se_mean(gain[lb][~isq[lb]], g[lb][~isq[lb]]); lam = max(mq - mc + 1.64 * np.hypot(sq, sc), 1e-3)
        pays = {b: (band_reliability(tr, act, T, b) if gate else (1, 1)) for b in range(NB)}; allow = {b: (pays[b][0] >= .5 and pays[b][1] >= .2) for b in pays}
        cell = {}
        for b in range(NB):
            trb = tr[tb[tr] == b]; base = gain[trb][act[trb] == T].mean()
            for a in range(T):
                ii = trb[act[trb] == a]
                if len(ii) >= min_n:
                    m, s = se_mean(gain[ii], g[ii]); cell[(a, b)] = (m - kappa * s - base) - lam
        pos_vals = [v for v in cell.values() if v > 0]; u = np.percentile(pos_vals, 90) if pos_vals else lam
        for b in range(NB):
            trb = tr[tb[tr] == b]; teb = te[tb[te] == b]; mu[teb] = (np.bincount(act[trb], minlength=N) + .5) / (len(trb) + .5 * N)
            for a in range(T):
                rew[teb, a] = cell.get((a, b), -u) if allow[b] else -u
        info.append(dict(lam=round(float(lam), 4), u=round(float(u), 4), allow=[int(allow[b]) for b in range(NB)], r=[round(pays[b][0], 2) for b in range(NB)]))
    pol = np.where(rew[:, :T].max(1) > 0, rew[:, :T].argmax(1), T)
    return act, mu, rew, pol, info


def soft(a, N, eps=.1):
    p = np.full((n, N), eps / N); p[np.arange(n), a] += 1 - eps; return p


def compare(act, mu, pol, T, mask=None, reps=500):
    mask = np.ones(n, bool) if mask is None else mask; N = T + 1; ds = np.unique(g[mask]); by = {d: np.where((g == d) & mask)[0] for d in ds}; sets = [np.concatenate([by[d] for d in np.random.default_rng(s).choice(ds, len(ds))]) for s in range(reps)]
    W = lambda pi: np.clip(pi[np.arange(n), act] / np.clip(mu[np.arange(n), act], 1e-3, 1), 0, 20); val = lambda w, i: np.sum(w[i] * gain[i]) / np.sum(w[i])
    wa, wn = W(soft(pol, N)), W(soft(np.full(n, T), N)); unif = np.zeros((n, N)); unif[:, :T] = 1 / T; wu = W(unif); wl = W(mu)
    f = lambda w: (lambda d: f"{np.mean(d):+.3f} [{np.percentile(d, 2.5):+.3f},{np.percentile(d, 97.5):+.3f}]")(np.array([val(wa, i) - val(w, i) for i in sets]))
    mid = np.where(mask)[0]; ess = wa[mask].sum() ** 2 / (wa[mask] ** 2).sum()
    return dict(value=round(float(val(wa, mid)), 3), ess=int(ess), minus_never=f(wn), minus_uniform=f(wu), minus_logged=f(wl))


labs = {K: KMeans(K, n_init=5, random_state=0).fit_predict(Z) for K in (12, 30)}
print("gain by turn band, question vs continue:", [(round(float(gain[(tb == b) & isq].mean()), 3), round(float(gain[(tb == b) & ~isq].mean()), 3), int(((tb == b) & isq).sum())) for b in range(NB)])
print("\nGrid (types, min rows, kappa): minus-never | minus-uniform | minus-logged | value | ESS | share asking | bands paying, first two folds")
for T in (12, 30):
    for mn in (20, 40, 60, 80):
        for k in (1.0, 1.64):
            act, mu, rew, pol, info = table(T, labs[T], mn, k); c = compare(act, mu, pol, T)
            print(f"  {T:2d} {mn:3d} {k:4.2f}: {c['minus_never']} | {c['minus_uniform']} | {c['minus_logged']} | {c['value']:+.3f} | {c['ess']} | {np.mean(pol != T):.2f} | {[i['allow'] for i in info][:2]}")

T = 12; act, mu, rew, pol, info = table(T, labs[T], 40, 1.64); print("\nPrimary 12/40/1.64 lambda,u,allow,r by fold:"); [print("  ", i) for i in info]
print("policy shares", sorted(Counter(pol.tolist()).items(), key=lambda x: -x[1])); print("asks by band", [round(float(np.mean(pol[tb == b] != T)), 2) for b in range(NB)]); print("within-row reward SD by band, nats", [round(float(rew[tb == b].std(1).mean()), 4) for b in range(NB)])
print("table's value of its argmax above continue, asks only, nats", round(float(rew[np.arange(n), pol][pol != T].mean()), 3) if (pol != T).any() else None)
for b in range(NB):
    m = tb == b; print(f"  band {b}:", compare(act, mu, pol, T, m))

a2, m2, r2, p2, _ = table(T, labs[T], 40, 1.64, gate=False); print("\nno band gate:", compare(a2, m2, p2, T), "asks by band", [round(float(np.mean(p2[tb == b] != T)), 2) for b in range(NB)])

# Placebo: the reply BEFORE this question cannot be caused by it. A selected type's lagged gain should not exceed continue's.
lag = np.array([idx.get((int(g[i]), int(pos[i]) - 2), -1) for i in range(n)]); has = lag >= 0
res_now = gain.copy(); res_lag = np.full(n, np.nan); res_lag[has] = gain[lag[has]]
for b in range(NB):
    m = tb == b; res_now[m] -= gain[m & (act == T)].mean(); bm = m & has & (act == T)
    if bm.any():
        res_lag[m] -= np.nanmean(res_lag[bm])
print("\nplacebo by selected type (current minus continue; lagged minus continue):")
for t in sorted({int(x) for x in pol if x != T}):
    u = (act == t) & has & (tb <= 1)
    if u.sum() >= 15:
        d, s = se_mean(res_lag[u], g[u]); e, se2 = se_mean(res_now[u], g[u]); print(f"  type {t}: n={u.sum()} current {e:+.3f}+/-{1.96 * se2:.3f}; lagged {d:+.3f}+/-{1.96 * s:.3f}")

print("\nconsistency, selected types, band 0: top-quartile similarity to medoid vs rest; medoid wording")
labq = labs[T]
for t in sorted({int(x) for x in pol if x != T}):
    ii = np.where(labq == t)[0]; c = Z[ii].mean(0); sim = Z[ii] @ c / (np.linalg.norm(Z[ii], axis=1) * np.linalg.norm(c) + 1e-9); rq = qi[ii]; b0 = tb[rq] == 0; cut = np.quantile(sim[b0], .75) if b0.sum() else 0; hi = gain[rq][b0 & (sim >= cut)]; lo = gain[rq][b0 & (sim < cut)]
    print(f"  type {t}: n={b0.sum()} near {hi.mean():+.3f} rest {lo.mean():+.3f}; '{rows[rq[np.argmax(sim)]]['q'][:70]}'")
ln = np.log1p([len(r["a"].split()) for r in rows]); print("\nreply-length check, question rows: corr(gain, log length)", round(float(np.corrcoef(gain[isq], ln[isq])[0, 1]), 3))
