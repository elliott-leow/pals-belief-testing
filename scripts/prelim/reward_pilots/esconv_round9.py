"""Plan v14 rule at the real fold sizes. Table on 60% of dialogues, audit on 20%, test on 20%, rotating. Supported cells keep their value; a band failing reliability cannot pay above 0; -u only for unsupported cells.
Stratified SNIPS by band. Usage: esconv_round9.py <base.npz> <rows.json>"""
import json
import sys
from collections import Counter

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold

B = np.load(sys.argv[1]); rows = json.load(open(sys.argv[2])); gain = B["d1"] - B["d0"]; n = len(rows)
g = np.array([r["d"] for r in rows]); pos = np.array([r["pos"] for r in rows]); isq = np.array([r["isq"] for r in rows]); tb = np.digitize(pos, [4, 8, 14]); NB = 4; share = np.bincount(tb, minlength=NB) / n
qi = np.where(isq)[0]; Z = TruncatedSVD(50, random_state=0).fit_transform(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2).fit_transform(rows[i]["q"] for i in qi))
labs = {K: KMeans(K, n_init=5, random_state=0).fit_predict(Z) for K in (12, 30)}


def se_mean(x, d):
    u, inv = np.unique(d, return_inverse=True); s = np.bincount(inv, x); c = np.bincount(inv); m = s.sum() / c.sum(); return m, np.sqrt(((s - m * c) ** 2).sum()) / c.sum()


def reliab(tr, act, T, b, reps=40, mc=8):
    m = tr[(tb[tr] == b) & (act[tr] < T)]; ds = np.unique(g[m]); rs = []
    for s in range(reps):
        h = set(np.random.default_rng(s).permutation(ds)[:len(ds) // 2]); x = np.array([d in h for d in g[m]]); a, c = [], []
        for t in range(T):
            u = act[m] == t
            if (u & x).sum() >= mc and (u & ~x).sum() >= mc:
                a.append(gain[m][u & x].mean()); c.append(gain[m][u & ~x].mean())
        if len(a) >= 3 and np.std(a) > 0 and np.std(c) > 0:
            rs.append(np.corrcoef(a, c)[0, 1])
    return (float(np.mean(rs)), float(np.percentile(rs, 5))) if len(rs) >= 10 else (-1.0, -1.0)


def run(T, min_n, kappa, seed=2):
    act = np.full(n, T); act[qi] = labs[T]; N = T + 1; mu, rew = np.zeros((n, N)), np.zeros((n, N)); folds = list(GroupKFold(5, shuffle=True, random_state=seed).split(gain, groups=g)); te_sets = [f[1] for f in folds]; rew_a, mu_a = np.zeros((n, N)), np.zeros((n, N)); info = []
    for k in range(5):
        te = te_sets[k]; au = te_sets[(k + 1) % 5]; tr = np.concatenate([te_sets[j] for j in range(5) if j not in (k, (k + 1) % 5)])
        lb = tr[tb[tr] == NB - 1]; mq, sq = se_mean(gain[lb][isq[lb]], g[lb][isq[lb]]); mc, sc = se_mean(gain[lb][~isq[lb]], g[lb][~isq[lb]]); lam = max(mq - mc + 1.64 * np.hypot(sq, sc), 1e-3); allow = {}; cell = {}
        for b in range(NB):
            rr = reliab(tr, act, T, b); allow[b] = rr[0] >= .5 and rr[1] >= .2; trb = tr[tb[tr] == b]; base = gain[trb][act[trb] == T].mean()
            for a in range(T):
                ii = trb[act[trb] == a]
                if len(ii) >= min_n:
                    m, s = se_mean(gain[ii], g[ii]); v = (m - kappa * s - base) - lam; cell[(a, b)] = v if allow[b] else min(v, 0.0)
        pv = [v for v in cell.values() if v > 0]; u = np.percentile(pv, 90) if pv else lam
        for b in range(NB):
            trb = tr[tb[tr] == b]; p = (np.bincount(act[trb], minlength=N) + .5) / (len(trb) + .5 * N); vals = np.array([cell.get((a, b), -u) for a in range(T)] + [0.0])
            for S, MU, R in ((te, mu, rew), (au, mu_a, rew_a)):
                x = S[tb[S] == b]; MU[x] = p; R[x] = vals
        info.append(dict(allow=[int(allow[b]) for b in range(NB)], paying=sorted({a for (a, b), v in cell.items() if v > 0}), lam=round(float(lam), 4), u=round(float(u), 3), n7=int(((act[tr] == 7) & (tb[tr] == 0)).sum()) if T == 12 else None))
    pick = lambda R: np.where(R[:, :T].max(1) > 0, R[:, :T].argmax(1), T); return act, mu, rew, pick(rew), mu_a, rew_a, pick(rew_a), info


def soft(a, N, eps=.1):
    p = np.full((n, N), eps / N); p[np.arange(n), a] += 1 - eps; return p


def strat(pi, act, mu, ii, mask=None):
    tot = 0.0; wt = 0.0
    for b in range(NB):
        j = ii[tb[ii] == b]
        if mask is not None:
            j = j[mask[j]]
        if len(j) == 0:
            continue
        w = np.clip(pi[j, act[j]] / np.clip(mu[j, act[j]], 1e-3, 1), 0, 20); tot += share[b] * (np.sum(w * gain[j]) / max(np.sum(w), 1e-9)); wt += share[b]
    return tot / wt


def diff(pa, pb, act, mu, reps=400):
    ds = np.unique(g); by = {d: np.where(g == d)[0] for d in ds}; D = []
    for s in range(reps):
        ii = np.concatenate([by[d] for d in np.random.default_rng(s).choice(ds, len(ds))]); D.append(strat(pa, act, mu, ii) - strat(pb, act, mu, ii))
    return f"{np.mean(D):+.3f} [{np.percentile(D, 2.5):+.3f},{np.percentile(D, 97.5):+.3f}]"


print("types min kappa: value | minus never | minus uniform | asks | paying types per fold | bands passing per fold")
all_idx = np.arange(n)
for T, mn, k in ((12, 40, 1.64), (12, 40, 1.0), (12, 20, 1.64), (12, 20, 1.0), (12, 30, 1.64), (30, 40, 1.64), (30, 20, 1.64)):
    act, mu, rew, pol, mua, rea, pola, info = run(T, mn, k); N = T + 1; pa = soft(pol, N); pn = soft(np.full(n, T), N); pu = np.zeros((n, N)); pu[:, :T] = 1 / T
    print(f" {T} {mn} {k}: {strat(pa, act, mu, all_idx):+.3f} | {diff(pa, pn, act, mu)} | {diff(pa, pu, act, mu)} | {np.mean(pol != T):.3f} | {[i['paying'] for i in info]} | {[i['allow'] for i in info]}")
    if (T, mn, k) == (12, 40, 1.64):
        print("   type-7 band-0 training rows per fold", [i["n7"] for i in info], "lambda", [i["lam"] for i in info], "u", [i["u"] for i in info]); print("   asks by band", [round(float(np.mean(pol[tb == b] != T)), 3) for b in range(NB)], "shares", sorted(Counter(pol.tolist()).items(), key=lambda x: -x[1])[:4])
        wrow = rew.std(1); print("   within-row SD of unscaled reward by band", [round(float(wrow[tb == b].mean()), 3) for b in range(NB)])
        b0 = tb == 0; prd = rew[np.arange(n), pol]; asks = pol != T; print(f"   table value of chosen asks above continue {prd[asks].mean():+.3f}")
        # pooled audit gap, band 0 and asks only: table value minus realised on audit rows, realised against continue.
        am = pola != T; G = []; ds = np.unique(g)
        by = {d: np.where(g == d)[0] for d in ds}
        for s in range(400):
            ii = np.concatenate([by[d] for d in np.random.default_rng(s).choice(ds, len(ds))]); j = ii[am[ii] & (act[ii] == pola[ii])]; jn = ii[am[ii] & (act[ii] == T)]; G.append(rea[j, pola[j]].mean() - (gain[j].mean() - gain[jn].mean()))
        print(f"   pooled audit gap over five audit folds, rows chosen and logged the same {(am & (act == pola)).sum()}: table minus realised {np.mean(G):+.3f} [{np.percentile(G, 2.5):+.3f},{np.percentile(G, 97.5):+.3f}]")

# First band alone, at the real fold sizes.
act, mu, rew, pol, mua, rea, pola, info = run(12, 40, 1.64); N = 13; pa = soft(pol, N); pn = soft(np.full(n, 12), N); pu = np.zeros((n, N)); pu[:, :12] = 1 / 12; ds = np.unique(g[tb == 0]); by = {d: np.where((g == d) & (tb == 0))[0] for d in ds}
for nm, pb in (("never", pn), ("uniform over types", pu)):
    D = [(lambda ii: strat(pa, act, mu, ii) - strat(pb, act, mu, ii))(np.concatenate([by[d] for d in np.random.default_rng(r).choice(ds, len(ds))])) for r in range(400)]
    print(f"first band, 60% tables: argmax minus {nm} {np.mean(D):+.3f} [{np.percentile(D, 2.5):+.3f},{np.percentile(D, 97.5):+.3f}]")
