"""Plan v16 rule. Table values are standardised offline: type minus CONTINUE within strata of band x H(f0) x words said, weighted to the band's own row mix, so the estimate matches a policy that asks in every row of the band.
The reward still depends only on (type, band). Strata use Y only in estimation, never at reward time. A stratum with fewer than 3 rows of the type contributes 0. Evaluation stratifies the same way.
Usage: esconv_round10.py <base.npz> <rows.json>"""
import json
import sys
from collections import Counter

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold

B = np.load(sys.argv[1]); rows = json.load(open(sys.argv[2])); gain = B["d1"] - B["d0"]; H0 = B["H0"]; n = len(rows)
g = np.array([r["d"] for r in rows]); pos = np.array([r["pos"] for r in rows]); isq = np.array([r["isq"] for r in rows]); said = np.array([len(r["D"].split()) for r in rows]); tb = np.digitize(pos, [4, 8, 14]); NB = 4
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


def strata(idx_fit):
    """Terciles of H(f0) and of words said, per band, from the given rows. Returns a stratum label for every row."""
    lab = np.zeros(n, int)
    for b in range(NB):
        f = idx_fit[tb[idx_fit] == b]; c1 = np.quantile(H0[f], [1 / 3, 2 / 3]); c2 = np.quantile(said[f], [1 / 3, 2 / 3]); m = tb == b; lab[m] = np.digitize(H0[m], c1) * 3 + np.digitize(said[m], c2)
    return lab


def std_effect(tr, act, T, a, b, st):
    trb = tr[tb[tr] == b]; est, var = 0.0, 0.0; used = 0.0
    for s in range(9):
        c = trb[st[trb] == s]; w = len(c) / len(trb); ta = c[act[c] == a]; co = c[act[c] == T]
        if len(ta) >= 3 and len(co) >= 3:
            m1, s1 = se_mean(gain[ta], g[ta]); m0, s0 = se_mean(gain[co], g[co]); est += w * (m1 - m0); var += w ** 2 * (s1 ** 2 + s0 ** 2); used += w
    return est, np.sqrt(var), used


def run(T, min_n, kappa, seed=2):
    act = np.full(n, T); act[qi] = labs[T]; N = T + 1; mu, rew, unl = np.zeros((n, N)), np.zeros((n, N)), np.zeros((n, N)); mua, rea, una = np.zeros((n, N)), np.zeros((n, N)), np.zeros((n, N)); folds = list(GroupKFold(5, shuffle=True, random_state=seed).split(gain, groups=g)); te_sets = [f[1] for f in folds]; info = []; lab_st = np.zeros(n, int)
    for k in range(5):
        te = te_sets[k]; au = te_sets[(k + 1) % 5]; tr = np.concatenate([te_sets[j] for j in range(5) if j not in (k, (k + 1) % 5)]); st = strata(tr)
        lb = tr[tb[tr] == NB - 1]; mq, sq = se_mean(gain[lb][isq[lb]], g[lb][isq[lb]]); mc, sc = se_mean(gain[lb][~isq[lb]], g[lb][~isq[lb]]); lam = max(mq - mc + 1.64 * np.hypot(sq, sc), 1e-3); allow = {}; cell = {}; est_cell = {}
        for b in range(NB):
            rr = reliab(tr, act, T, b); allow[b] = rr[0] >= .5 and rr[1] >= .2; trb = tr[tb[tr] == b]
            for a in range(T):
                if (act[trb] == a).sum() >= min_n:
                    e, s, used = std_effect(tr, act, T, a, b, st); v = e - kappa * s - lam; cell[(a, b)] = v if allow[b] else min(v, 0.0); est_cell[(a, b)] = (e, s, used)
        pv = [v for v in cell.values() if v > 0]; u = np.percentile(pv, 90) if pv else lam
        for S in (te, au):
            lab_st[S] = st[S] if S is te else lab_st[S]
        for b in range(NB):
            trb = tr[tb[tr] == b]; vals = np.array([cell.get((a, b), -u) for a in range(T)] + [0.0]); un = np.array([est_cell.get((a, b), (0, 0, 0))[0] for a in range(T)] + [0.0])
            for s in range(9):
                c = trb[st[trb] == s]; p = (np.bincount(act[c], minlength=N) + .5) / (len(c) + .5 * N)
                x = te[(tb[te] == b) & (st[te] == s)]; mu[x] = p; rew[x] = vals; unl[x] = un
                x2 = au[(tb[au] == b) & (st[au] == s)]; mua[x2] = p; rea[x2] = vals; una[x2] = un
        info.append(dict(allow=[int(allow[b]) for b in range(NB)], paying={f"{a}/{b}": round(float(v), 3) for (a, b), v in cell.items() if v > 0}, lam=round(float(lam), 4), u=round(float(u), 3), e7=tuple(round(float(x), 3) for x in est_cell.get((7, 0), (0, 0, 0))) if T == 12 else None))
    pick = lambda R: np.where(R[:, :T].max(1) > 0, R[:, :T].argmax(1), T); return act, mu, rew, unl, pick(rew), mua, rea, una, pick(rea), info


strat_eval = None


def soft(a, N, eps=.1):
    p = np.full((n, N), eps / N); p[np.arange(n), a] += 1 - eps; return p


def value(pi, act, mu, ii, band=None):
    """Self-normalised IPW within band x stratum, combined at row share. Weights clipped at 20. Strata come from the row's own fold via mu's grouping, re-derived on all rows for evaluation."""
    tot = 0.0; wt = 0.0
    for b in range(NB):
        if band is not None and b != band:
            continue
        for s in range(9):
            j = ii[(tb[ii] == b) & (ST[ii] == s)]
            if len(j) == 0:
                continue
            w = np.clip(pi[j, act[j]] / np.clip(mu[j, act[j]], 1e-3, 1), 0, 20)
            if w.sum() <= 0:
                continue
            tot += len(j) * (np.sum(w * gain[j]) / np.sum(w)); wt += len(j)
    return tot / wt


ST = strata(np.arange(n))


def diff(pa, pb, act, mu, band=None, reps=300):
    ds = np.unique(g if band is None else g[tb == band]); by = {d: np.where((g == d) if band is None else ((g == d) & (tb == band)))[0] for d in ds}; D = []
    for r in range(reps):
        ii = np.concatenate([by[d] for d in np.random.default_rng(r).choice(ds, len(ds))]); D.append(value(pa, act, mu, ii, band) - value(pb, act, mu, ii, band))
    return f"{np.mean(D):+.3f} [{np.percentile(D, 2.5):+.3f},{np.percentile(D, 97.5):+.3f}]"


print("types min kappa: minus never, all turns | asks | paying type/band: value, per fold | bands passing")
for T, mn, k in ((12, 40, 1.64), (12, 40, 1.0), (12, 20, 1.64), (12, 20, 1.0), (12, 30, 1.64), (12, 30, 1.0), (30, 40, 1.64)):
    act, mu, rew, unl, pol, mua, rea, una, pola, info = run(T, mn, k); N = T + 1; pa = soft(pol, N); pn = soft(np.full(n, T), N)
    print(f" {T} {mn} {k}: {diff(pa, pn, act, mu)} | {np.mean(pol != T):.3f} | {[i['paying'] for i in info]} | {[i['allow'] for i in info]}")
    if (T, mn, k) == (12, 40, 1.64):
        pu = np.zeros((n, N)); pu[:, :T] = 1 / T
        print("   first band: minus never", diff(pa, pn, act, mu, 0), "; minus uniform", diff(pa, pu, act, mu, 0)); print("   all turns: minus uniform", diff(pa, pu, act, mu)); print("   type 7 standardised (estimate, se, share of band covered) by fold", [i["e7"] for i in info], "lambda", [i["lam"] for i in info], "u", [i["u"] for i in info])
        print("   asks by band", [round(float(np.mean(pol[tb == b] != T)), 3) for b in range(NB)], "shares", sorted(Counter(pol.tolist()).items(), key=lambda x: -x[1])[:4]); asks = pol != T; prd = rew[np.arange(n), pol]; print(f"   lowered table value of chosen asks {prd[asks].mean():+.3f}; unlowered {unl[np.arange(n), pol][asks].mean():+.3f}")
        am = pola != T; same = am & (act == pola); ds = np.unique(g); by = {d: np.where(g == d)[0] for d in ds}; G = []
        for s in range(400):
            ii = np.concatenate([by[d] for d in np.random.default_rng(s).choice(ds, len(ds))]); j = ii[same[ii]]; c = ii[am[ii] & (act[ii] == T)]; eff = 0.0; wt = 0.0
            for z in np.unique(ST[j]):
                a_ = j[ST[j] == z]; b_ = c[ST[c] == z]
                if len(b_) >= 3:
                    w_ = (ST[ii][am[ii]] == z).sum(); eff += w_ * (gain[a_].mean() - gain[b_].mean()); wt += w_
            if wt:
                G.append(una[j, pola[j]].mean() - eff / wt)
        print(f"   pooled audit gap, chosen asks in supported cells, rows {same.sum()}: unlowered table minus realised {np.mean(G):+.3f} [{np.percentile(G, 2.5):+.3f},{np.percentile(G, 97.5):+.3f}]")
