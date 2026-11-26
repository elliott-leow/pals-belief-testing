"""Critic round 2: tests of REWARD_PLAN v13. The setup and table functions are copied verbatim from esconv_round6.py."""
import json, sys
from collections import Counter
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold

base, rowsf, esconv = sys.argv[1:4]
B = np.load(base); rows = json.load(open(rowsf)); gain = B["d1"] - B["d0"]; n = len(rows)
g = np.array([r["d"] for r in rows]); pos = np.array([r["pos"] for r in rows]); isq = np.array([r["isq"] for r in rows]); tb = np.digitize(pos, [4, 8, 14]); NB = 4
qi = np.where(isq)[0]; qv = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2).fit(rows[i]["q"] for i in qi); QM = qv.transform(rows[i]["q"] for i in qi); Z = TruncatedSVD(50, random_state=0).fit_transform(QM)
idx = {(int(g[i]), int(pos[i])): i for i in range(n)}


def se_mean(x, d):
    u, inv = np.unique(d, return_inverse=True); s = np.bincount(inv, x); c = np.bincount(inv); m = s.sum() / c.sum(); return m, np.sqrt(((s - m * c) ** 2).sum()) / c.sum()


def band_reliability(tr, act, T, b, reps=40, min_cell=8):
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
        lb = tr[tb[tr] == NB - 1]; mq, sq = se_mean(gain[lb][isq[lb]], g[lb][isq[lb]]); mc, sc = se_mean(gain[lb][~isq[lb]], g[lb][~isq[lb]]); lam = max(mq - mc + 1.64 * np.hypot(sq, sc), 1e-3)
        pays = {b: (band_reliability(tr, act, T, b) if gate else (1, 1)) for b in range(NB)}; allow = {b: (pays[b][0] >= .5 and pays[b][1] >= .2) for b in pays}
        cell = {}
        for b in range(NB):
            trb = tr[tb[tr] == b]; base_ = gain[trb][act[trb] == T].mean()
            for a in range(T):
                ii = trb[act[trb] == a]
                if len(ii) >= min_n:
                    m, s = se_mean(gain[ii], g[ii]); cell[(a, b)] = (m - kappa * s - base_) - lam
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


labs = {K: KMeans(K, n_init=5, random_state=0).fit_predict(Z) for K in (12, 30)}
H0 = B["H0"]; ds_ = np.unique(g); T = 12
print("rows", n, "gain mean", round(float(gain.mean()), 4))


def W(pi, act, mu):
    return np.clip(pi[np.arange(n), act] / np.clip(mu[np.arange(n), act], 1e-3, 1), 0, 20)


shares = np.array([(tb == b).mean() for b in range(NB)])
by_d = {d: np.where(g == d)[0] for d in ds_}
SETS = [np.concatenate([by_d[d] for d in np.random.default_rng(s).choice(ds_, len(ds_))]) for s in range(500)]


def strat(w, ii):
    out = 0.0
    for b in range(NB):
        j = ii[tb[ii] == b]; out += shares[b] * (np.sum(w[j] * gain[j]) / np.sum(w[j]))
    return out


def plain(w, ii):
    return np.sum(w[ii] * gain[ii]) / np.sum(w[ii])


def fmt(d, c):
    return f"{c:+.3f} [{np.percentile(d, 2.5):+.3f},{np.percentile(d, 97.5):+.3f}]"


def both(act, mu, pol, TT, tag):
    N = TT + 1; all_ = np.arange(n); wa = W(soft(pol, N), act, mu); wn = W(soft(np.full(n, TT), N), act, mu); un = np.zeros((n, N)); un[:, :TT] = 1 / TT; wu = W(un, act, mu); wl = W(mu, act, mu); s = []
    for nm, w in (("never", wn), ("uniform", wu), ("logged", wl)):
        s.append(f"{nm}: plain {fmt([plain(wa, i) - plain(w, i) for i in SETS], plain(wa, all_) - plain(w, all_))} strat {fmt([strat(wa, i) - strat(w, i) for i in SETS], strat(wa, all_) - strat(w, all_))}")
    print(f"  {tag}: asks {np.mean(pol != TT):.3f} | " + " | ".join(s))
    return wa, wu, wn


print("\n== Q3 stratified SNIPS (plan L54) against the pooled figures")
act, mu, rew, pol, info = table(12, labs[12], 40, 1.64); wa, wu, wn = both(act, mu, pol, 12, "12/40/1.64")
print("  uniform's pooled weight share by band", [round(float(wu[tb == b].sum() / wu.sum()), 3) for b in range(NB)], "true", shares.round(3).tolist(), "; uniform rows clipped", int(((np.full(n, 1 / 12) / np.clip(mu[np.arange(n), act], 1e-3, 1) > 20) & (act < 12)).sum()))
print("  argmax weight share by band", [round(float(wa[tb == b].sum() / wa.sum()), 3) for b in range(NB)])
raw = soft(pol, 13)[np.arange(n), act] / np.clip(mu[np.arange(n), act], 1e-3, 1); print("  argmax rows clipped at 20:", int((raw > 20).sum()), "of type-7 band-0 rows", int(((act == 7) & (tb == 0)).sum()))
for T_, mn, k in ((12, 20, 1.0), (12, 20, 1.64), (12, 60, 1.0), (12, 60, 1.64), (12, 80, 1.0), (12, 80, 1.64), (30, 20, 1.64), (30, 40, 1.64), (30, 60, 1.0)):
    a_, m_, r_, p_, _ = table(T_, labs[T_], mn, k); both(a_, m_, p_, T_, f"{T_}/{mn}/{k}")

print("\n== cells, primary, over all rows: type, n, mean-CONTINUE, LCB-CONTINUE")
for b in range(NB):
    base_ = gain[(tb == b) & (act == T)].mean(); out = []
    for t in range(T):
        ii = np.where((tb == b) & (act == t))[0]
        if len(ii) >= 50:
            m, s = se_mean(gain[ii], g[ii]); out.append((t, len(ii), round(float(m - base_), 3), round(float(m - 1.64 * s - base_), 3)))
    print(f"  band {b}: continue {base_:+.3f} {out}")
print("  held-out reward in band 0 by type", {t: round(float(rew[tb == 0, t].mean()), 3) for t in range(T)})
a0, m0_, r0, p0, i0 = table(12, labs[12], 40, 1.64, gate=False); print("  no gate: same policy as gate?", bool((p0 == pol).all()), "; band-1 reward values for type 3, no gate", sorted(set(np.round(r0[tb == 1, 3], 3).tolist()))[:5], "gated", sorted(set(np.round(rew[tb == 1, 3], 3).tolist()))[:5])
v = rew.var(1); print("  within-row reward variance share by band (uniform start)", [round(float(v[tb == b].sum() / v.sum()), 3) for b in range(NB)])
vq = rew[:, :T].var(1); print("  variance among question types only, share by band", [round(float(vq[tb == b].sum() / vq.sum()), 3) for b in range(NB)], "; rows in bands 1-3 where every question pays the same", round(float(np.mean(rew[tb > 0][:, :T].std(1) < 1e-9)), 3))
print("  logged question minus continue by band, and what the table pays any question there:")
for b in range(NB):
    m = tb == b; base_ = gain[m & ~isq].mean(); x = gain - base_; u = np.where(m & isq)[0]; dd = np.unique(g[u]); ids = {d: u[g[u] == d] for d in dd}; bs = [x[np.concatenate([ids[d] for d in np.random.default_rng(s).choice(dd, len(dd))])].mean() for s in range(400)]
    print(f"    band {b}: {x[u].mean():+.3f} [{np.percentile(bs, 2.5):+.3f},{np.percentile(bs, 97.5):+.3f}], commonest question type paid {float(np.median(rew[m, 3])):+.3f} nats")
fm = np.zeros((n, T))
for tr, te in GroupKFold(5, shuffle=True, random_state=2).split(gain, groups=g):
    for b in range(NB):
        trb = tr[tb[tr] == b]; teb = te[tb[te] == b]
        for t in range(T):
            ii = trb[act[trb] == t]
            if len(ii) >= 40:
                m, s = se_mean(gain[ii], g[ii]); fm[teb, t] = m - 1.64 * s
print("  L15 claim, rows paying if asks are measured against 0, band-only table:", round(float((fm.max(1) > 0).mean()), 3), "(plan 61%, computed on the removed cell)")

print("\n== Q2 placebo under the plan's band-only cell (reply before the question, minus CONTINUE-row lag in the same band)")
lag = np.array([idx.get((int(g[i]), int(pos[i]) - 2), -1) for i in range(n)]); has = lag >= 0; L = np.full(n, np.nan); L[has] = gain[lag[has]]; Lr = L.copy()
for b in range(NB):
    m = (tb == b) & has; Lr[m] -= L[m & ~isq].mean()


def ci(x, m, reps=800):
    u = np.where(m)[0]; dd = np.unique(g[u]); ii = {d: u[g[u] == d] for d in dd}; bs = [x[np.concatenate([ii[d] for d in np.random.default_rng(s).choice(dd, len(dd))])].mean() for s in range(reps)]
    return f"{x[u].mean():+.3f} [{np.percentile(bs, 2.5):+.3f},{np.percentile(bs, 97.5):+.3f}] n={len(u)}"


print("  all questions:", ci(Lr, isq & has))
for b in range(NB):
    print(f"  band {b} all questions:", ci(Lr, isq & has & (tb == b)), "| type 7:", (ci(Lr, (act == 7) & has & (tb == b)) if ((act == 7) & has & (tb == b)).sum() >= 5 else "too few"))
print("  type 7, bands 0-1 (round 6's row):", ci(Lr, (act == 7) & has & (tb <= 1)))
print("  raw mean lag gain band 0: type 7", round(float(L[(act == 7) & has & (tb == 0)].mean()), 3), "other q", round(float(L[isq & (act != 7) & has & (tb == 0)].mean()), 3), "continue", round(float(L[~isq & has & (tb == 0)].mean()), 3))

print("\n== how much of the paying cell survives conditioning on remaining uncertainty (diagnostic only, not a reward feature)")
m0 = tb == 0; T7 = (act == 7) & m0; cuts = np.quantile(H0[m0], [1 / 3, 2 / 3]); hb = np.digitize(H0, cuts); said = np.array([len(r["D"].split()) for r in rows]); sc = np.quantile(said[m0], [1 / 3, 2 / 3]); sb = np.digitize(said, sc)
print("  type 7 band 0 rows by H(f0) tercile", sorted(Counter(hb[T7].tolist()).items()), "; gain by tercile: type 7", [round(float(gain[T7 & (hb == h)].mean()), 3) if (T7 & (hb == h)).any() else None for h in range(3)], "continue", [round(float(gain[m0 & ~isq & (hb == h)].mean()), 3) for h in range(3)], "other q", [round(float(gain[m0 & isq & (act != 7) & (hb == h)].mean()), 3) for h in range(3)])
for nm, ref in (("continue", m0 & ~isq), ("other questions", m0 & isq & (act != 7))):
    for tag, st in (("H(f0)", hb), ("H(f0) x words said", hb * 3 + sb)):
        dv = gain.copy(); keep = np.zeros(n, bool)
        for c in np.unique(st[m0]):
            q = m0 & (st == c)
            if (q & ref).sum() >= 5 and (q & T7).any():
                dv[q] -= gain[q & ref].mean(); keep |= q & T7
        print(f"  type 7 minus {nm}, same {tag}:", ci(dv, keep))
print("  unadjusted type 7 minus continue, band 0:", round(float(gain[T7].mean() - gain[m0 & ~isq].mean()), 3))

print("\n== Step 6 uses 60% for the table, the pilot used 80%")
rt = []
for rep in range(4):
    F2 = list(GroupKFold(5, shuffle=True, random_state=rep).split(gain, groups=g))
    for f, (tr, te) in enumerate(F2):
        tr2, te2 = F2[(f + 1) % 5]; train = np.setdiff1d(tr, te2); n7 = int(((act[train] == 7) & (tb[train] == 0)).sum()); rl = band_reliability(train, act, T, 0); rt.append((n7, int(((act[te] == 7) & (tb[te] == 0)).sum()), rl[0] >= .5 and rl[1] >= .2))
A = np.array(rt, float); print("  20 draws: type-7 training rows min/median/max", int(A[:, 0].min()), int(np.median(A[:, 0])), int(A[:, 0].max()), "; supported at 40:", int((A[:, 0] >= 40).sum()), "; supported at 60:", int((A[:, 0] >= 60).sum()), "; band 0 gate passes:", int(A[:, 2].sum()), "; both at 40:", int(((A[:, 0] >= 40) & (A[:, 2] > 0)).sum()), "; paying-cell rows in one audit fold min/median/max", int(A[:, 1].min()), int(np.median(A[:, 1])), int(A[:, 1].max()))
sd = gain[T7].std(ddof=1); print("  SD of gain in the paying cell", round(float(sd), 3), "; 95% half-width of a one-fold audit at the median rows", round(float(1.96 * sd / np.sqrt(np.median(A[:, 1]))), 3), "vs the +0.238 table value")

print("\n== wording gate with an interval")
ii = np.where(labs[12] == 7)[0]; c = Z[ii].mean(0); sim = Z[ii] @ c / (np.linalg.norm(Z[ii], axis=1) * np.linalg.norm(c) + 1e-9); rq = qi[ii]; b0 = tb[rq] == 0; cut = np.quantile(sim[b0], .75); hi = rq[b0 & (sim >= cut)]; lo = rq[b0 & (sim < cut)]; bs = []
for s in range(1000):
    gen = np.random.default_rng(s); dd = np.unique(g[np.r_[hi, lo]]); pick = gen.choice(dd, len(dd)); hh = np.concatenate([hi[g[hi] == d] for d in pick]); ll = np.concatenate([lo[g[lo] == d] for d in pick])
    if len(hh) and len(ll):
        bs.append(gain[hh].mean() - gain[ll].mean())
print(f"  near n={len(hi)} rest n={len(lo)} difference {gain[hi].mean() - gain[lo].mean():+.3f} [{np.percentile(bs, 2.5):+.3f},{np.percentile(bs, 97.5):+.3f}]; near wordings", [rows[i]["q"][:34] for i in hi[:5]])

print("\n== reply length on the plan's own cell")
ln = np.array([len(r["a"].split()) for r in rows]); Lb = np.digitize(ln, [3, 6, 12, 25]); un_ = gain.copy(); ad_ = gain.copy()
for b in range(NB):
    m = tb == b; un_[m] -= gain[m & ~isq].mean()
    for l_ in range(5):
        q = m & (Lb == l_)
        if q.any():
            ad_[q] -= gain[q & ~isq].mean() if (q & ~isq).any() else gain[q].mean()
print("  all questions minus continue: band only", ci(un_, isq), "; band x length", ci(ad_, isq))
print("  type 7 band 0: band only", ci(un_, T7), "; band x length", ci(ad_, T7), "; reply tokens type 7", round(float(ln[T7].mean()), 1), "continue", round(float(ln[m0 & ~isq].mean()), 1))

print("\n== feedback available for the paying cell (hypothesis table: 'without becoming colder')")
E = json.load(open(esconv)); fb_ = {}
for di, e in enumerate(E):
    turns = []
    for t_ in e["dialog"]:
        a_ = t_.get("annotation", {})
        if turns and turns[-1]["s"] == t_["speaker"]:
            if a_.get("feedback"):
                turns[-1]["fb"] = a_["feedback"]
        else:
            turns.append(dict(s=t_["speaker"], fb=a_.get("feedback")))
    for i in range(1, len(turns) - 1):
        if turns[i]["s"] == "supporter":
            f1 = next((x["fb"] for x in turns[i + 1:i + 4] if x["s"] == "seeker" and x["fb"]), None); f0 = next((x["fb"] for x in reversed(turns[:i]) if x["s"] == "seeker" and x["fb"]), None); fb_[(di, i)] = (int(f1) if f1 else None, int(f0) if f0 else None)
pr = [fb_.get((int(g[i]), int(pos[i])), (None, None)) for i in range(n)]; F1 = np.array([np.nan if p[0] is None else p[0] for p in pr]); F0 = np.array([np.nan if p[1] is None else p[1] for p in pr])
for nm, m in (("type 7 band 0", T7), ("other q band 0", m0 & isq & (act != 7)), ("continue band 0", m0 & ~isq), ("all question rows", isq)):
    print(f"  {nm}: rows {m.sum()}; with later rating {np.sum(m & ~np.isnan(F1))}; with change score {np.sum(m & ~np.isnan(F1) & ~np.isnan(F0))}; mean later rating {np.nanmean(F1[m]):.2f}")
