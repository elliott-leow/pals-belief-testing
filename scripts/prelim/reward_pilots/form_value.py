"""Information per question from closed-form labels, computed exactly from counts. Prior P(y|D) from the frozen evaluator; channel P(a|y,q) from other authors, by community, with add-half smoothing. No LLM calls.
Two scorings of "not stated": silent, posterior = prior; outcome, it is one answer in the channel. Usage: form_value.py <S> <catalog> <ids.json> name=path ..."""
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quote_lib import load_posts

S_, cf, idf = sys.argv[1:4]; C_ = json.load(open(cf)); T = len(C_); Pa = dict(x.split("=") for x in sys.argv[4:]); St = {k: json.load(open(v)) for k, v in Pa.items()}; E = np.load(f"{S_}/cache/eval_state.npz"); s0_all, SS, yS_all = E["s0"], E["S"], E["yS"]; pos = {int(i): a for a, i in enumerate(SS)}
_, _, au_all, _ = load_posts(f"{S_}/data/rmhd"); ids = [int(i) for i in json.load(open(idf)) if all(str(i) in v for v in St.values())]; n = len(ids); rows = np.array([pos[i] for i in ids]); y = yS_all[rows]; s0 = s0_all[rows]; au = au_all[ids]; Cl = int(yS_all.max()) + 1; ns = np.array([len(c["o"]) for c in C_]); isq = np.array([c["kind"] != "control" for c in C_]); idx = np.where(isq)[0]; print("posts", n)
folds = list(GroupKFold(5, shuffle=True, random_state=0).split(np.arange(n), groups=au)); lsmv = lambda z: z - np.logaddexp.reduce(z, axis=-1, keepdims=True); ix = np.arange(n)
L = {k: np.array([[v[str(i)][str(j)] for j in range(T)] for i in ids]) for k, v in St.items()}
def channel(A, tr, yy, j, mode):
    K = ns[j] + 1; c = np.full((Cl, K), 0.5)
    for a, g in zip(A[tr, j], yy[tr]):
        c[g, a] += 1
    if mode == "silent":
        c = c[:, :-1]
    return np.log(c / c.sum(1, keepdims=True))
def score(A, mode, yy=None):
    """Returns measured gain (people x questions) on unseen authors and predicted CEIG for each person and question."""
    yy = y if yy is None else yy; G = np.zeros((n, T)); P = np.zeros((n, T))
    for tr, te in folds:
        for j in range(T):
            lc = channel(A, tr, yy, j, mode); K = lc.shape[1]; lp = s0[te]
            for a in range(K):
                m = A[te, j] == a
                if m.any():
                    q = lsmv(lp[m] + lc[:, a][None, :]); G[te[m], j] = q[np.arange(m.sum()), yy[te[m]]] - lp[m, yy[te[m]]]
            joint = lp[:, :, None] + lc[None, :, :]; pa = np.logaddexp.reduce(joint, axis=1, keepdims=True); pst = joint - pa; pr = (np.exp(joint) * (pst - lp[:, :, None])).sum((1, 2)); P[te, j] = pr
    return G, P
b = lambda f: (lambda u: f"[{np.percentile(u, 2.5):+.3f},{np.percentile(u, 97.5):+.3f}]")([f(np.random.default_rng(s_).integers(0, n, n)) for s_ in range(400)])
for mode in ("silent", "outcome"):
    print(f"\n=== not stated scored as: {mode}"); R = {k: score(a, mode) for k, a in L.items()}; qv = {k: R[k][0].mean(0)[isq] for k in R}
    for k, (G, P) in R.items():
        fx = np.zeros(n); ms = np.zeros(n); mq = np.zeros(n)
        for tr, te in folds:
            v = G[tr].mean(0).copy(); v[~isq] = -1e9; fx[te] = G[te, int(v.argmax())]; e = P[te].copy(); e[:, ~isq] = -1e9; ms[te] = G[te, e.argmax(1)]; tm = P[tr].mean(0).copy(); tm[~isq] = -1e9; mq[te] = G[te, int(tm.argmax())]
        perm = np.random.default_rng(3).permutation(n); Gn, _ = score(L[k], mode, y[perm]); pq = P.mean(0)[isq]; o = np.argsort(-qv[k])
        print(f"{k}: controls {G[:, ~isq].mean():+.4f}; shuffled-Y null, measured mean {Gn[:, isq].mean():+.4f}, best {Gn[:, isq].mean(0).max():+.4f}; random {G[:, isq].mean():+.4f}; best fixed {fx.mean():+.4f} {b(lambda i: fx[i].mean())}; by message {ms.mean():+.4f}, minus fixed {(ms - fx).mean():+.4f} {b(lambda i: (ms - fx)[i].mean())}; predicted-top minus fixed {(mq - fx).mean():+.4f}")
        print(f"   predicted vs measured per question: slope {np.polyfit(pq, qv[k], 1)[0]:.2f}, r {np.corrcoef(pq, qv[k])[0, 1]:.3f}, spearman {spearmanr(pq, qv[k]).statistic:+.3f}; mean predicted {pq.mean():+.4f}, measured {qv[k].mean():+.4f}; questions negative {np.mean(qv[k] < 0):.2f}; value vs stated rate r {np.corrcoef(qv[k], (L[k] != ns)[:, isq].mean(0))[0, 1]:+.2f}")
        print("   top:", [(C_[idx[j]]["q"][:30], round(float(qv[k][j]), 3)) for j in o[:6]])
        kinds = {}; [kinds.setdefault(C_[j]["kind"], []).append(G[:, j].mean()) for j in idx]; print("   by kind:", {a: round(float(np.mean(v)), 4) for a, v in kinds.items()}, "; evidence questions:", [(C_[j]["q"][:26], round(float(G[:, j].mean()), 3)) for j in idx if C_[j]["kind"] == "evidence"])
    names = list(R)
    for ii, x in enumerate(names):
        for z in names[ii + 1:]:
            jx, jz = idx[qv[x].argmax()], idx[qv[z].argmax()]; print(f"  {x},{z}: value r {np.corrcoef(qv[x], qv[z])[0, 1]:.3f} {b(lambda i: np.corrcoef(R[x][0][i][:, isq].mean(0), R[z][0][i][:, isq].mean(0))[0, 1])}; spearman {spearmanr(qv[x], qv[z]).statistic:.3f}; top of {x} on {z} ratio {R[z][0][:, jx].mean() / R[z][0][:, jz].mean():.3f}; tops {C_[jx]['q'][:26]} / {C_[jz]['q'][:26]}")
