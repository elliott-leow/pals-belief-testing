"""Linear probes on the frozen models' hidden states (docs/BELIEF_REBUILD.md 22.11): how much of a question's exact
value at the first turn can be read from the model, as the number of training worlds grows. Ridge regression from the
state after a question's last token (centred per world) to the question's value (centred per world); the penalty is
chosen by cross-validation over training worlds only. Scored on the 95 development worlds. No model is trained.

  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_probe.py --run <RUN_DIR> --out data/belief/private/v71/local
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402

from pals import belief_rl7 as R7  # noqa: E402

NS = (25, 50, 100, 150, 200, 250, 293)
ALPHAS = (1e2, 1e3, 1e4, 1e5)


def sp(a, b):
    ra, rb = (np.argsort(np.argsort(v)).astype(float) for v in (a, b)); return float(np.corrcoef(ra, rb)[0, 1]) if np.std(ra) and np.std(rb) else np.nan


def ci(x, n=5000, seed=0):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; rng = np.random.default_rng(seed); b = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [round(float(x.mean()), 3), round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)]


def load(recs, d, key):
    W = []
    for r in recs:
        z = np.load(d / f"{r['post']}.npz"); menu = list(z["menu"]); keep = [i for i, q in enumerate(menu) if q != R7.STOP]; qs = [menu[i] for i in keep]
        F = z[key][keep].astype(np.float32) if key in ("base", "trained") else None
        qv = np.array(R7.root_q(r)[0])[qs]; r1 = np.array(r["r1"], float)[qs]
        W.append({"F": F, "Q": qv, "r1": r1, "tier": [r["questions"][q]["tags"][1] for q in qs], "type": [r["questions"][q]["tags"][0] for q in qs],
                  "lpb": z["lp_base"][keep], "lpt": z["lp_trained"][keep], "nt": z["ntok"][keep], "post": r["post"]})
    return W


def ridge_fit(Xs, ys, alpha):
    """Dual ridge (samples x samples) is cheaper than 4096 x 4096 only for few samples; use the primal with a Gram."""
    G = Xs.T @ Xs; G[np.diag_indices_from(G)] += alpha; return np.linalg.solve(G, Xs.T @ ys)


def design(W, mu=None, sd=None):
    Xc = np.concatenate([w["F"] - w["F"].mean(0) for w in W]); y = np.concatenate([w["Q"] - w["Q"].mean() for w in W])
    if mu is None:
        mu, sd = Xc.mean(0), Xc.std(0) + 1e-6
    return (Xc - mu) / sd, y, mu, sd


def score(W, pred):
    o = {k: [] for k in ("rho", "rho_branch", "rho_moderate", "rho_within_type", "first_then_stop", "regret", "best", "top3_has_best")}
    i = 0
    for w in W:
        n = len(w["Q"]); p = pred[i:i + n]; i += n; o["rho"].append(sp(p, w["Q"])); b = int(np.argmax(p))
        o["first_then_stop"].append(w["r1"][b] - R7.LAM); o["regret"].append(w["Q"].max() - w["Q"][b]); o["best"].append(float(w["Q"][b] >= w["Q"].max() - 1e-9))
        o["top3_has_best"].append(float(int(np.argmax(w["Q"])) in np.argsort(-p)[:3]))
        for t in ("branch", "moderate"):
            m = np.array([x == t for x in w["tier"]]); o[f"rho_{t}"].append(sp(p[m], w["Q"][m]) if m.sum() > 2 else np.nan)
        wt = [sp(p[m], w["Q"][m]) for ty in set(w["type"]) for m in [np.array([x == ty for x in w["type"]])] if m.sum() > 2]
        o["rho_within_type"].append(np.nanmean(wt) if wt else np.nan)
    return {k: ci(v) for k, v in o.items()}


def probe(tr, dev, alpha=None, rng=None):
    Xt, yt, mu, sd = design(tr)
    if alpha is None:                                # penalty by 4-fold cross-validation over training worlds
        idx = np.arange(len(tr)); (rng or np.random.default_rng(0)).shuffle(idx); folds = np.array_split(idx, 4); best = None
        for al in ALPHAS:
            r = []
            for f in folds:
                a = [tr[i] for i in idx if i not in set(f)]; b = [tr[i] for i in f]; Xa, ya, m2, s2 = design(a); Xb, _, _, _ = design(b, m2, s2)
                pb = Xb @ ridge_fit(Xa, ya, al); k = 0
                for w in b:
                    r.append(sp(pb[k:k + len(w["Q"])], w["Q"])); k += len(w["Q"])
            if best is None or np.nanmean(r) > best[0]:
                best = (float(np.nanmean(r)), al)
        alpha = best[1]
    w = ridge_fit(Xt, yt, alpha); Xd, _, _, _ = design(dev, mu, sd); return Xd @ w, alpha


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--feats", default="feats", help="folder of states under OUT (feats_belief, feats_hyps: base model with more shown)"); a = ap.parse_args()
    out = Path(a.out); d = out / a.feats; train, dev = X.load_split("v71"); X.ensure_root(train + dev, Path(a.run) / "root_q.json"); o = {}
    D0 = load(dev, d, "none"); cat = lambda W, f: np.concatenate([f(w) for w in W])  # noqa: E731
    o["reference"] = {"base_score": score(D0, cat(D0, lambda w: w["lpb"])), "trained_scored_choice": score(D0, cat(D0, lambda w: w["lpt"])),
                      "trained_choice_d": score(D0, cat(D0, lambda w: (w["lpt"] - w["lpb"]) * w["nt"])),
                      "best_possible_first_then_stop": round(float(np.mean([w["r1"].max() - R7.LAM for w in D0])), 3)}
    T0 = load(train, d, "none"); by = {}
    for w in T0:
        for t, q in zip(w["type"], w["Q"] - w["Q"].mean()):
            by.setdefault(t, []).append(q)
    tm = {t: float(np.mean(v)) for t, v in by.items()}; o["reference"]["type_mean_only"] = score(D0, cat(D0, lambda w: np.array([tm.get(t, 0.0) for t in w["type"]])))
    print(json.dumps(o, indent=1), flush=True)
    for key in (("base", "trained") if a.feats == "feats" else ("base",)):
        T, D = load(train, d, key), load(dev, d, key); rng = np.random.default_rng(1); curve = {}
        pred, alpha = probe(T, D, rng=rng); o[f"probe_{key}_all"] = {"alpha": alpha, **score(D, pred)}; print(key, "all", json.dumps(o[f"probe_{key}_all"]), flush=True)
        for n in NS[:-1]:
            rows = []
            for rep in range(4):
                sub = [T[i] for i in rng.choice(len(T), n, replace=False)]; p, _ = probe(sub, D, alpha=alpha * n / len(T)); s = score(D, p); rows.append({k: v[0] for k, v in s.items()})
            curve[n] = {k: round(float(np.mean([r[k] for r in rows])), 3) for k in rows[0]}; print(key, n, json.dumps(curve[n]), flush=True)
        curve[len(T)] = {k: v[0] for k, v in o[f"probe_{key}_all"].items() if k != "alpha"}; o[f"curve_{key}"] = curve
    json.dump(o, open(out / ("probe.json" if a.feats == "feats" else f"probe_{a.feats}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
