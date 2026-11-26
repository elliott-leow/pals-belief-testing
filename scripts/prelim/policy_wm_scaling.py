"""Scaling of the frozen-state probe with the amount of training data (docs/BELIEF_REBUILD.md 22.12). No model is
trained; a ridge probe (as policy_wm_probe.py) reads each question's exact first-turn value from the model's state.

A. worlds: n training worlds (random subsets, REPS draws each), all 30 questions, scored on the 95 development worlds.
   Also the fit on the worlds it was trained on (the gap between the two is what more data closes).
B. questions per world: 293 worlds with k of their 30 questions; and a fixed budget of labelled questions split as
   (many worlds, few questions) or (few worlds, many questions).
C. in-domain worlds: for each subreddit, a probe trained without that subreddit's worlds against one trained on as many
   worlds that include them, scored on that subreddit's development worlds.
D. laws: value(n) = v_inf - b n^(-c) and value(n) = alpha + beta log2(n), fitted to the curve of A; bootstrap over
   development worlds for the intervals; extrapolation to more worlds, with both forms shown because they disagree.

  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_scaling.py --run <RUN_DIR> --out data/belief/private/v71/local
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402
import policy_wm_probe as P  # noqa: E402

from pals import belief_rl7 as R7  # noqa: E402

NS = (12, 25, 50, 100, 150, 200, 250, 293)
REPS = 8
KEYS = ("rho", "within_type", "value", "regret", "best", "top3")


def ridge(Xs, ys, alpha):
    if len(Xs) < Xs.shape[1]:                        # dual
        K = Xs @ Xs.T; K[np.diag_indices_from(K)] += alpha; return Xs.T @ np.linalg.solve(K, ys)
    return P.ridge_fit(Xs, ys, alpha)


def per_world(W, pred):
    o = {k: [] for k in KEYS}; i = 0
    for w in W:
        n = len(w["Q"]); p = pred[i:i + n]; i += n; b = int(np.argmax(p)); o["rho"].append(P.sp(p, w["Q"]))
        wt = [P.sp(p[m], w["Q"][m]) for ty in set(w["type"]) for m in [np.array([x == ty for x in w["type"]])] if m.sum() > 2]
        o["within_type"].append(np.nanmean(wt) if wt else np.nan); o["value"].append(w["r1"][b] - R7.LAM); o["regret"].append(w["Q"].max() - w["Q"][b])
        o["best"].append(float(w["Q"][b] >= w["Q"].max() - 1e-9)); o["top3"].append(float(int(np.argmax(w["Q"])) in np.argsort(-p)[:3]))
    return {k: np.array(v, float) for k, v in o.items()}


def fit(tr, dev, alpha, also_train=False):
    Xt, yt, mu, sd = P.design(tr); w = ridge(Xt, yt, alpha); Xd, _, _, _ = P.design(dev, mu, sd); d = per_world(dev, Xd @ w)
    return (d, per_world(tr, Xt @ w)) if also_train else d


def sub_q(w, idx):
    return {**w, "F": w["F"][idx], "Q": w["Q"][idx], "r1": w["r1"][idx], "tier": [w["tier"][i] for i in idx], "type": [w["type"][i] for i in idx]}


def laws(ns, V, rng, n_boot=2000, targets=(600, 1200, 2400, 5000)):
    """V[i_n, world] = mean over draws of each development world's value at ns[i_n]."""
    ns = np.array(ns, float)

    def one(v):
        A = np.stack([np.ones_like(ns), np.log2(ns)], 1); (al, be), *_ = np.linalg.lstsq(A, v, rcond=None); best = None
        for c in np.linspace(0.1, 2.0, 39):
            B = np.stack([np.ones_like(ns), -ns ** (-c)], 1); co, *_ = np.linalg.lstsq(B, v, rcond=None); e = float(((B @ co - v) ** 2).sum())
            if best is None or e < best[0]:
                best = (e, c, co)
        _, c, (vi, b) = best
        return [al, be, vi, b, c] + [al + be * np.log2(t) for t in targets] + [vi - b * t ** (-c) for t in targets]
    m = one(V.mean(1)); bs = np.array([one(V[:, rng.integers(0, V.shape[1], V.shape[1])].mean(1)) for _ in range(n_boot)])
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0); names = ["log_alpha", "log_beta_per_doubling", "pow_v_inf", "pow_b", "pow_c"] + [f"log_at_{t}" for t in targets] + [f"pow_at_{t}" for t in targets]
    return {k: [round(float(a), 3), round(float(b), 3), round(float(c), 3)] for k, a, b, c in zip(names, m, lo, hi)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    out = Path(a.out); d = out / "feats"; train, dev = X.load_split("v71"); X.ensure_root(train + dev, Path(a.run) / "root_q.json")
    al0 = {k: json.load(open(out / "probe.json"))[f"probe_{k}_all"]["alpha"] for k in ("base", "trained")}; res = {"alpha_all": al0, "ns": list(NS)}
    mean = lambda x: round(float(np.nanmean(x)), 3)  # noqa: E731
    for key in ("base", "trained"):
        T, D = P.load(train, d, key), P.load(dev, d, key); rng = np.random.default_rng(7); N = len(T); A = {}; Vn = []
        for n in NS:
            dd, tt = [], []
            for rep in range(1 if n == N else REPS):
                sub = [T[i] for i in rng.choice(N, n, replace=False)]; x, y = fit(sub, D, al0[key] * n / N, also_train=True); dd.append(x); tt.append(y)
            A[n] = {**{k: mean([x[k] for x in dd]) for k in KEYS}, **{f"train_{k}": mean([np.nanmean(x[k]) for x in tt]) for k in ("rho", "within_type", "regret")},
                    "value_sd_over_draws": round(float(np.std([x["value"].mean() for x in dd])), 3)}
            Vn.append(np.mean([x["value"] for x in dd], 0)); print(key, "worlds", n, json.dumps(A[n]), flush=True)
        res[f"A_worlds_{key}"] = A; res[f"D_laws_{key}"] = laws(NS[1:], np.array(Vn[1:]), np.random.default_rng(3)); print(key, "laws", json.dumps(res[f"D_laws_{key}"]), flush=True)
        res[f"best_possible_value_{key}"] = mean([w["r1"].max() - R7.LAM for w in D])
        B = {}
        for nw, k in ((N, 5), (N, 10), (N, 20), (N, 30), (98, 30), (147, 20), (195, 15)):
            dd = []
            for rep in range(4):
                sub = [sub_q(T[i], np.sort(rng.choice(len(T[i]["Q"]), min(k, len(T[i]["Q"])), replace=False))) for i in rng.choice(N, nw, replace=False)]
                dd.append(fit(sub, D, al0[key] * nw * k / (N * 30)))
            B[f"{nw}x{k}"] = {kk: mean([x[kk] for x in dd]) for kk in KEYS}; print(key, "worlds x questions", nw, k, json.dumps(B[f"{nw}x{k}"]), flush=True)
        res[f"B_questions_{key}"] = B
        if key == "base":
            subs = sorted({r["sub"] for r in dev}); st = np.array([r["sub"] for r in train]); sdv = np.array([r["sub"] for r in dev]); C = {}; diff = []
            for s in subs:
                Ds = [D[i] for i in np.where(sdv == s)[0]]; without = [T[i] for i in np.where(st != s)[0]]; rows = {"in": [], "out": []}
                rows["out"].append(fit(without, Ds, al0[key] * len(without) / N))
                for rep in range(4):
                    sub = [T[i] for i in rng.choice(N, len(without), replace=False)]; rows["in"].append(fit(sub, Ds, al0[key] * len(without) / N))
                vi = np.mean([x["value"] for x in rows["in"]], 0); vo = rows["out"][0]["value"]; diff += list(vi - vo)
                C[s] = {"dev_worlds": len(Ds), "train_worlds_of_sub": int((st == s).sum()), "value_with": mean(vi), "value_without": mean(vo),
                        "rho_with": mean([x["rho"] for x in rows["in"]]), "rho_without": mean(rows["out"][0]["rho"])}
                print("sub", s, json.dumps(C[s]), flush=True)
            C["all_value_with_minus_without"] = P.ci(diff); res["C_in_domain_base"] = C; print(json.dumps(C["all_value_with_minus_without"]), flush=True)
    json.dump(res, open(out / "scaling.json", "w"), indent=1); print("SCALING DONE", flush=True)


if __name__ == "__main__":
    main()
