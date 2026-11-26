"""REBUILD 22.14.4: models trained on the stored tables and on the fitted tables, all valued at the fitted sharpness.
Each model's saved choices (`tree`, policy_wm_exp.eval_policy) are valued exactly in the development worlds with the
tables raised to T; no model is called. Usage:
  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_sharp_compare.py --t 0.65 --ref RETRAIN_result.json name=rows.json [name=rows.json ...]
--ref: the retrain's result.json (its rows hold J, J_type, J_star, J_ref at T and its own tree).
"""
import argparse
import ast
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_dep as DP  # noqa: E402
import policy_wm_exp as X  # noqa: E402

from pals import belief_rl7 as R7  # noqa: E402
from pals import belief_world7 as V7  # noqa: E402


def value(rec, tree, t):
    p = np.array([h["prior"] for h in rec["hypotheses"]], float); p = p / p.sum()
    sp = V7.StopPlanner(p, [(lambda L: L / L.sum(1, keepdims=True))(np.array(L, float) ** t) for L in rec["lik"]], R7.LAM, R7.CAP)
    T = {tuple(tuple(x) for x in ast.literal_eval(k)): v for k, v in tree.items()}
    return sp.run(lambda h: T[tuple((int(q), int(a)) for q, a in h)])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--t", type=float, default=0.65); ap.add_argument("--ref", required=True); ap.add_argument("arms", nargs="*"); ap.add_argument("--out", default=None); a = ap.parse_args()
    _, dev = X.load_split("v71"); W = {r["post"]: r for r in dev}; ref = json.load(open(a.ref)); ref = ref["rows"] if isinstance(ref, dict) else ref; R = {x["post"]: x for x in ref}; posts = [x["post"] for x in ref]
    J = {"retrain": np.array([R[p]["J"] for p in posts])}; n = {"retrain": float(np.mean([R[p]["n"] for p in posts]))}
    chk = [value(W[p], R[p]["tree"], a.t)[0] for p in posts[:5]]; assert np.allclose(chk, J["retrain"][:5], atol=1e-6), (chk, J["retrain"][:5])      # the re-valuation reproduces the run's own numbers
    for spec in a.arms:
        name, path = spec.split("="); rows = json.load(open(path)); rows = rows["rows"] if isinstance(rows, dict) else rows; Q = {x["post"]: x for x in rows}
        v = [value(W[p], Q[p]["tree"], a.t) for p in posts]; J[name] = np.array([x[0] for x in v]); n[name] = float(np.mean([x[2] for x in v]))
    base = {k: np.array([R[p][k] for p in posts]) for k in ("J_type", "J_star", "J_ref", "J_rule1") if k in ref[0]}; res = {"t": a.t, "worlds": len(posts)}
    for k, v in {**base, **J}.items():
        res[k] = DP.ci(v)
    for k in J:
        res[f"{k}_minus_type"] = DP.ci(J[k] - base["J_type"]); res[f"{k}_questions"] = round(n[k], 2); res[f"{k}_share_of_best"] = round(float(J[k].mean() / base["J_star"].mean()), 3)
        if k != "retrain":
            res[f"retrain_minus_{k}"] = DP.ci(J["retrain"] - J[k])
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
