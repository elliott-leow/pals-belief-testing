"""How much do the exact scores rely on the stored sharpness of the answer tables? (sensitivity analysis.)
Each development world's tables are raised to an exponent t (rows renormalised) and everything is recomputed exactly:
the best policy for the flattened world, the best policy planned for the stored tables scored in the flattened world,
and the trained model's saved path (second run). t = 0.6 is the fit to real answers (policy_wm_truth_all.py).
Writes OUT/sharp.json.   PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_sharp.py --out data/belief/private/v71/local
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_dep as DP  # noqa: E402
import policy_wm_exp as X  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=None); ap.add_argument("--ts", type=float, nargs="+", default=None, help="exponents; with this the output is sharp_fit.json"); a = ap.parse_args()
    out = Path(a.out); _, dev = X.load_split("v71"); dev = dev[:a.limit] if a.limit else dev; states = {}
    for x in open(out / "states.jsonl"):
        s = json.loads(x)
        if s["group"] == "dev":
            states[(s["post"], tuple(map(tuple, s["hist"])))] = s
    ts = tuple(a.ts) if a.ts else (1.0, 0.8, 0.6, 0.4); rows = {t: [] for t in ts}
    for i, rec in enumerate(dev):
        e0 = DP.Echo(rec, 0.0, "type"); l0 = e0.lookahead(); q0 = l0(())
        for t in ts:
            r = copy.copy(rec); r["lik"] = [(lambda L: (L / L.sum(1, keepdims=True)).tolist())(np.array(L, float) ** t) for L in rec["lik"]]
            e = DP.Echo(r, 0.0, "type"); la = e.lookahead(); b = e.run(la); n = e.run(l0); m = DP.model_path(e, e0, states, rec["post"]); g = e.gains(e.p, [])[0]
            rows[t].append([b[0], n[0], m[0], b[2], m[2], float(la(()) == q0), float(g.max()), float((g > 0.3).sum())])
        print(i, {t: [round(x, 3) for x in rows[t][-1][:3]] for t in ts}, flush=True)
    res = {"n": len(dev)}
    for t in ts:
        v = np.array(rows[t]); res[str(t)] = {"best": DP.ci(v[:, 0]), "planned_for_stored": DP.ci(v[:, 1]), "model": DP.ci(v[:, 2]), "model_share_of_best": round(float(v[:, 2].mean() / v[:, 0].mean()), 3),
                                              "questions_best": round(float(v[:, 3].mean()), 2), "questions_model": round(float(v[:, 4].mean()), 2), "same_best_first_question": round(float(v[:, 5].mean()), 3),
                                              "best_first_gain_bits": round(float(v[:, 6].mean()), 3), "first_questions_worth_their_cost": round(float(v[:, 7].mean()), 1)}
        print(t, json.dumps(res[str(t)]), flush=True)
    json.dump(res, open(out / ("sharp_fit.json" if a.ts else "sharp.json"), "w"), indent=1); print("SHARP DONE", flush=True)


if __name__ == "__main__":
    main()
