"""Run 4, laptop analyses that need no model (docs/BELIEF_REBUILD.md 22.24; all exploratory, labelled post hoc there).

  prior   one temperature for each model's own prior (p^t, renormalised), picked on the 30 training worlds of its
          read-out as the t whose plan is worth most in B; then the plan's value in B on the development worlds, beside
          the raw prior (t = 1) of the fixed rule. Answer-table exponent stays 1.0.
  noise   how repeatable a read-out is: the replicates split in two halves (alternate replicates, so each half has
          both wordings and different answer orders); a plan made on one half valued on the other half, on its own
          half and in B; rank agreement of the two halves' question values.
  pairs   paired differences between named policies under each judge, from a policy_wm_judges.py output.

  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_run4_extra.py --out data/belief/private/v71/run4 \
      --readout 7B=<readout.json> ... [--judges <judges json> --pair "A|B" ...] [--trees NAME=<result.json> --trees-readout 7B]
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402
import policy_wm_roots as RT  # noqa: E402

from pals import belief_rl7 as R7  # noqa: E402
from pals import belief_world7 as V7  # noqa: E402

nrm = RT.nrm
TEMPS = (0.15, 0.25, 0.35, 0.5, 0.7, 1.0, 1.4)
sp = lambda p, L: V7.StopPlanner(np.asarray(p, float), [np.asarray(x, float) for x in L], R7.LAM, R7.CAP)  # noqa: E731


def ci(v, rng):
    v = np.asarray(v, float); b = rng.integers(0, len(v), (4000, len(v))); return [round(float(v.mean()), 3)] + np.percentile(v[b].mean(1), [2.5, 97.5]).round(3).tolist()


def from_tree(tree):
    t = {frozenset((int(q), int(x)) for q, x in re.findall(r"\((\d+), (\d+)\)", k)): v for k, v in tree.items()}
    return lambda h: t.get(frozenset(h))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--readout", action="append", default=[]); ap.add_argument("--judges", default=None)
    ap.add_argument("--pair", action="append", default=[]); ap.add_argument("--trees", action="append", default=[]); ap.add_argument("--trees-readout", default=None); ap.add_argument("--tag", default="run4_extra"); a = ap.parse_args()
    train, dev = X.load_split("v71"); cal = json.load(open(X.ROOT / "data/belief/v73_calib.json")); T2 = json.load(open(X.ROOT / "data/belief/private/v73/tables2.json")); rng = np.random.default_rng(0); res = {}
    fit = random.Random(26).sample(sorted(train, key=lambda r: r["post"]), 30); WB = {r["post"]: RT.tables(r, cal, T2, None, None)["B"] for r in dev + fit}
    for spec in a.readout:
        name, f = spec.split("=", 1); raw = X.load_raw(f); M = {r["post"]: X.WM(raw[r["post"]], 1.0) for r in dev + fit if r["post"] in raw}; fw = [r for r in fit if r["post"] in M]; dv = [r for r in dev if r["post"] in M]
        val = lambda rs, t: [WB[r["post"]].run(RT.greedy_with(sp(nrm(np.asarray(M[r["post"]][0], float) ** t), M[r["post"]][1])))[0] for r in rs]  # noqa: E731
        curve = {t: float(np.mean(val(fw, t))) for t in TEMPS}; best = max(curve, key=curve.get); raw_dev, cal_dev = np.array(val(dv, 1.0)), np.array(val(dv, best))
        res[f"prior|{name}"] = {"fit_worlds": len(fw), "curve_on_fit": {str(k): round(v, 3) for k, v in curve.items()}, "temperature": best, "dev_raw": ci(raw_dev, rng), "dev_calibrated": ci(cal_dev, rng), "dev_gain": ci(cal_dev - raw_dev, rng),
                                "H_raw": float(np.mean([V7.H(np.asarray(M[r["post"]][0], float)) for r in dv])), "H_cal": float(np.mean([V7.H(nrm(np.asarray(M[r["post"]][0], float) ** best)) for r in dv]))}
        print("prior", name, res[f"prior|{name}"], flush=True)
        rows = []; halves = {}
        for r in dv:
            w = raw[r["post"]]; hs = []
            for sel in (slice(0, None, 2), slice(1, None, 2)):
                p, Ls, _ = X.WM({"prior": w["prior"][sel], "lik": [L[sel] for L in w["lik"]]}, 1.0); hs.append(sp(p, Ls))
            A, Bh = hs; halves[r["post"]] = hs; ga, gb = A.gains(())[0], Bh.gains(())[0]; pa, pb = RT.greedy_with(A), RT.greedy_with(Bh); wb = WB[r["post"]]
            rows.append(((Bh.run(pa)[0] + A.run(pb)[0]) / 2, (A.run(pa)[0] + Bh.run(pb)[0]) / 2, (wb.run(pa)[0] + wb.run(pb)[0]) / 2, float(spearmanr(ga, gb)[0]), float(np.argmax(ga) == np.argmax(gb))))
        rows = np.array(rows); res[f"noise|{name}"] = {"plan_on_half_valued_on_other_half": ci(rows[:, 0], rng), "plan_on_half_valued_on_same_half": ci(rows[:, 1], rng), "plan_on_half_valued_in_B": ci(rows[:, 2], rng),
                                                       "rank_agreement_of_halves": ci(rows[:, 3], rng), "same_best_question": ci(rows[:, 4], rng), "worlds": len(rows)}
        print("noise", name, res[f"noise|{name}"], flush=True)
        if a.trees_readout == name:
            for ts in a.trees:
                tn, tf = ts.split("=", 1); d = json.load(open(tf)); tr = {x["post"]: x["tree"] for x in (d["rows"] if isinstance(d, dict) else d) if "tree" in x}
                v = np.array([[h.run(from_tree(tr[r["post"]]))[0] for h in halves[r["post"]]] for r in dv if r["post"] in tr]).mean(1)
                res[f"noise|{name}|policy {tn} valued on halves"] = ci(v, rng); print("policy on halves", tn, res[f"noise|{name}|policy {tn} valued on halves"], flush=True)
    if a.judges:
        val = json.load(open(a.judges))["values"]
        for pr in a.pair:
            x, y = pr.split("|")
            for j in val[x]:
                ps = [p for p in val[x][j] if p in val[y].get(j, {})]
                if ps:
                    res[f"pair|{x} - {y}|{j}"] = ci([val[x][j][p][0] - val[y][j][p][0] for p in ps], rng) + [len(ps)]; print(f"pair {x} - {y} | {j}", res[f"pair|{x} - {y}|{j}"], flush=True)
    json.dump(res, open(Path(a.out) / f"{a.tag}.json", "w"), indent=1); print("EXTRA DONE")


if __name__ == "__main__":
    main()
