"""How much do the exact scores rely on the written priors being right? (sensitivity analysis; no model is trained.)

For each development world the prior over hypotheses is replaced by a perturbed one and everything is recomputed
exactly under it (information is measured from the perturbed prior): the best policy for the perturbed prior
("aware"), the best policy planned for the written prior but scored under the perturbed one ("naive": what a perfect
learner of the written worlds would earn if the truth were the perturbed prior), and the trained model's saved path.
Perturbations: uniform; tempered p^0.5 and p^2; log-normal noise on the prior (sd 0.5, 1.0; 4 draws each, averaged).
Writes OUT/prior.json.

  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_prior.py --out data/belief/private/v71/local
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


def with_prior(rec, p):
    r = copy.copy(rec); r["hypotheses"] = [dict(h, prior=float(x)) for h, x in zip(rec["hypotheses"], p / p.sum())]; return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=None); a = ap.parse_args()
    out = Path(a.out); _, dev = X.load_split("v71"); dev = dev[:a.limit] if a.limit else dev; states = {}
    for x in open(out / "states.jsonl"):
        s = json.loads(x)
        if s["group"] == "dev":
            states[(s["post"], tuple(map(tuple, s["hist"])))] = s
    rng = np.random.default_rng(0)
    kinds = {"written": lambda p: [p], "uniform": lambda p: [np.ones_like(p)], "flatter (p^0.5)": lambda p: [p ** 0.5], "sharper (p^2)": lambda p: [p ** 2],
             "noise sd 0.5": lambda p: [p * np.exp(rng.normal(0, 0.5, len(p))) for _ in range(4)], "noise sd 1.0": lambda p: [p * np.exp(rng.normal(0, 1.0, len(p))) for _ in range(4)]}
    rows = {k: [] for k in kinds}
    for i, rec in enumerate(dev):
        e0 = DP.Echo(rec, 0.0, "type"); l0 = e0.lookahead(); q0 = l0(())
        for k, f in kinds.items():
            v = []
            for p in f(e0.p.copy()):
                e = DP.Echo(with_prior(rec, p), 0.0, "type"); la = e.lookahead()
                tv = float(0.5 * np.abs(e.p - e0.p).sum())
                v.append([e.run(la)[0], e.run(l0)[0], DP.model_path(e, e0, states, rec["post"])[0], float(la(()) == q0), tv])
            rows[k].append(np.mean(v, 0).tolist())
        print(i, rec["post"], {k: [round(x, 3) for x in rows[k][-1][:3]] for k in ("written", "uniform", "noise sd 1.0")}, flush=True)
    res = {"n": len(dev)}
    for k, v in rows.items():
        v = np.array(v); res[k] = {"best": DP.ci(v[:, 0]), "planned_for_written": DP.ci(v[:, 1]), "loss_from_wrong_prior": DP.ci(v[:, 0] - v[:, 1]), "model": DP.ci(v[:, 2]),
                                   "model_share_of_best": round(float(v[:, 2].mean() / v[:, 0].mean()), 3), "same_best_first_question": round(float(v[:, 3].mean()), 3),
                                   "prior_distance_tv": round(float(v[:, 4].mean()), 3)}
        print(k, json.dumps(res[k]), flush=True)
    json.dump(res, open(out / "prior.json", "w"), indent=1); print("PRIOR DONE", flush=True)


if __name__ == "__main__":
    main()
