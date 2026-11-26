"""Calibrate the written worlds to real posts (REBUILD 22.16): one exponent per question-strength tier for the answer
tables and one temperature for the priors, fitted by maximum likelihood on the truth labels of TRAINING worlds
(clear labels: confidence >= 2) and checked on the development worlds' labels, which take no part in the fit.

  tables: L_q(a | h) ** t_tier(q), rows renormalised      prior: p(h) ** a, renormalised
Compared on held-out answers: stored tables (t = 1), the global exponent of 22.14 (0.65), and the per-tier exponents.
Writes OUT/truth/calib.json.   PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_calib.py --out data/belief/private/v71/local
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402
import policy_wm_refit as RF  # noqa: E402

GRID = [round(0.10 + 0.05 * i, 2) for i in range(39)]          # 0.10 .. 2.00
TIERS = ("decisive", "branch", "moderate", "weak")


def answers(S, W):
    """One row per settled answer: (world index, tier, the labelled hypothesis's row, the answer given)."""
    out = []
    for i, (post, h, ans, c) in enumerate(S):
        r = W[post]
        for q, v in ans.items():
            if q < len(r["lik"]) and v < len(r["lik"][q][0]):
                out.append((i, r["questions"][q]["tags"][1], np.array(r["lik"][q][h], float), v))
    return out


def ll(rows, t):
    return np.array([np.log2((x ** t)[v] / (x ** t).sum()) for _, _, x, v in rows])


def fit(rows, n_worlds, seed=0):
    if not rows:
        return None
    M = np.stack([ll(rows, t) for t in GRID], 1); w = np.array([r[0] for r in rows]); best = GRID[int(np.argmax(M.sum(0)))]; rng = np.random.default_rng(seed); bs = []
    for _ in range(2000):
        pick = rng.integers(0, n_worlds, n_worlds); cnt = np.bincount(pick, minlength=n_worlds)[w]; bs.append(GRID[int(np.argmax((M * cnt[:, None]).sum(0)))])
    return {"exponent": best, "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "answers": len(rows)}


def prior_rows(S, W):
    return [(np.array([x["prior"] for x in W[post]["hypotheses"]], float), h) for post, h, ans, c in S]


def prior_ll(P, a):
    return np.array([np.log2((p ** a)[h] / (p ** a).sum()) for p, h in P])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args(); d = Path(a.out) / "truth"
    train, dev = X.load_split("v71"); Wt = {r["post"]: r for r in train}; Wd = {r["post"]: r for r in dev}
    St = [x for x in RF.labels(d, Wt) if x[3] >= 2]; Sd = [x for x in RF.labels(d, Wd) if x[3] >= 2]; Sd_all = RF.labels(d, Wd); At, Ad, Ada = answers(St, Wt), answers(Sd, Wd), answers(Sd_all, Wd)
    res = {"train_worlds": len(St), "dev_worlds": len(Sd), "train_answers": len(At), "dev_answers": len(Ad), "tiers": {}}
    for k in TIERS:
        res["tiers"][k] = fit([r for r in At if r[1] == k], len(St)); print(k, res["tiers"][k], flush=True)
    res["global"] = fit([r for r in At if r[1] in TIERS], len(St)); print("global", res["global"])
    tt = {k: res["tiers"][k]["exponent"] for k in TIERS}

    def held(rows, f):
        v = np.concatenate([ll([r], f(r[1])) for r in rows if r[1] in TIERS]); return round(float(v.mean()), 4), v
    for name, rows in (("dev_clear", Ad), ("dev_all", Ada)):
        o = {}; base = None
        for lab, f in (("stored", lambda k: 1.0), ("global", lambda k: res["global"]["exponent"]), ("per_tier", lambda k: tt[k])):
            m, v = held(rows, f); o[lab] = m; base = v if lab == "stored" else base
            if lab != "stored":
                rng = np.random.default_rng(1); dlt = v - base; b = dlt[rng.integers(0, len(dlt), (4000, len(dlt)))].mean(1); o[lab + "_minus_stored"] = [round(float(dlt.mean()), 4), round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]
        mg, vg = held(rows, lambda k: res["global"]["exponent"]); mp, vp = held(rows, lambda k: tt[k]); dlt = vp - vg; b = dlt[np.random.default_rng(2).integers(0, len(dlt), (4000, len(dlt)))].mean(1)
        o["per_tier_minus_global"] = [round(float(dlt.mean()), 4), round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]; o["answers"] = len(vg); res["held_out_bits_per_answer_" + name] = o; print(name, o, flush=True)
    Pt, Pd = prior_rows(St, Wt), prior_rows(Sd, Wd); PG = [round(0.0 + 0.1 * i, 1) for i in range(41)]; M = np.stack([prior_ll(Pt, x) for x in PG], 1); best = PG[int(np.argmax(M.sum(0)))]; rng = np.random.default_rng(3)
    bs = [PG[int(np.argmax(M[rng.integers(0, len(Pt), len(Pt))].sum(0)))] for _ in range(2000)]
    res["prior"] = {"temperature": best, "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "train_bits": {str(x): round(float(M[:, j].mean()), 4) for j, x in enumerate(PG) if x in (0.0, 0.5, 1.0, 1.5, 2.0, best)},
                    "dev_bits": {str(x): round(float(prior_ll(Pd, x).mean()), 4) for x in sorted({0.0, 1.0, best})}}
    print("prior", res["prior"]); json.dump(res, open(d / "calib.json", "w"), indent=1)


if __name__ == "__main__":
    main()
