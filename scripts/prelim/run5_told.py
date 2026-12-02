"""REBUILD 22.34 (xxxvii to xxxix): the instructed untrained model against the trained policies, from stored rows.

  PYTHONPATH=src python scripts/prelim/run5_told.py ROWS.json OUT.json

ROWS.json is a rows file of policy_wm_told.py (told2_rows.json, told_restrict_rows.json, or the 32B model's). The trained
7B policies are read from run5/exp/<arm>/ (rows of the development worlds), paired by post. Intervals: bootstrap over
worlds, 10,000 draws.
"""
import json
import sys
from pathlib import Path

import numpy as np

E = Path("data/belief/private/v71/run5/exp")


def arm(name):
    p = E / name / "result.json"; rows = json.load(open(p))["rows"] if p.exists() else json.load(open(E / name / "rows_dev.part.json"))
    return {x["post"]: x["J"] for x in rows}


def main():
    rows = json.load(open(sys.argv[1])); posts = [x["post"] for x in rows]; rng = np.random.default_rng(0); idx = rng.integers(0, len(rows), (10000, len(rows)))
    ci = lambda v: [round(float(v.mean()), 3)] + np.percentile(v[idx].mean(1), [2.5, 97.5]).round(3).tolist()  # noqa: E731
    col = lambda k: np.array([x[k] for x in rows], float); tn, tp = col("J_told_notes"), col("J_told_plain"); out = {"worlds": len(rows)}  # noqa: E731
    for k, v in (("told_notes", tn), ("told_plain", tp)):
        out[k] = {"J": ci(v), "questions": round(float(col("n_" + k).mean()), 2)}
        for extra in ("calls_", "matched_", "unread_"):
            if extra + k in rows[0]:
                out[k][extra.rstrip("_")] = int(col(extra + k).sum())
    for name, base, lab in (("soft_d_anchor_hintS", tn, "trained with notes seed 0 minus told with notes"), ("soft_d_anchor_hintS_s1", tn, "trained with notes seed 1 minus told with notes"),
                            ("soft_d_anchor_hintS_s2", tn, "trained with notes seed 2 minus told with notes"), ("soft_d_anchor", tp, "trained without notes (run-4 recipe, seed 0) minus told without values")):
        T = arm(name); v = np.array([T[p] for p in posts], float); out[lab] = ci(v - base); out[name + " J on these worlds"] = round(float(v.mean()), 3)
    out["told with notes minus told without"] = ci(tn - tp)
    json.dump(out, open(sys.argv[2], "w"), indent=1); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
