"""Sensitivity of the adaptivity screen: each assumed constant at both ends of its range, one at a time (no LLM).

Usage: belief_sensitivity.py OUTDIR N SEED. Writes OUTDIR/sens_<name>.json and OUTDIR/sensitivity.json (summary).
The ranges here are the ones stated in docs/BELIEF_REBUILD.md; the central values are belief_world.Consts()."""
import json
import os
import sys
import time
from dataclasses import replace
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from belief_screen import run  # noqa: E402

TRAIN = {"n_sits": [3, 4], "p_four": 0.5}
RANGES = {
    "why_absent": (0.3, 0.8), "where_acc": (0.75, 0.92), "overgeneralise": (0.2, 0.6),
    "beta_levels": ([0.55, 0.8], [0.75, 0.95]), "bias_levels": ([0.15, 0.35], [0.35, 0.65]),
    "always_salience": (0.3, 0.9), "p_everywhere": (0.15, 0.45),
    "rho_prior": ([0.65, 0.25, 0.10], [0.35, 0.45, 0.20]), "dk_vague": (0.25, 0.55), "p_record": (0.3, 0.7),
    "locus": ({"in_locus": [0.05, 0.25, 0.70], "out_locus": [0.60, 0.30, 0.10]}, {"in_locus": [0.01, 0.09, 0.90], "out_locus": [0.80, 0.17, 0.03]}),
}

if __name__ == "__main__":
    out, n, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); os.makedirs(out, exist_ok=True)
    specs = [("central", {})]
    for k, (lo, hi) in RANGES.items():
        for tag, v in (("lo", lo), ("hi", hi)):
            specs.append((f"{k}_{tag}", v if k == "locus" else {k: v}))
    summary = {}
    for name, over in specs:
        t = time.time()
        with Pool(8) as pool:
            rows = pool.map(run, [(seed * 100000 + i, over, TRAIN) for i in range(n)], chunksize=1)
        g = np.array([x["gap"] for x in rows])
        summary[name] = {"over": over, "n": n, "share_ge_15": float((g >= 0.15).mean()), "mean_gap": float(g.mean()), "median_gap": float(np.median(g))}
        json.dump({"consts": over, "opening_dist": TRAIN, "rows": rows}, open(f"{out}/sens_{name}.json", "w"))
        json.dump(summary, open(f"{out}/sensitivity.json", "w"), indent=1)
        print(f"{name}: share >= 15% {summary[name]['share_ge_15']:.1%}, mean gap {g.mean():.1%} ({time.time() - t:.0f}s)", flush=True)
