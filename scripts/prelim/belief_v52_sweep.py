"""v5.2 development sweep: how far behind adapting can the best fixed pair fall, using settings our data cannot ground,
moved to the ends of their documented ranges (belief_sensitivity.RANGES)? Code only, no LLM. Training sentences and a
development seed only; the test split is never read.

Usage: PYTHONPATH=src belief_v52_sweep.py OPENINGS_JSON LLM_CHECK_JSON OUT_JSON N SEED
Per setting: mean gap 1 - J_fixed/J*, share of worlds with gap >= 10%, mean advantage in bits, the oracle's margin over
the best rule, the evidence share at turn 2 and the verdict share of the first question (the v5 gates' quantities).
"""
import json
import sys
import time
from dataclasses import replace
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from belief_gates import pool_sentences  # noqa: E402
from pals import belief_world5 as V  # noqa: E402

# one setting at a time at the range end that favours adapting (v4 sensitivity, docs/BELIEF_REBUILD.md 14.8), then together
SINGLE = {"why_absent": {"why_absent": 0.3}, "beta_hi": {"beta_levels": (0.75, 0.95)}, "p_everywhere": {"p_everywhere": 0.15},
          "overgeneralise": {"overgeneralise": 0.2}, "rho_lo": {"rho_prior": (0.65, 0.25, 0.10)},
          "locus_hi": {"in_locus": (0.01, 0.09, 0.90), "out_locus": (0.80, 0.17, 0.03)}}
SPECS = [("central", {})] + list(SINGLE.items()) + [
    ("all", {k: v for o in SINGLE.values() for k, v in o.items()}),
    ("no_rho", {k: v for n, o in SINGLE.items() if n != "rho_lo" for k, v in o.items()})]


def stats(args):
    seed, b, over = args
    rng = np.random.default_rng(seed); c = replace(V.Consts5(), **over); op = V.opening_from_sentence5(b, rng, c); w = V.World5(op, c)
    r = w.plan2(); ru = V.rule_values(w, r); q1 = max(r["Q1"], key=r["Q1"].get)
    return {"adaptive": r["adaptive"], "fixed": r["fixed"], "greedy": r["greedy"], "best_rule": ru["best_rule"],
            "ev_share": V.evidence_share(w, r), "vshare": V.verdict_share(w, q1), "first": V.keys(w)[q1]}


if __name__ == "__main__":
    op_path, chk_path, out, n, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    sents = [b for b in pool_sentences(op_path, chk_path, "train") if b["scope"] != "online"]
    rng = np.random.default_rng(seed); picks = [sents[i] for i in rng.integers(len(sents), size=n)]
    rep = {}
    for name, over in SPECS:
        t = time.time()
        with Pool(4) as pool:
            rows = pool.map(stats, [(seed * 100000 + i, b, over) for i, b in enumerate(picks)], chunksize=1)
        A = np.array([x["adaptive"] for x in rows]); F = np.array([x["fixed"] for x in rows]); BR = np.array([x["best_rule"] for x in rows])
        G = np.array([x["greedy"] for x in rows]); gap = 1 - F / A
        rep[name] = {"over": {k: list(v) if isinstance(v, tuple) else v for k, v in over.items()}, "n": n,
                     "mean_gap": float(gap.mean()), "share_gap_ge_10": float((gap >= 0.10).mean()), "adv_bits": float((A - F).mean()),
                     "J_star": float(A.mean()), "greedy_share": float((G / A).mean()), "over_rule": float(((A - BR) / A).mean()),
                     "evidence": float(np.mean([x["ev_share"] for x in rows])), "verdict": float(np.nanmean([x["vshare"] for x in rows])),
                     "first": dict(zip(*map(lambda z: z.tolist(), np.unique([x["first"].split("_")[0] for x in rows], return_counts=True))))}
        json.dump(rep, open(out, "w"), indent=1)
        s = rep[name]
        print(f"{name:15s} gap {s['mean_gap']:.1%} (>=10%: {s['share_gap_ge_10']:.0%}) adv {s['adv_bits']:.3f} bits  J* {s['J_star']:.3f}  "
              f"over rule {s['over_rule']:.1%}  evidence {s['evidence']:.0%}  verdict {s['verdict']:.0%}  {time.time() - t:.0f}s", flush=True)
