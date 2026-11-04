"""Screen generated belief worlds: exact adaptive vs best fixed two-question value, per world (no LLM).

Usage: belief_screen.py OUT.json N SEED [CONSTS_JSON [OPENING_JSON]]
CONSTS_JSON overrides fields of belief_world.Consts (sensitivity runs). Development seeds tune structure; the pre-fixed
gates are evaluated once, on fresh seeds, after the design is frozen (docs/BELIEF_REBUILD.md)."""
import json
import sys
import time
from dataclasses import asdict, replace
from multiprocessing import Pool

import numpy as np

from pals import belief_world as W


def run(args):
    seed, over, odist = args
    rng = np.random.default_rng(seed); c = replace(W.Consts(), **over)
    op = W.sample_opening(rng, c, replace(W.OpeningDist(), **odist)); w = W.World(op, c); r = w.plan2(); keys = [q.key for q in w.questions]
    q1 = max(r["Q1"], key=r["Q1"].get)
    return {"seed": seed, "opening": asdict(op), "states": w.NS, "H0": r["H0"], "adaptive": r["adaptive"], "fixed": r["fixed"],
            "greedy": r["greedy"], "gap": 1 - r["fixed"] / r["adaptive"], "first": keys[q1],
            "Q1": {keys[q]: v for q, v in r["Q1"].items()}, "eig1": {keys[q]: v for q, v in r["eig1"].items()}}


if __name__ == "__main__":
    out, n, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); over = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}; odist = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
    t = time.time()
    with Pool(8) as pool:
        rows = pool.map(run, [(seed * 100000 + i, over, odist) for i in range(n)], chunksize=1)
    g = np.array([x["gap"] for x in rows])
    print(f"{n} worlds in {time.time() - t:.0f}s; gap mean {g.mean():.1%}, median {np.median(g):.1%}, share >= 15%: {(g >= 0.15).mean():.1%}; "
          f"greedy share of optimal {np.mean([x['greedy'] / x['adaptive'] for x in rows]):.1%}")
    json.dump({"consts": over, "opening_dist": odist, "rows": rows}, open(out, "w"))
