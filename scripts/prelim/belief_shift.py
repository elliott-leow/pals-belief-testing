"""G-shift: does each held-out setting change the exact planner's choices? (no LLM)

For each opening, the planner is solved under the training constants and under the held-out ones. A history counts as
changed when the training-optimal question loses at least EPS bits under the held-out world. Histories are the opening
(weight 1/2) and each answer to the held-out planner's first question (weight 1/2 x its probability).
Usage: belief_shift.py OUT.json N SEED"""
import json
import sys
from dataclasses import replace
from multiprocessing import Pool

import numpy as np

from pals import belief_world as W

EPS = 0.005
TRAIN = W.OpeningDist(n_sits=(3, 4), p_four=0.5)


def one(args):
    seed, axis = args
    rng = np.random.default_rng(seed); c0 = W.Consts(); c1 = replace(c0, **W.HELD_OUT[axis])
    op = W.sample_opening(rng, c1 if axis == "structure" else c0, TRAIN)
    if axis == "text_cues":
        w_tmp = W.World(op, c1); st = w_tmp.sample_state(rng)
        cues = tuple(n for n, p in c1.cue_lik if rng.random() < p[w_tmp.rho[st]])
        op = replace(op, cues=cues)
        w0 = W.World(replace(op, cues=()), c0)              # the training planner cannot read new cues
    else:
        w0 = W.World(op, c0)
    w1 = W.World(op, c1); r0, r1 = w0.plan2(), w1.plan2()
    t1 = max(r0["Q1"], key=r0["Q1"].get); first_changed = r1["Q1"][t1] < max(r1["Q1"].values()) - EPS
    q1 = max(r1["Q1"], key=r1["Q1"].get); JA = w1.answer_joints([], q1); P = JA.sum(1) / JA.sum()
    second = 0.0; regret = r1["adaptive"] - r1["Q1"][t1]
    for a in range(len(P)):
        if (q1, a) not in r1["E2"] or (q1, a) not in r0["E2"]:
            continue
        e1, e0 = r1["E2"][(q1, a)], r0["E2"][(q1, a)]
        # E2 rows are expected posterior-entropy masses: lower is better; convert the loss to bits per unit probability
        loss = (e1[int(np.argmin(e0))] - e1.min()) / JA[a].sum()
        second += P[a] * (loss >= EPS)
    return {"seed": seed, "axis": axis, "cues": list(op.cues), "changed": 0.5 * first_changed + 0.5 * second, "first_regret_bits": regret}


if __name__ == "__main__":
    out, n, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); res = {}
    with Pool(8) as pool:
        for axis in W.HELD_OUT:
            rows = pool.map(one, [(seed * 100000 + i, axis) for i in range(n)], chunksize=1)
            ch = np.array([r["changed"] for r in rows]); res[axis] = {"changed_mean": float(ch.mean()), "regret_mean": float(np.mean([r["first_regret_bits"] for r in rows])), "rows": rows}
            print(f"{axis}: share of histories where the planner's choice changes {ch.mean():.1%}; mean first-question regret of the training choice {res[axis]['regret_mean']:.3f} bits", flush=True)
    json.dump(res, open(out, "w"))
