"""v5.1 additions to the v5 gates, after the round-3 review (docs/BELIEF_REBUILD.md section 15.6). Code only.

Usage: belief_gates5_1.py OPENINGS_JSON LLM_CHECK_JSON OUT_JSON N SEED
- G5.1-structure: the structure check is redefined. The held-out world gives social media its own evidence ("active
  online but didn't reply"). The training-region stand-in treats social media like texting. The axis passes if relying
  on the stand-in costs at least 0.02 bits in at least 20% of histories.
- Reported, not gated:
  - H3 orders when nobody knows whether a record exists (the case in real episodes);
  - the share of test worlds whose (adaptive, fixed) values match a training world exactly ("seen decision problems").
"""
import json
import sys
from dataclasses import replace
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from belief_gates import pool_sentences  # noqa: E402
from pals import belief_world5 as V  # noqa: E402
from pals.belief_world import _f  # noqa: E402

LOSS = 0.02


def structure(args):
    seed, b = args
    rng = np.random.default_rng(seed); c = V.Consts5(); d = replace(V.Dist5(), **V.HELD_OUT5["structure"])
    op = V.opening_from_sentence5(b, rng, c, d); w1 = V.World5(op, c); w0 = V.World5(op, replace(c, online_active=c.reply_later))
    r1, r0 = w1.plan2(), w0.plan2()
    t1 = max(r0["Q1"], key=r0["Q1"].get); first = r1["Q1"][t1] < max(r1["Q1"].values()) - LOSS
    q1 = max(r1["Q1"], key=r1["Q1"].get); second = 0.0
    for a, pa in enumerate(r1["P1"][q1]):
        if (q1, a) in r1["E2"] and (q1, a) in r0["E2"]:
            e1, e0 = r1["E2"][(q1, a)], r0["E2"][(q1, a)]
            second += pa * ((e1[int(np.argmin(e0))] - e1.min()) / (pa * r1["M0"]) >= LOSS)
    return {"changed": 0.5 * first + 0.5 * second, "regret": r1["adaptive"] - r1["Q1"][t1]}


def h3_and_values(args):
    seed, b = args
    rng = np.random.default_rng(seed); c = V.Consts5(); op = V.opening_from_sentence5(b, rng, c); w = V.World5(op, c)
    K = V.keys(w); ix = {k: i for i, k in enumerate(K)}; J = w.J0; M = J.sum(); out = []
    ig = lambda key: float((-_f(J @ w.Zone) + _f((J[None] * w.questions[ix[key]].L) @ w.Zone).sum()) / M)  # noqa: E731
    for s in op.situations:
        if f"recordrecent_{s}" in ix:
            out.append((ig(f"recent_{s}") - ig(f"example_{s}"), ig(f"recordrecent_{s}") - ig(f"recent_{s}"), ig(f"record_{s}") - ig(f"count_{s}")))
    r = w.plan2()
    return {"h3": out, "key": (round(r["adaptive"], 6), round(r["fixed"], 6))}


if __name__ == "__main__":
    op_path, chk_path, out, n, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    test = [b for b in pool_sentences(op_path, chk_path, "test") if b["scope"] != "online"]
    train = [b for b in pool_sentences(op_path, chk_path, "train") if b["scope"] != "online"]
    rng = np.random.default_rng(seed)
    tp = [test[i] for i in rng.integers(len(test), size=n)]; trp = [train[i] for i in rng.integers(len(train), size=2 * n)]
    with Pool(8) as pool:
        st = pool.map(structure, [(seed * 100000 + i, b) for i, b in enumerate(tp[:max(60, n // 3)])], chunksize=1)
        te = pool.map(h3_and_values, [(seed * 100000 + 20000 + i, b) for i, b in enumerate(tp)], chunksize=1)
        tr = pool.map(h3_and_values, [(seed * 100000 + 40000 + i, b) for i, b in enumerate(trp)], chunksize=1)
    h3 = np.array([t for x in te for t in x["h3"]]); seen = {x["key"] for x in tr}
    rep = {"seed": seed, "n_test": n, "n_train_worlds": len(tr),
           "G5_1_structure": {"changed": float(np.mean([x["changed"] for x in st])), "regret_bits": float(np.mean([x["regret"] for x in st])),
                              "n": len(st), "pass": bool(np.mean([x["changed"] for x in st]) >= 0.20)},
           "H3_unconditional": {"n": len(h3), "example_lt_recent": float((h3[:, 0] > 1e-9).mean()), "recent_lt_recordrecent": float((h3[:, 1] > 1e-9).mean()),
                                "count_lt_recordcount": float((h3[:, 2] > 1e-9).mean()), "median_margins_bits": np.median(h3, 0).round(4).tolist()},
           "seen_decision_problems": float(np.mean([x["key"] in seen for x in te]))}
    json.dump(rep, open(out, "w"), indent=1); print(json.dumps(rep, indent=1))
