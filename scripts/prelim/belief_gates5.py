"""Pre-registered v5 dataset gates (docs/BELIEF_REBUILD.md section 15.4). Code only, no LLM.

Usage: belief_gates5.py OPENINGS_JSON LLM_CHECK_JSON OUT_JSON SPLIT N SEED [axes-only]
SPLIT "test" is the gate run; "train" is a development check. A world type is (situations, contact, scope, strong
word, volunteered answer, cues); cluster counts use (sentence x world type).
"""
import json
import sys
from dataclasses import replace
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from belief_gates import pool_sentences  # noqa: E402
from pals import belief_world5 as V  # noqa: E402
from pals.belief_world52 import base_consts  # noqa: E402  (BELIEF_VERSION 5.1 or 5.2)

LOSS = 0.02          # bits: a changed choice must cost at least this much


def wtype(op):
    return (op.situations, op.contact, op.scope, op.strong_word, op.volunteered_where, op.cues)


def main_stats(args):
    seed, b = args
    rng = np.random.default_rng(seed); c = base_consts(); op = V.opening_from_sentence5(b, rng, c); w = V.World5(op, c); r = w.plan2()
    ru = V.rule_values(w, r); r1, r2 = w.step_rewards(r); K = V.keys(w); ix = {k: i for i, k in enumerate(K)}
    q1 = max(r["Q1"], key=r["Q1"].get)
    h1 = []
    for s in op.situations:
        h1.append(("open", r1[ix[f"counter_{s}"]] - r1[ix[f"example_{s}"]]))
        if "where" in ix:
            qw = ix["where"]
            for a, pa in enumerate(r["P1"][qw]):
                if (qw, a) in r2 and pa > 0.02:
                    h1.append(("where", r2[(qw, a)][ix[f"counter_{s}"]] - r2[(qw, a)][ix[f"example_{s}"]]))
    # H3 with the record known to exist: condition the opening on the record flag being 1
    h3 = []
    for j, s in enumerate(op.situations):
        if f"recordrecent_{s}" in ix:
            av = w.record_avail(s); J = w.J0 * (av == 1)
            if J.sum() > 0:
                M = J.sum(); Hz = lambda u: -V.World5.__mro__[1].__dict__["H"](w, u) if False else None  # noqa: E731
                from pals.belief_world import _f
                e = {key: float((-_f(J @ w.Zone) + _f((J[None] * w.questions[ix[key]].L) @ w.Zone).sum()) / M) for key in (f"example_{s}", f"recent_{s}", f"recordrecent_{s}")}
                h3.append((e[f"recent_{s}"] - e[f"example_{s}"], e[f"recordrecent_{s}"] - e[f"recent_{s}"]))
    return {"post": b["post"], "type": repr(wtype(op)), "adaptive": r["adaptive"], "fixed": r["fixed"], "best_rule": ru["best_rule"], "rule_why": ru["where_why"],
            "rule_evidence": ru["where_evidence"], "greedy": r["greedy"], "ev_share": V.evidence_share(w, r), "vshare": V.verdict_share(w, q1),
            "first": K[q1], "h1": h1, "h3": h3}


def axis_stats(args):
    seed, b, axis = args
    rng = np.random.default_rng(seed); c = base_consts(); d1 = replace(V.Dist5(), **V.HELD_OUT5[axis])
    if axis == "prior" and b["scope"] is None:
        return None                                    # the conflict region needs a sentence that names a situation
    op = V.opening_from_sentence5(b, rng, c, d1); w1 = V.World5(op, c); r1 = w1.plan2()
    q1 = max(r1["Q1"], key=r1["Q1"].get); K = V.keys(w1)
    if axis == "structure":
        about = lambda qi: w1.questions[qi].tags.get("situation") == "online"   # noqa: E731
        share = 0.5 * about(q1) + 0.5 * sum(pa * about(int(np.argmin(r1["E2"][(q1, a)]))) for a, pa in enumerate(r1["P1"][q1]) if (q1, a) in r1["E2"])
        return {"axis": axis, "matters": float(share)}
    if axis == "prior":                                # training-region counterpart: the named situation is 'sometimes'
        con = list(op.contact); con[op.situations.index(op.scope)] = 1; op0 = replace(op, contact=tuple(con))
    else:
        op0 = replace(op, cues=op.cues[:1])
    w0 = V.World5(op0, c); r0 = w0.plan2()
    t1 = max(r0["Q1"], key=r0["Q1"].get); first_ch = r1["Q1"][t1] < max(r1["Q1"].values()) - LOSS; second = 0.0
    for a, pa in enumerate(r1["P1"][q1]):
        if (q1, a) in r1["E2"] and (q1, a) in r0["E2"]:
            e1, e0 = r1["E2"][(q1, a)], r0["E2"][(q1, a)]
            second += pa * ((e1[int(np.argmin(e0))] - e1.min()) / (pa * r1["M0"]) >= LOSS)
    return {"axis": axis, "matters": 0.5 * first_ch + 0.5 * second, "regret": r1["adaptive"] - r1["Q1"][t1], "first": K[q1]}


def clusters(rows, key, sign):
    return len({(x["post"], x["type"]) for x in rows if any((v > 1e-9 if sign > 0 else v < -1e-9) for _, v in x[key])})


if __name__ == "__main__":
    op_path, chk_path, out, split, n, seed = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
    axes_only = len(sys.argv) > 7
    sents = [b for b in pool_sentences(op_path, chk_path, split) if b["scope"] != "online"]
    rng = np.random.default_rng(seed); picks = [sents[i] for i in rng.integers(len(sents), size=n)]
    moderate = [b for b in sents if not b["strong"]]
    h1_picks = [moderate[int(rng.integers(len(moderate)))] if i % 2 == 0 else sents[int(rng.integers(len(sents)))] for i in range(max(n * 3 // 4, 1))]
    rep = {"split": split, "seed": seed, "n": n, "sentences": len(sents)}
    with Pool(8) as pool:
        if not axes_only:
            rows = pool.map(main_stats, [(seed * 100000 + i, b) for i, b in enumerate(picks)], chunksize=1)
            h1_rows = pool.map(main_stats, [(seed * 100000 + 60000 + i, b) for i, b in enumerate(h1_picks)], chunksize=1)
        ax = {a: [x for x in pool.map(axis_stats, [(seed * 100000 + 30000 + 1000 * k + i, b, a) for i, b in enumerate(picks[:max(60, n // 3)])], chunksize=1) if x]
              for k, a in enumerate(V.HELD_OUT5)}
    rep["G5_held_out"] = {a: {"matters": float(np.mean([x["matters"] for x in v])), "pass": bool(np.mean([x["matters"] for x in v]) >= 0.20), "n": len(v)} for a, v in ax.items()}
    if not axes_only:
        A = np.array([x["adaptive"] for x in rows]); F = np.array([x["fixed"] for x in rows]); BR = np.array([x["best_rule"] for x in rows])
        gap = 1 - F / A; over_rule = (A - BR) / A
        h1o = [v for x in h1_rows for k, v in x["h1"]]; h3 = [t for x in rows for t in x["h3"]]
        rep.update({
            "G5_diverse": {"distinct": len({(round(a, 6), round(f, 6)) for a, f in zip(A, F)}), "pass": len({(round(a, 6), round(f, 6)) for a, f in zip(A, F)}) >= 100},
            "G5_rule": {"mean_over_best_rule": float(over_rule.mean()), "share_ge_10": float((over_rule >= 0.10).mean()),
                        "pass": bool(over_rule.mean() >= 0.08 and (over_rule >= 0.10).mean() >= 0.30)},
            "G5_adapt": {"mean_gap": float(gap.mean()), "share_ge_10": float((gap >= 0.10).mean()), "mean_adv_bits": float((A - F).mean()),
                         "pass": bool(gap.mean() >= 0.05 and (gap >= 0.10).mean() >= 0.20)},
            "G5_evidence": {"mean": float(np.mean([x["ev_share"] for x in rows])), "pass": bool(np.mean([x["ev_share"] for x in rows]) >= 0.25)},
            "G5_verdict": {"mean": float(np.nanmean([x["vshare"] for x in rows])), "pass": bool(np.nanmean([x["vshare"] for x in rows]) >= 0.20)},
            "G5_H1": {"cases_counter_example": [int(sum(v > 1e-9 for v in h1o)), int(sum(v < -1e-9 for v in h1o))],
                      "clusters_counter_example": [clusters(h1_rows, "h1", 1), clusters(h1_rows, "h1", -1)],
                      "pass": bool(min(sum(v > 1e-9 for v in h1o), sum(v < -1e-9 for v in h1o)) >= 100 and min(clusters(h1_rows, "h1", 1), clusters(h1_rows, "h1", -1)) >= 15)},
            "G5_H3": {"n": len(h3), "share_example_lt_recent": float(np.mean([a > 1e-9 for a, _ in h3])) if h3 else None,
                      "share_recent_lt_record": float(np.mean([b_ > 1e-9 for _, b_ in h3])) if h3 else None,
                      "pass": bool(h3 and np.mean([a > 1e-9 for a, _ in h3]) >= 0.9 and np.mean([b_ > 1e-9 for _, b_ in h3]) >= 0.9)},
            "first_questions": dict(zip(*map(lambda z: z.tolist(), np.unique([x["first"].split("_")[0] for x in rows], return_counts=True)))),
            "rows": rows, "h1_rows": h1_rows})
    json.dump(rep, open(out, "w"))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("rows", "h1_rows")}, indent=1))
