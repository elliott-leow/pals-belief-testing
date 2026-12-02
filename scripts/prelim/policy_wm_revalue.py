"""REBUILD 22.34 (vi): the saved decision trees of the trained policies valued again under other judges (review items 7, 15, 18, 24).

A policy's choices depend only on its prompt, so a saved tree (history -> question or stop) can be valued under any prior,
likelihood, cost or cap by code, with no model call. Judges: B (the tables of record, a check against the stored J);
B with a uniform prior (the prior of record is the first writer's, as the notes' is); cost 0, 0.15, 0.6; cap 3;
and "truth": on development worlds whose full post names a hypothesis (Opus labels of 22.16), answers are the real
person's settled answer where the post gives one and otherwise drawn from B's row for the labelled hypothesis, and the
value is the log-score gained on that hypothesis (bits) minus the cost.

  PYTHONPATH=src python scripts/prelim/policy_wm_revalue.py --exp data/belief/private/v71/run5/exp --out data/belief/private/v71/run5/revalue.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402
import policy_wm_refit as RF  # noqa: E402

from pals import belief_world7 as V7  # noqa: E402

ARMS = {"run-4 soft target": "soft_d_anchor", "reader's notes, seed 0": "soft_d_anchor_hintS", "reader's notes, seed 1": "soft_d_anchor_hintS_s1", "reader's notes, seed 2": "soft_d_anchor_hintS_s2", "exact notes": "soft_d_anchor_hintB"}


def chooser(tree):
    return lambda hist: tree.get(str(list(hist)))


def truth_value(tree, p, L, h, real, lam, cap):
    """Expected log-score gain on the labelled hypothesis h (bits) minus cost, answers from the real post where settled, else from B's row for h."""
    def go(hist, post):
        q = tree.get(str(list(hist))) if len(hist) < cap else None
        if q is None:
            return float(np.log2(post[h] / p[h]))
        row = L[q][h]; tot = 0.0
        for a in ([real[q]] if q in real else range(len(row))):
            pr = 1.0 if q in real else float(row[a])
            if pr <= 0:
                continue
            np_ = post * L[q][:, a]; s = np_.sum()
            tot += pr * (go(hist + ((q, a),), np_ / s) if s > 0 else float(np.log2(post[h] / p[h])))
        return tot - lam
    return go((), p.copy())


JUDGES = {"B (record)": dict(lam=0.3, cap=4, uni=False), "B, uniform prior": dict(lam=0.3, cap=4, uni=True), "B, cost 0": dict(lam=0.0, cap=4, uni=False), "B, cost 0.15": dict(lam=0.15, cap=4, uni=False),
          "B, cost 0.6": dict(lam=0.6, cap=4, uni=False), "B, cap 3": dict(lam=0.3, cap=3, uni=False)}


def one(job):
    """Every judge and the truth value for one world (run in a worker process)."""
    post, (p0, L), (ps, Ls), trees, lab = job; out = {"post": post, "judges": {}, "truth": None}
    for jn, j in JUDGES.items():
        p = np.ones(len(p0)) / len(p0) if j["uni"] else p0; sp = V7.StopPlanner(p, L, j["lam"], j["cap"]); ss = V7.StopPlanner(ps / ps.sum(), Ls, j["lam"], j["cap"])
        out["judges"][jn] = {"best plan": float(sp.Q(())[1]), "S planner": float(sp.run(ss.optimal)[0]), **{n: float(sp.run(chooser(t))[0]) for n, t in trees.items()}}
    if lab is not None:
        h, ans, _ = lab; real = {q: a_ for q, a_ in ans.items() if 0 <= q < len(L) and 0 <= a_ < L[q].shape[1]}; sp = V7.StopPlanner(p0, L, 0.3, 4); ss = V7.StopPlanner(ps / ps.sum(), Ls, 0.3, 4)

        def tree_of(policy):                                             # a code policy as a tree along the paths the truth recursion can take
            memo = {}

            def go(hist):
                q = policy(hist) if len(hist) < 4 else None; memo[str(list(hist))] = q
                if q is not None:
                    for a_ in ([real[q]] if q in real else range(L[q].shape[1])):
                        go(hist + ((q, a_),))
            go(()); return memo
        out["truth"] = {"real answers": len(real), "S planner": truth_value(tree_of(ss.optimal), p0, L, h, real, 0.3, 4), "best plan under B": truth_value(tree_of(sp.optimal), p0, L, h, real, 0.3, 4),
                        **{n: truth_value(t, p0, L, h, real, 0.3, 4) for n, t in trees.items()}}
    return out


def main():
    from multiprocessing import Pool
    ap = argparse.ArgumentParser(); ap.add_argument("--exp", required=True); ap.add_argument("--out", required=True); ap.add_argument("--calib", default="data/belief/v73_tables.json"); ap.add_argument("--pool", type=int, default=8); a = ap.parse_args(); E = Path(a.exp)
    _, dev = X.load_split(); orig = {r["post"]: (np.array([h["prior"] for h in r["hypotheses"]], float), [np.array(L, float) for L in r["lik"]]) for r in dev}
    cal = json.load(open(a.calib)); X.resharpen(dev, None, E / "values_sharp.json", cal); W = {r["post"]: X.W_of(r) for r in dev}; print("tables ready", flush=True)
    rows = {n: {x["post"]: x for x in json.load(open(E / f / "rows_dev.part.json"))} for n, f in ARMS.items() if (E / f / "rows_dev.part.json").exists()}
    lab = {post: (h, ans, conf) for post, h, ans, conf in RF.labels(Path("data/belief/private/v71/local/truth"), {r["post"]: r for r in dev})}
    posts = [r["post"] for r in dev]; rng = np.random.default_rng(0); idx = rng.integers(0, len(posts), (4000, len(posts)))
    jobs = [(p, W[p], orig[p], {n: rows[n][p]["tree"] for n in rows}, lab.get(p)) for p in posts]; done = []
    with Pool(a.pool) as pool:
        for i, o in enumerate(pool.imap(one, jobs)):
            done.append(o); print(f"world {i + 1}/{len(jobs)}", flush=True)

    def ci(v, ix=idx):
        v = np.asarray(v, float); return [round(float(np.nanmean(v)), 3)] + np.nanpercentile(np.nanmean(v[ix], 1), [2.5, 97.5]).round(3).tolist()
    res = {"worlds": len(posts), "judges": {}}; names = list(rows) + ["best plan", "S planner"]
    for jn in JUDGES:
        col = lambda n: np.array([o["judges"][jn][n] for o in done])  # noqa: E731
        out = {n: ci(col(n)) for n in names}
        for n in rows:
            if n != "run-4 soft target":
                out[n + " minus run-4 soft target"] = ci(col(n) - col("run-4 soft target"))
            if n.startswith("reader's notes"):
                out[n + " minus S planner"] = ci(col(n) - col("S planner"))
        if jn == "B (record)":
            out["check: largest difference from the stored J"] = {n: round(float(np.max(np.abs(col(n) - np.array([rows[n][p]["J"] for p in posts])))), 4) for n in rows}
        res["judges"][jn] = out; print(jn, json.dumps(out), flush=True)
    tr = [o["truth"] for o in done if o["truth"] is not None]; li = rng.integers(0, len(tr), (4000, len(tr))); tn = list(rows) + ["S planner", "best plan under B"]; tcol = lambda n: np.array([t[n] for t in tr])  # noqa: E731
    out = {n: ci(tcol(n), li) for n in tn}
    for n in rows:
        if n != "run-4 soft target":
            out[n + " minus run-4 soft target"] = ci(tcol(n) - tcol("run-4 soft target"), li)
    res["truth (log-score gained on the labelled hypothesis, bits, minus cost)"] = {"worlds": len(tr), "settled real answers used": int(sum(t["real answers"] for t in tr)), **out}; print("truth", json.dumps(res["truth (log-score gained on the labelled hypothesis, bits, minus cost)"]), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
