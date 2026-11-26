"""Root causes, tested exactly on the laptop (docs/BELIEF_REBUILD.md 22.18; no model is called, nothing adopted).

Three table sets for the same 388 training and development worlds (same hypotheses, questions and answers):
  S   first writer, stored            Ac  first writer, calibrated (v73_calib.json)        B  second writer, v7.3
and M, the frozen 7B model's own tables read out in run 2 (readout_base.json, exponent of that run).

H1  Judge ceiling. A policy that plans perfectly on one judge's tables, valued in the other judge's world: what a
    perfect reader of the text scores when its (equally careful) judgment is not the one that wrote the world.
H2  World model. The same with M as the planner: what the model's own knowledge of the answers supports.
H3  Where adapting pays. In one world: the best fixed sequence with a fixed length, the same sequence with the best
    stopping, and full adaptation. Splits "using the answer" into when to stop and what to ask next.
H4  What exact beliefs buy (fix A, in theory). A planner with another judge's tables, choosing by its own beliefs or
    by the world's exact beliefs: the most that showing the odds can add for a policy with imperfect tables.

All planners are one-step greedy with stopping (worth 99% of the optimum on these worlds). Development worlds, worlds
count equally. Writes OUT/roots.json.

  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_roots.py --run <RUN_DIR> --out data/belief/private/v71/local
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_dep as DP  # noqa: E402
import policy_wm_exp as X  # noqa: E402

from pals import belief_rl7 as R7  # noqa: E402
from pals import belief_world7 as V7  # noqa: E402

nrm = lambda x: x / x.sum(-1, keepdims=True)  # noqa: E731


def tables(rec, cal, T2, raw, gamma):
    p = np.array([h["prior"] for h in rec["hypotheses"]], float); p = p / p.sum(); pc = nrm(p ** cal["prior"]); Ls = [np.array(L, float) for L in rec["lik"]]
    out = {"S": (p, Ls), "Ac": (pc, [nrm(L ** cal["tiers"][q["tags"][1]]) for L, q in zip(Ls, rec["questions"])]),
           "B": (pc, [nrm(np.array(L, float) ** T2["exponent"]) for L in T2["lik"][rec["post"]]])}
    if raw is not None and rec["post"] in raw:
        pm, Lm, _ = X.WM(raw[rec["post"]], gamma); out["M"] = (np.array(pm, float), [np.array(L, float) for L in Lm])
    return {k: V7.StopPlanner(p, L, R7.LAM, R7.CAP) for k, (p, L) in out.items()}


def greedy_with(planner, world=None):
    """Greedy by `planner`'s tables; beliefs from the planner itself, or from `world` (exact beliefs shown)."""
    def choose(h):
        if world is None:
            g, _ = planner.gains(h)
        else:
            pp = world._post(h); joint = pp[None, :, None] * planner.L; pa = joint.sum(1)
            with np.errstate(divide="ignore", invalid="ignore"):
                post = np.where(pa[:, None, :] > 0, joint / pa[:, None, :], 0.0); hc = -np.where(post > 0, post * np.log2(post), 0.0).sum(1)
            g = V7.H(pp) - (pa * hc).sum(1); g[[q for q, _ in h]] = -np.inf
        return int(np.argmax(g)) if g.max() > R7.LAM else None
    return choose


def fixed_seq(sp):
    """A non-adaptive sequence of CAP questions: each maximises the expected information given the ones before it."""
    seq = []
    for _ in range(R7.CAP):
        tot = np.zeros(sp.nQ)

        def walk(h, w):
            if len(h) == len(seq):
                g, _ = sp.gains(h); tot[:] += w * np.where(np.isfinite(g), g, -1e9); return
            _, pa = sp.gains(h); q = seq[len(h)]
            for a in range(sp.A):
                if pa[q, a] > 1e-12:
                    walk(h + ((q, a),), w * pa[q, a])
        walk((), 1.0); seq.append(int(np.argmax(tot)))
    return seq


def seq_values(sp, seq):
    """(best fixed length's value, value with the best stopping) of asking `seq` in order."""
    def info(h, k):          # expected (information, per step) of continuing to ask seq[len(h):k] whatever the answers
        if len(h) == k:
            return 0.0
        g, pa = sp.gains(h); q = seq[len(h)]
        return g[q] + sum(pa[q, a] * info(h + ((q, a),), k) for a in range(sp.A) if pa[q, a] > 1e-12)

    def stop(h):
        if len(h) == len(seq):
            return 0.0
        g, pa = sp.gains(h); q = seq[len(h)]
        return max(0.0, g[q] - R7.LAM + sum(pa[q, a] * stop(h + ((q, a),)) for a in range(sp.A) if pa[q, a] > 1e-12))
    return max([0.0] + [info((), k) - R7.LAM * k for k in range(1, len(seq) + 1)]), stop(())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=None); a = ap.parse_args()
    _, dev = X.load_split("v71"); dev = dev[:a.limit] if a.limit else dev; cal = json.load(open(X.ROOT / "data/belief/v73_calib.json")); T2 = json.load(open(X.ROOT / "data/belief/private/v73/tables2.json"))
    rp = Path(a.run) / "readout_base.json"; raw = X.load_raw(rp) if rp.exists() else None; gamma = json.load(open(Path(a.run) / "base.json"))["gamma"] if raw else None
    rows = []
    for i, rec in enumerate(dev):
        P = tables(rec, cal, T2, raw, gamma); r = {"post": rec["post"], "has_M": "M" in P}
        for y in ("S", "Ac", "B"):
            W = P[y]; gy, _ = W.gains(()); own = W.run(greedy_with(W)); r[f"{y}|best"] = own[0]; r[f"{y}|best_n"] = own[2]; r[f"{y}|first_best"] = float(gy.max() - R7.LAM)
            seq = fixed_seq(W); r[f"{y}|fixed_len"], r[f"{y}|fixed_stop"] = seq_values(W, seq)
            for x in P:
                if x == y:
                    continue
                gx, _ = P[x].gains(()); v = W.run(greedy_with(P[x])); vb = W.run(greedy_with(P[x], W)); q1 = int(np.argmax(gx))
                r[f"{x}>{y}|J"] = v[0]; r[f"{x}>{y}|n"] = v[2]; r[f"{x}>{y}|J_exact_beliefs"] = vb[0]; r[f"{x}>{y}|first"] = float(gy[q1] - R7.LAM)
                r[f"{x}>{y}|rho"] = float(spearmanr(gx, gy)[0]); r[f"{x}>{y}|same_first"] = float(q1 == int(np.argmax(gy)))
                sx = fixed_seq(P[x]); r[f"{x}>{y}|fixed_len"], r[f"{x}>{y}|fixed_stop"] = seq_values(W, sx)      # x's sequence; length / stopping chosen with the world's knowledge
        rows.append(r); print(i, rec["post"], {k: round(v, 3) for k, v in r.items() if k in ("B|best", "Ac>B|J", "M>B|J", "B|fixed_len", "B|fixed_stop")}, flush=True)
    res = {"worlds": len(rows), "worlds_with_M": int(sum(x["has_M"] for x in rows)), "gamma_M": gamma}
    for k in sorted({k for x in rows for k in x if k not in ("post", "has_M")}):
        v = np.array([x[k] for x in rows if k in x and np.isfinite(x[k])]); res[k] = DP.ci(v) + [len(v)]
    for y in ("S", "Ac", "B"):
        g = lambda k: np.array([x.get(k, np.nan) for x in rows])  # noqa: E731
        res[f"{y}|stopping_gain"] = DP.ci(g(f"{y}|fixed_stop") - g(f"{y}|fixed_len")); res[f"{y}|switching_gain"] = DP.ci(g(f"{y}|best") - g(f"{y}|fixed_stop"))
        for x in ("S", "Ac", "B", "M"):
            if x != y and f"{x}>{y}|J" in res:
                m = np.isfinite(g(f"{x}>{y}|J")); res[f"{x}>{y}|share_of_best"] = round(float(g(f"{x}>{y}|J")[m].mean() / g(f"{y}|best")[m].mean()), 3)
                res[f"{x}>{y}|exact_beliefs_gain"] = DP.ci((g(f"{x}>{y}|J_exact_beliefs") - g(f"{x}>{y}|J"))[m])
    json.dump({"summary": res, "rows": rows}, open(Path(a.out) / "roots.json", "w"), indent=1)
    for k, v in res.items():
        print(k, v)
    print("ROOTS DONE", flush=True)


if __name__ == "__main__":
    main()
