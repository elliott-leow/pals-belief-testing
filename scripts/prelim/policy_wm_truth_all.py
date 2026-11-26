"""All truth labels so far (pilot, agreed by two readers; batches under truth/full, one reader) against the written
worlds. Diagnostic only. Writes OUT/truth/read_all.json.

  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_truth_all.py --out data/belief/private/v71/local
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_dep as DP  # noqa: E402
import policy_wm_exp as X  # noqa: E402


def tables(r, t):
    out = []
    for L in r["lik"]:
        L = np.array(L, float) ** t; out.append(L / L.sum(1, keepdims=True))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args(); d = Path(a.out) / "truth"
    train, dev = X.load_split("v71"); W = {r["post"]: r for r in train + dev}; devp = {r["post"] for r in dev}; L = []; kinds = {"index": 0, "none": 0, "cant_tell": 0}
    key = json.load(open(d / "key.json")); R = {j: {int(o["id"]): o for h in "ab" for o in json.load(open(d / f"r{j}_{h}_out.json"))} for j in (1, 2)}
    for i in sorted(R[1]):
        t1, t2 = R[1][i]["truth"], R[2][i]["truth"]; k = t1 if t1 in ("none", "cant_tell") else "index"; kinds[k] += 1
        if k == "index" and t2 not in ("none", "cant_tell") and int(t1) == int(t2):
            ans = {int(q): int(v) for q, v in R[1][i]["answers"].items() if q in R[2][i]["answers"] and int(R[2][i]["answers"][q]) == int(v)}
            L.append((W[key[str(i)]], int(t1), ans, min(R[1][i]["confidence"], R[2][i]["confidence"])))
    fk = json.load(open(d / "full/key.json")); nb = 0
    for f in sorted((d / "full").glob("b*_out.json")):
        nb += 1
        for o in json.load(open(f)):
            t = o["truth"]; k = t if t in ("none", "cant_tell") else "index"; kinds[k] += 1
            if k == "index":
                L.append((W[fk[str(o["id"])]], int(t), {int(q): int(v) for q, v in o["answers"].items()}, o["confidence"]))
    res = {"labelled": sum(kinds.values()), "kinds": kinds, "batches": nb, "usable": len(L), "usable_dev": sum(r["post"] in devp for r, *_ in L), "clear": sum(c >= 2 for *_, c in L)}

    def block(S):
        o = {"worlds": len(S)}; pri, uni, top = [], [], 0
        for r, h, ans, c in S:
            p = np.array([x["prior"] for x in r["hypotheses"]], float); p /= p.sum(); pri.append(p[h]); uni.append(1 / len(p)); top += int(np.argmax(p) == h)
        o["prior_on_truth"] = DP.ci(pri); o["uniform_on_truth"] = round(float(np.mean(uni)), 3); o["prior_top"] = top
        o["log_score_prior_minus_uniform_bits"] = DP.ci(np.log2(pri) - np.log2(uni))
        grid = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0]; per = {t: [] for t in grid}; marg = []; post = {t: [] for t in grid}; ptop = {t: 0 for t in grid}
        for r, h, ans, c in S:
            p = np.array([x["prior"] for x in r["hypotheses"]], float); p /= p.sum()
            for t in grid:
                T = tables(r, t); lp = np.log(p)
                for q, v in ans.items():
                    if q < len(T) and v < T[q].shape[1]:
                        per[t].append(np.log2(T[q][h, v])); lp = lp + np.log(T[q][:, v])
                        if t == 1.0:
                            marg.append(np.log2((p @ T[q])[v]))
                po = np.exp(lp - lp.max()); po /= po.sum(); post[t].append(po[h]); ptop[t] += int(np.argmax(po) == h)
        best = max(grid, key=lambda t: np.mean(per[t])); o["answers"] = len(per[1.0]); o["bits_per_answer"] = {str(t): round(float(np.mean(per[t])), 3) for t in grid}
        o["bits_per_answer_marginal"] = round(float(np.mean(marg)), 3); o["best_exponent"] = best
        o["gain_over_marginal_stored"] = DP.ci(np.array(per[1.0]) - np.array(marg)); o["gain_over_marginal_best"] = DP.ci(np.array(per[best]) - np.array(marg))
        o["posterior_on_truth"] = {str(t): DP.ci(post[t]) for t in sorted({best, 1.0})}; o["posterior_top"] = {str(t): ptop[t] for t in sorted({best, 1.0})}
        # by tier of the settled question: does the label "decisive / moderate / weak / irrelevant" match real answers?
        tier = {}
        for r, h, ans, c in S:
            p = np.array([x["prior"] for x in r["hypotheses"]], float); p /= p.sum(); T = tables(r, 1.0)
            for q, v in ans.items():
                if q < len(T) and v < T[q].shape[1]:
                    tier.setdefault(r["questions"][q]["tags"][1], []).append(np.log2(T[q][h, v]) - np.log2((p @ T[q])[v]))
        o["gain_over_marginal_by_tier"] = {k: [round(float(np.mean(v)), 3), len(v)] for k, v in sorted(tier.items())}
        return o
    res["all"] = block(L); res["clear_only"] = block([x for x in L if x[3] >= 2])
    json.dump(res, open(d / "read_all.json", "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
