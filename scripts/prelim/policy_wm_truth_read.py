"""Read the truth pilot (policy_wm_truth_items.py): what do labels from the full post say about the written worlds?
Diagnostic only. Writes OUT/truth/read.json.

  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_truth_read.py --out data/belief/private/v71/local
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args(); d = Path(a.out) / "truth"
    key = json.load(open(d / "key.json")); train, _ = X.load_split("v71"); W = {r["post"]: r for r in train}
    R = {j: {int(o["id"]): o for h in "ab" for o in json.load(open(d / f"r{j}_{h}_out.json"))} for j in (1, 2)}; ids = sorted(R[1]); assert ids == sorted(R[2]) == list(range(len(key)))
    kind = lambda t: t if t in ("none", "cant_tell") else "index"  # noqa: E731
    res = {"n": len(ids)}
    for j in (1, 2):
        k = [kind(R[j][i]["truth"]) for i in ids]; res[f"reader{j}"] = {x: k.count(x) for x in ("index", "none", "cant_tell")} | {"confidence_2plus": sum(R[j][i]["confidence"] >= 2 for i in ids),
                                                                                                                            "answers_per_world": round(float(np.mean([len(R[j][i]["answers"]) for i in ids])), 1)}
    both = [i for i in ids if kind(R[1][i]["truth"]) == kind(R[2][i]["truth"]) == "index"]; same = [i for i in both if int(R[1][i]["truth"]) == int(R[2][i]["truth"])]
    res["same_kind"] = sum(kind(R[1][i]["truth"]) == kind(R[2][i]["truth"]) for i in ids); res["both_index"] = len(both); res["same_index"] = len(same)
    res["same_index_or_second"] = sum(int(R[1][i]["truth"]) in (int(R[2][i]["truth"]), R[2][i]["second"]) or int(R[2][i]["truth"]) in (int(R[1][i]["truth"]), R[1][i]["second"]) for i in both)
    # answers: agreement where both readers settle the same question
    pairs = [(R[1][i]["answers"][q], R[2][i]["answers"][q]) for i in ids for q in R[1][i]["answers"] if q in R[2][i]["answers"]]
    res["answers_both"] = len(pairs); res["answers_agree"] = sum(int(x) == int(y) for x, y in pairs)
    # the written worlds against the labels (worlds where the two readers name the same explanation)
    pri, rank, unif, obs = [], [], [], []
    for i in same:
        r = W[key[str(i)]]; p = np.array([h["prior"] for h in r["hypotheses"]], float); p /= p.sum(); t = int(R[1][i]["truth"])
        pri.append(p[t]); unif.append(1 / len(p)); rank.append(int((p > p[t]).sum()) + 1)
        ans = {int(q): int(v) for q, v in R[1][i]["answers"].items() if q in R[2][i]["answers"] and int(R[2][i]["answers"][q]) == int(v)}
        obs.append((r, p, t, ans))
    res["prior_on_truth"] = round(float(np.mean(pri)), 3); res["uniform_on_truth"] = round(float(np.mean(unif)), 3); res["truth_is_prior_top"] = sum(x == 1 for x in rank)
    res["log_score_prior_minus_uniform_bits"] = round(float(np.mean(np.log2(pri) - np.log2(unif))), 3)

    def tables(r, t):
        out = []
        for L in r["lik"]:
            L = np.array(L, float) ** t; out.append(L / L.sum(1, keepdims=True))
        return out

    def stats(t):
        ll, post_t, top, n = 0.0, [], 0, 0
        for r, p, h, ans in obs:
            T = tables(r, t); lp = np.log(p)
            for q, v in ans.items():
                if v < T[q].shape[1]:
                    ll += np.log2(T[q][h, v]); n += 1; lp = lp + np.log(T[q][:, v])
            po = np.exp(lp - lp.max()); po /= po.sum(); post_t.append(po[h]); top += int(np.argmax(po) == h)
        return ll / max(n, 1), float(np.mean(post_t)), top, n
    grid = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0]; S = {t: stats(t) for t in grid}; best = max(grid, key=lambda t: S[t][0])
    res["answers_used"] = S[1.0][3]; res["bits_per_answer_by_exponent"] = {str(t): round(S[t][0], 3) for t in grid}; res["best_exponent_on_stored_tables"] = best
    # the answers' log-likelihood under the prior-weighted marginal (a table that knows nothing about the truth)
    m = []
    for r, p, h, ans in obs:
        T = tables(r, 1.0); m += [np.log2((p @ T[q])[v]) for q, v in ans.items() if v < T[q].shape[1]]
    res["bits_per_answer_marginal"] = round(float(np.mean(m)), 3)
    res["posterior_on_truth_after_answers"] = {str(t): round(S[t][1], 3) for t in (best, 1.0)}; res["truth_is_posterior_top"] = {str(t): S[t][2] for t in (best, 1.0)}; res["worlds_in_table_check"] = len(obs)
    json.dump(res, open(d / "read.json", "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
