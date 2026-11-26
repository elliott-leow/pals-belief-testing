"""Refit the sharpness of the answer tables to real answers (REBUILD 22.14).
Rule, written before this fit was run on the full label set: one global exponent t on the stored tables (rows
renormalised), chosen by maximum likelihood of the answers the posts settle under the labelled hypothesis's row, using
TRAINING worlds only and labels the reader called fairly clear or clear (confidence >= 2; weak leans are noisy and pull
the fit flatter). Grid 0.30 to 1.20 in steps of 0.05; 95% interval by bootstrap over worlds. Development worlds are a
check only. Writes OUT/truth/refit.json.   PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_refit.py --out data/belief/private/v71/local
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402

GRID = [round(0.30 + 0.05 * i, 2) for i in range(19)]


def labels(d, W):
    L = []; key = json.load(open(d / "key.json")); R = {j: {int(o["id"]): o for h in "ab" for o in json.load(open(d / f"r{j}_{h}_out.json"))} for j in (1, 2)}
    for i in sorted(R[1]):
        t1, t2 = R[1][i]["truth"], R[2][i]["truth"]
        if t1 not in ("none", "cant_tell") and t2 not in ("none", "cant_tell") and int(t1) == int(t2):
            L.append((key[str(i)], int(t1), {int(q): int(v) for q, v in R[1][i]["answers"].items() if q in R[2][i]["answers"] and int(R[2][i]["answers"][q]) == int(v)}, min(R[1][i]["confidence"], R[2][i]["confidence"])))
    fk = json.load(open(d / "full/key.json"))
    for f in sorted((d / "full").glob("b*_out.json")):
        for o in json.load(open(f)):
            if o["truth"] not in ("none", "cant_tell"):
                L.append((fk[str(o["id"])], int(o["truth"]), {int(q): int(v) for q, v in o["answers"].items()}, o["confidence"]))
    return [x for x in L if x[0] in W]


def per_world(S, W):
    """rows: worlds; columns: grid; entry: sum of log2 likelihood of that world's settled answers; and the answer counts."""
    M = np.zeros((len(S), len(GRID))); n = np.zeros(len(S))
    for i, (post, h, ans, c) in enumerate(S):
        r = W[post]
        for q, v in ans.items():
            if q < len(r["lik"]) and v < len(r["lik"][q][0]):
                row = np.array(r["lik"][q][h], float); n[i] += 1
                for j, t in enumerate(GRID):
                    x = row ** t; M[i, j] += np.log2(x[v] / x.sum())
    return M, n


def fit(M, n, seed=0):
    best = GRID[int(np.argmax(M.sum(0)))]; rng = np.random.default_rng(seed); idx = rng.integers(0, len(M), (4000, len(M)))
    b = [GRID[int(np.argmax(M[i].sum(0)))] for i in idx]
    return {"exponent": best, "ci": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], "worlds": len(M), "answers": int(n.sum()),
            "bits_per_answer": {str(t): round(float(M[:, j].sum() / n.sum()), 4) for j, t in enumerate(GRID)}}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args(); d = Path(a.out) / "truth"
    train, dev = X.load_split("v71"); Wt = {r["post"]: r for r in train}; Wd = {r["post"]: r for r in dev}; Lt, Ld = labels(d, Wt), labels(d, Wd); res = {}
    for name, S, W in (("train_clear", [x for x in Lt if x[3] >= 2], Wt), ("train_all", Lt, Wt), ("dev_clear", [x for x in Ld if x[3] >= 2], Wd), ("dev_all", Ld, Wd)):
        res[name] = fit(*per_world(S, W)); print(name, {k: v for k, v in res[name].items() if k != "bits_per_answer"}, flush=True)
    res["adopted_exponent"] = res["train_clear"]["exponent"]; json.dump(res, open(d / "refit.json", "w"), indent=1); print("ADOPTED", res["adopted_exponent"])


if __name__ == "__main__":
    main()
