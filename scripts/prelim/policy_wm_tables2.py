"""Second-writer answer tables (REBUILD 22.16): collect and check the replies, fit one exponent on the truth labels of
TRAINING worlds (clear labels), check it on development labels, and write the tables of record for world set v7.3.

  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_tables2.py --out data/belief/private/v71/local [--write]
Replies: OUT/truth/second/w*_out.json (pilot) and OUT/truth/second/all/ww*_out.json, with their key.json files; new
worlds: any further DIR given with --more (same layout). A table is kept only if every hypothesis has a row of the
right length for every question; values below 1 are raised to 1 and rows renormalised.
--write: data/belief/private/v73/tables2.json = {"exponent": t, "prior": a, "lik": {post: [[row per hypothesis] per question]}} (as written,
before the exponent), and the fit in OUT/truth/tables2_fit.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402
import policy_wm_refit as RF  # noqa: E402

GRID = [round(0.5 + 0.05 * i, 2) for i in range(71)]          # 0.50 .. 4.00


def collect(dirs, W):
    T, bad = {}, []
    for d, pat in dirs:
        key = json.load(open(d / "key.json"))
        for f in sorted(d.glob(pat)):
            for o in json.load(open(f)):
                post = key[str(o["id"])]; r = W.get(post)
                if r is None:
                    continue
                try:
                    L = []
                    for q in range(len(r["questions"])):
                        rows = [np.maximum(np.array(o["lik"][str(q)][f"H{h + 1}"], float), 1.0) for h in range(len(r["hypotheses"]))]
                        assert all(len(x) == len(r["questions"][q]["answers"]) for x in rows)
                        L.append([(x / x.sum()).tolist() for x in rows])
                    T[post] = L
                except (KeyError, AssertionError, TypeError, ValueError):
                    bad.append(post)
    return T, bad


def rows_of(S, W, T):
    out = []
    for i, (post, h, ans, c) in enumerate(S):
        if post in T:
            out += [(i, np.array(T[post][q][h]), v, np.array(W[post]["lik"][q][h], float), W[post]["questions"][q]["tags"][1]) for q, v in ans.items() if q < len(T[post]) and v < len(T[post][q][h])]
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--write", action="store_true"); ap.add_argument("--more", nargs="*", default=[]); a = ap.parse_args()
    d = Path(a.out) / "truth"; train, dev = X.load_split("v71"); Wt = {r["post"]: r for r in train}; Wd = {r["post"]: r for r in dev}; W = {**Wt, **Wd}
    T, bad = collect([(d / "second", "w?_out.json"), (d / "second/all", "ww*_out.json")], W); print(len(T), "worlds with second tables;", len(bad), "rejected", bad[:5])
    cal = json.load(open("data/belief/v73_calib.json")); St = [x for x in RF.labels(d, Wt) if x[3] >= 2]; Sd = [x for x in RF.labels(d, Wd) if x[3] >= 2]; Sda = RF.labels(d, Wd)
    At = rows_of(St, Wt, T); nrm = lambda x: x / x.sum()  # noqa: E731
    M = np.stack([[np.log2(nrm(x ** t)[v]) for _, x, v, _, _ in At] for t in GRID], 1); w = np.array([r[0] for r in At]); best = GRID[int(np.argmax(M.sum(0)))]; rng = np.random.default_rng(0); bs = []
    for _ in range(2000):
        cnt = np.bincount(rng.integers(0, len(St), len(St)), minlength=len(St))[w]; bs.append(GRID[int(np.argmax((M * cnt[:, None]).sum(0)))])
    res = {"worlds": len(T), "rejected": len(bad), "train_answers": len(At), "exponent": best, "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "prior": cal["prior"]}
    for name, S, Wx in (("train_clear", St, Wt), ("dev_clear", Sd, Wd), ("dev_all", Sda, Wd)):
        R = rows_of(S, Wx, T)
        if not R:
            continue
        v = {"first_stored": [np.log2(o[v]) for _, x, v, o, k in R], "first_calibrated": [np.log2(nrm(o ** cal["tiers"][k])[v]) for _, x, v, o, k in R],
             "second_as_written": [np.log2(x[v]) for _, x, v, o, k in R], "second_fitted": [np.log2(nrm(x ** best)[v]) for _, x, v, o, k in R]}
        v = {k: np.array(x) for k, x in v.items()}; dl = v["second_fitted"] - v["first_calibrated"]; b = dl[np.random.default_rng(1).integers(0, len(dl), (4000, len(dl)))].mean(1)
        res[name] = {"answers": len(R), **{k: round(float(x.mean()), 4) for k, x in v.items()}, "second_fitted_minus_first_calibrated": [round(float(dl.mean()), 4), round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]}
    print(json.dumps(res, indent=1)); json.dump(res, open(d / "tables2_fit.json", "w"), indent=1)
    if a.write:
        for dd in a.more:
            pass
        o = Path("data/belief/private/v73"); o.mkdir(parents=True, exist_ok=True); json.dump({"exponent": best, "prior": cal["prior"], "lik": T}, open(o / "tables2.json", "w")); print("wrote", o / "tables2.json")


if __name__ == "__main__":
    main()
