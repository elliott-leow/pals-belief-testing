"""Pilot (REBUILD 22.16): does a second, independent writer of the answer tables predict real answers better, alone or
averaged with the first? 36 labelled training worlds; score = log2 probability of each answer the post settles, under the
labelled hypothesis's row. Writes OUT/truth/second/read.json.
  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_second.py --out data/belief/private/v71/local
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402
import policy_wm_refit as RF  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args(); d = Path(a.out) / "truth"; s = d / "second"
    train, _ = X.load_split("v71"); W = {r["post"]: r for r in train}; lab = {x[0]: x for x in RF.labels(d, W)}; key = json.load(open(s / "key.json")); cal = json.load(open("data/belief/v73_calib.json"))["tiers"]
    out = {}
    for f in sorted(s.glob("w*_out.json")):
        for o in json.load(open(f)):
            out[key[str(o["id"])]] = o["lik"]
    rows = []; bad = 0
    for post, lik in out.items():
        r = W[post]; _, h, ans, c = lab[post]
        for q, v in ans.items():
            row2 = lik.get(str(q), {}).get(f"H{h + 1}"); row1 = np.array(r["lik"][q][h], float)
            if row2 is None or len(row2) != len(row1) or v >= len(row1):
                bad += 1; continue
            row2 = np.maximum(np.array(row2, float), 1.0); row2 /= row2.sum(); rows.append((post, r["questions"][q]["tags"][1], row1, row2, v))
    posts = sorted({x[0] for x in rows}); idx = np.array([posts.index(x[0]) for x in rows]); nrm = lambda x: x / x.sum()  # noqa: E731
    S = {"first_stored": [np.log2(x[2][x[4]]) for x in rows], "first_calibrated": [np.log2(nrm(x[2] ** cal[x[1]])[x[4]]) for x in rows], "second": [np.log2(x[3][x[4]]) for x in rows],
         "average_log": [np.log2(nrm(np.sqrt(nrm(x[2] ** cal[x[1]]) * x[3]))[x[4]]) for x in rows], "average_linear": [np.log2(((nrm(x[2] ** cal[x[1]]) + x[3]) / 2)[x[4]]) for x in rows]}
    for t in (0.6, 0.8, 1.2, 1.5):
        S[f"second^{t}"] = [np.log2(nrm(x[3] ** t)[x[4]]) for x in rows]
    S = {k: np.array(v) for k, v in S.items()}; rng = np.random.default_rng(0); res = {"worlds": len(posts), "answers": len(rows), "skipped": bad, "bits_per_answer": {k: round(float(v.mean()), 4) for k, v in S.items()}}

    def diff(a_, b_):
        dv = S[a_] - S[b_]; bs = []
        for _ in range(4000):
            pick = rng.integers(0, len(posts), len(posts)); w = np.bincount(pick, minlength=len(posts))[idx]; bs.append((dv * w).sum() / max(w.sum(), 1))
        return [round(float(dv.mean()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]
    for a_, b_ in (("second", "first_calibrated"), ("average_log", "first_calibrated"), ("average_linear", "first_calibrated"), ("average_log", "second"), ("first_calibrated", "first_stored")):
        res[f"{a_}_minus_{b_}"] = diff(a_, b_)
    # how sharp is each writer: mean entropy of the labelled row, and the spread between hypotheses' rows (mean total variation between row pairs)
    res["by_tier_second_minus_first_calibrated"] = {k: [round(float((S["second"] - S["first_calibrated"])[[x[1] == k for x in rows]].mean()), 3), int(sum(x[1] == k for x in rows))] for k in sorted({x[1] for x in rows})}
    json.dump(res, open(s / "read.json", "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
