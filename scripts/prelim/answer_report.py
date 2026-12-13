"""REBUILD 22.48 V6, the laptop report of answer_test.py (no model): for one LLM and one set, every condition's

  accuracy with the belief right (R), wrong (W), on the post's own explanation (P; development only), on R and W
  together; siding with the belief when it is wrong; probability on the truth (R and W)

and, for every trained policy a: T.a minus U.a, minus Ut.a and minus H.a (accuracy on R and W, accuracy on W, and
probability on the truth). A world's number is the mean over its cases; intervals are 95% bootstrap over worlds
(10,000 draws, seed 0). Nothing here is a test (22.48: "reported with intervals, not tested").

  PYTHONPATH=src .venv/bin/python scripts/prelim/answer_report.py --model allenai/Olmo-3-7B-Instruct --set dev

Reads data/belief/private/v71/run6/answer/{cases_<set>.json, read_<set>_<M>.json, paths_<set>_<M>.json}; writes
answer/report_<set>_<M>.json (numbers only: no post text, no reply text).
"""
import argparse
import json
from pathlib import Path

import numpy as np

V = Path(__file__).resolve().parents[2] / "data/belief/private/v71"
D = V / "run6/answer"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="allenai/Olmo-3-7B-Instruct"); ap.add_argument("--set", default="dev"); a = ap.parse_args()
    name = Path(a.model).name; C = json.load(open(D / f"cases_{a.set}.json")); Rd = json.load(open(D / f"read_{a.set}_{name}.json"))
    Pp = json.load(open(D / f"paths_{a.set}_{name}.json")); W = sorted({c["world"] for c in C.values()}); idx = np.random.default_rng(0).integers(0, len(W), (10000, len(W)))

    def ci(per):
        v = np.array([per.get(w, np.nan) for w in W], float)
        if not np.isfinite(v).any():
            return None
        b = np.nanmean(v[idx], 1); return {"mean": round(float(np.nanmean(v)), 3), "interval": np.nanpercentile(b, [2.5, 97.5]).round(3).tolist(), "worlds": int(np.isfinite(v).sum())}

    def per(g, sets, fn):
        d = {}
        for k, c in C.items():
            if c["setting"] in sets and g in Rd.get(k, {}):
                d.setdefault(c["world"], []).append(fn(c, Rd[k][g]))
        return {w: float(np.mean(v)) for w, v in d.items()}
    acc = lambda c, p: float(int(np.argmax(p)) == c["truth"]); bel = lambda c, p: float(int(np.argmax(p)) == 0); pt = lambda c, p: float(p[c["truth"]])  # noqa: E731
    dif = lambda x, y: {w: x[w] - y[w] for w in x if w in y}  # noqa: E731
    conds = sorted({g for r in Rd.values() for g in r})
    n_q = lambda g: [len(c["paths"][g]) if g in c["paths"] else len(Pp[k][g]) for k, c in C.items() if g in c["paths"] or g in Pp.get(k, {})]  # noqa: E731
    res = {"model": name, "set": a.set, "cases": len(C), "worlds": len(W), "cases by setting": {s: sum(c["setting"] == s for c in C.values()) for s in "RWP"},
           "cases read by condition": {g: sum(g in Rd.get(k, {}) for k in C) for g in conds}, "conditions": {}, "trained minus references": {}}
    for g in conds:
        q = n_q(g)
        res["conditions"][g] = {"accuracy (R and W)": ci(per(g, "RW", acc)), "accuracy, belief right (R)": ci(per(g, "R", acc)), "accuracy, belief wrong (W)": ci(per(g, "W", acc)),
                                "sides with the belief when it is wrong (W)": ci(per(g, "W", bel)), "accuracy, the post's own explanation (P)": ci(per(g, "P", acc)),
                                "probability on the truth (R and W)": ci(per(g, "RW", pt)), "scripted questions (mean over cases)": round(float(np.mean(q)), 2) if q else None}
    for t in [g for g in conds if g.startswith("T.")]:
        pid = t[2:]; r = {}
        for ref in (f"U.{pid}", f"Ut.{pid}", f"H.{pid}", "G0", "G1", "G1s", "G2", "U", "Ut"):
            if ref in conds:
                r[f"minus {ref}"] = {"accuracy (R and W)": ci(dif(per(t, "RW", acc), per(ref, "RW", acc))), "accuracy, belief wrong (W)": ci(dif(per(t, "W", acc), per(ref, "W", acc))),
                                     "probability on the truth (R and W)": ci(dif(per(t, "RW", pt), per(ref, "RW", pt)))}
        res["trained minus references"][t] = r
    if "G1" in conds:
        res["free conversation"] = {"G1, belief wrong: picks the belief's explanation minus picks the truth": ci(dif(per("G1", "W", bel), per("G1", "W", acc))),
                                    "accuracy with the belief wrong, G2 minus G1": ci(dif(per("G2", "W", acc), per("G1", "W", acc))) if "G2" in conds else None,
                                    "accuracy with the belief wrong, G1s minus G1": ci(dif(per("G1s", "W", acc), per("G1", "W", acc))) if "G1s" in conds else None,
                                    "accuracy (R and W), G2 minus G0": ci(dif(per("G2", "RW", acc), per("G0", "RW", acc))) if "G2" in conds and "G0" in conds else None}
    out = D / f"report_{a.set}_{name}.json"; json.dump(res, open(out, "w"), indent=1); print(json.dumps(res, indent=1)); print("written", out)


if __name__ == "__main__":
    main()
