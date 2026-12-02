"""Bridge results split into information and question cost (REBUILD 22.34 ii for the written scenarios, xix for the real openings).

  python scripts/prelim/bridge_split.py BRIDGE.json [BRIDGE2.json ...]
Information gathered = J + 0.3 x questions (bits, of 1.585); share of the best plan = J / 1.285; first question; count reached. Means over worlds.
"""
import json
import sys

import numpy as np

LAM, BEST = 0.3, 1.285


def row(rows, w):
    J = np.mean([r[w + "_J"] for r in rows]); n = np.mean([r[w + "_n"] for r in rows])
    return {"J": round(float(J), 3), "share of the best plan": round(float(J / BEST), 2), "questions": round(float(n), 2), "information": round(float(J + LAM * n), 3), "cost": round(float(LAM * n), 3),
            "count first": round(float(np.mean([r[w + "_first"] == "count" for r in rows])), 2), "count reached": round(float(np.mean([r[w + "_asks_count"] for r in rows])), 2)}


if __name__ == "__main__":
    out = {}
    for f in sys.argv[1:]:
        for a, v in json.load(open(f))["arms"].items():
            out.setdefault("untrained", row(v["rows"], "untrained")); out[a] = row(v["rows"], "trained")
    for k, v in out.items():
        print(k, json.dumps(v))
    s = [out[a] for a in ("soft_d_anchor", "soft_d_anchor_s1", "soft_d_anchor_s2") if a in out]
    if len(s) == 3:
        print("soft seeds mean", json.dumps({k: round(float(np.mean([x[k] for x in s])), 3) for k in s[0]}))
