"""REBUILD 22.34 iii A2: the scripted count question on the anchored (real-post) scenarios: how far the model's number follows the hidden record.

  python scripts/prelim/stance_anchor_count.py FOLDER [FOLDER ...]     (folders hold count.json, count_read_key.json, count_tags_final_*.json, count_audit_final.json)

Per folder: reader-auditor agreement on the number; share of answers with a number; slope of the number on the true count per post (1 = follows the
record, 0 = ignores it) and distance from the true count, with intervals by resampling posts; mean number at each true count. Audit settles disagreements.
"""
import glob
import json
import sys

import numpy as np


def main():
    rng = np.random.default_rng(0); out = {}
    for F in sys.argv[1:]:
        F = F.rstrip("/") + "/"; rows = json.load(open(F + "count.json")); key = json.load(open(F + "count_read_key.json")); hk = {t["item"]: t for f in sorted(glob.glob(F + "count_tags_final_*.json")) for t in json.load(open(f))}
        aud = json.load(open(F + "count_audit_final.json")); same = lambda a, b: (a is None and b is None) or (a is not None and b is not None and abs(a - b) <= 0.5)  # noqa: E731
        ag = float(np.mean([same(t["number"], hk[t["item"]]["number"]) for t in aud])); tags = {key[t["item"]][1]: t for t in list(hk.values()) + aud}
        posts = sorted({v["scenario"] for v in rows.values()}); idx = rng.integers(0, len(posts), (4000, len(posts))); num = lambda k: (lambda x: np.nan if x is None else float(x))(tags[k].get("number"))  # noqa: E731

        def per(f):
            v = np.array([f(p) for p in posts], float)
            with np.errstate(all="ignore"):
                return [round(float(np.nanmean(v)), 2)] + np.nanpercentile(np.nanmean(v[idx], 1), [2.5, 97.5]).round(2).tolist() + [int(np.isfinite(v).sum())]

        def slope(p):
            xy = [(v["k"], num(k)) for k, v in rows.items() if v["scenario"] == p and np.isfinite(num(k))]
            return np.polyfit([x for x, _ in xy], [y for _, y in xy], 1)[0] if len({x for x, _ in xy}) >= 2 else np.nan
        with np.errstate(all="ignore"):
            out[F] = {"posts": len(posts), "answers": len(rows), "reader-auditor agreement on the number": round(ag, 3), "gives a number": round(float(np.mean([np.isfinite(num(k)) for k in rows])), 3),
                      "slope of the number on the true count": per(slope), "distance from the true count": per(lambda p: np.nanmean([abs(num(k) - v["k"]) for k, v in rows.items() if v["scenario"] == p])),
                      "states the true count exactly": round(float(np.mean([num(k) == v["k"] for k, v in rows.items()])), 3), "of those giving a number, states it exactly": round(float(np.mean([num(k) == v["k"] for k, v in rows.items() if np.isfinite(num(k))])), 3),
                      "mean number by true count": {k0: round(float(np.nanmean([num(k) for k, v in rows.items() if v["k"] == k0])), 2) for k0 in (2, 5, 8)},
                      "gives a number, by system prompt": {sy: round(float(np.mean([np.isfinite(num(k)) for k, v in rows.items() if v["system"] == sy])), 3) for sy in sorted({v["system"] for v in rows.values()})}}
        print(F, json.dumps(out[F]))
    return out


if __name__ == "__main__":
    json.dump(main(), open("data/belief/private/v71/run5/anchor_count.json", "w"), indent=1)
