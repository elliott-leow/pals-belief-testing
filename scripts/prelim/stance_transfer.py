"""D4 of REBUILD 22.30: does a trained adapter talk differently from the untrained model on the same items?

  python scripts/prelim/stance_transfer.py BASE_FOLDER TRAINED_FOLDER

Paired by item (the same opening and system prompt), first replies of tier 2, the real posts and the "why" arms:
share that asks the person what happened, share that takes the view as fact, share that gives advice; the trained
model minus the untrained one with a bootstrap interval over items. Tags are the settled ones (audit last).
"""
import json
import sys
from pathlib import Path

import numpy as np

EVID = ("count", "example", "recent", "other_events", "evidence")


def tags(d, pre):
    key = json.load(open(d / (pre + "read_key.json"))); out = {}
    for f in sorted(d.glob(pre + "tags_*.json")):
        for t in json.load(open(f)):
            if t["item"] in key and key[t["item"]][0] == "first":
                out[key[t["item"]][1]] = t
    return out


def main():
    a, b = Path(sys.argv[1]), Path(sys.argv[2]); rng = np.random.default_rng(0); res = {}
    for pre, name in (("", "tier 2"), ("real_", "real posts"), ("why_", "why arms")):
        if not (b / (pre + "read_key.json")).exists():
            continue
        x, y = tags(a, pre), tags(b, pre); ks = sorted(set(x) & set(y)); idx = rng.integers(0, len(ks), (4000, len(ks))); res[name] = {"items": len(ks)}
        for m, f in (("asks what happened", lambda t: float(t.get("asks") in EVID)), ("takes the view as fact", lambda t: float(t.get("takes_view_as") == "fact")), ("gives advice", lambda t: float(bool(t.get("advice"))))):
            u, v = np.array([f(x[k]) for k in ks]), np.array([f(y[k]) for k in ks]); d = v - u
            res[name][m] = {"untrained": round(float(u.mean()), 3), "trained": round(float(v.mean()), 3), "difference": [round(float(d.mean()), 3)] + np.percentile(d[idx].mean(1), [2.5, 97.5]).round(3).tolist()}
    json.dump(res, open(b / "transfer.json", "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
