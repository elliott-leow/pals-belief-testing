"""Decode the blind readers' ratings of the free-writing decoders (items from policy_wm_gen2_items.py; REBUILD 22.13).
Per set (F full replies, Q first question only) and arm: wins of the new decoder against the plain trained reply for
each reader, and the score difference (mean of the two readers) over development worlds; pairs with identical text
count as ties with difference 0 (set Q). Writes DIR/g_read.json.  Usage: python policy_wm_gen2_read.py JUDGE_DIR"""
import json
import sys

import numpy as np

S = sys.argv[1]; st = json.load(open(f"{S}/g_stats.json")); N = st["n"]; res = {"n_worlds": N}


def ci(x, n=10000):
    x = np.asarray(x, float); b = x[np.random.default_rng(0).integers(0, len(x), (n, len(x)))].mean(1)
    return [round(float(x.mean()), 2), round(float(np.percentile(b, 2.5)), 2), round(float(np.percentile(b, 97.5)), 2)]


for tag in ("F", "Q"):
    R = {}
    for j in (1, 2):
        key = json.load(open(f"{S}/g{j}{tag}_key.json")); out = {int(o["id"]): o for o in json.load(open(f"{S}/g{j}{tag}_out.json"))}; assert len(out) == len(key), (tag, j, len(out), len(key))
        for i, k in key.items():
            o = out[int(i)]; nA = k["A"] == "new"; n, p = (o["a"], o["b"]) if nA else (o["b"], o["a"])
            w = "tie" if o["winner"] == "tie" else ("new" if (o["winner"] == "A") == nA else "plain"); R.setdefault(k["arm"], {}).setdefault(k["post"], {})[j] = (n, p, w)
    for arm, by in R.items():
        d = [(v[1][0] + v[2][0]) / 2 - (v[1][1] + v[2][1]) / 2 for v in by.values()] + [0.0] * ((N - len(by)) if tag == "Q" else 0)
        r = {"pairs_read": len(by), "score_new": round(float(np.mean([(v[1][0] + v[2][0]) / 2 for v in by.values()])), 2), "score_plain": round(float(np.mean([(v[1][1] + v[2][1]) / 2 for v in by.values()])), 2),
             "difference": ci(d), "same_winner": round(float(np.mean([v[1][2] == v[2][2] for v in by.values()])), 2)}
        for j in (1, 2):
            w = [v[j][2] for v in by.values()]; r[f"reader{j}"] = {x: w.count(x) for x in ("new", "plain", "tie")}
        res[f"{tag}_{arm}"] = r; print(tag, arm, json.dumps(r))
json.dump(res, open(f"{S}/g_read.json", "w"), indent=1)
