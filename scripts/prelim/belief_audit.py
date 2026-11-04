"""Stratified Opus audit of the Haiku grounding tags (docs/BELIEF_RL_PLAN.md section 4). No LLM here.
  select: disjoint strata from Haiku's labels, in priority order good_time, bad_time, any B/G frequency sentence, rest;
          up to 40 posts from each; weight = stratum size / posts sampled. Writes the audit ids and weights.
  score:  weighted Cohen's kappa per check with a 95% bootstrap interval (resampling within strata).
Usage: belief_audit.py select <haiku.json> <out_prefix> | belief_audit.py score <haiku.json> <opus.json> <out_prefix>"""
import json
import sys

import numpy as np

STRATA = ("good_time", "bad_time", "freq", "rest")


def stratum(rec):
    if rec["good_time"] not in (-1, None):
        return "good_time"
    if rec["bad_time"] not in (-1, None):
        return "bad_time"
    if any(v in ("B", "G") for v in rec["A"].values()):
        return "freq"
    return "rest"


def wkappa(a, b, w):
    a = np.asarray(a); b = np.asarray(b); w = np.asarray(w, float); w = w / w.sum(); po = w[a == b].sum()
    pe = sum(w[a == v].sum() * w[b == v].sum() for v in set(a.tolist()) | set(b.tolist())); return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def check_vectors(ids, H, O, wt, key):
    if key == "A":
        a, b, w = [], [], []
        for i in ids:
            for s in O[i]["A"]:
                a.append(H[i]["A"].get(s, "?")); b.append(O[i]["A"][s]); w.append(wt[i])
        return a, b, w
    return [H[i][key] not in (-1, None) for i in ids], [O[i][key] not in (-1, None) for i in ids], [wt[i] for i in ids]


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "select":
        H = json.load(open(sys.argv[2])); pre = sys.argv[3]; r = np.random.default_rng(31); groups = {s: [i for i in sorted(H) if stratum(H[i]) == s] for s in STRATA}; pick, wt, st = [], {}, {}
        for s, g in groups.items():
            take = [str(x) for x in r.choice(g, min(40, len(g)), replace=False)] if g else []
            for i in take:
                pick.append(i); wt[i] = len(g) / len(take); st[i] = s
        json.dump(pick, open(f"{pre}_ids.json", "w")); json.dump({"weight": wt, "stratum": st, "sizes": {s: len(g) for s, g in groups.items()}}, open(f"{pre}_design.json", "w"))
        print("stratum sizes", {s: len(g) for s, g in groups.items()}, "audit posts", len(pick))
    else:
        H = json.load(open(sys.argv[2])); O = json.load(open(sys.argv[3])); D = json.load(open(f"{sys.argv[4]}_design.json")); wt = D["weight"]; st = D["stratum"]
        ids = [i for i in wt if i in H and i in O]; r = np.random.default_rng(0); res = {}
        for key in ("A", "bad_time", "good_time"):
            k = wkappa(*check_vectors(ids, H, O, wt, key)); bs = []
            for _ in range(1000):
                samp = [x for s in STRATA for x in (lambda g: list(r.choice(g, len(g), replace=True)) if g else [])([i for i in ids if st[i] == s])]
                bs.append(wkappa(*check_vectors(samp, H, O, wt, key)))
            lo, hi = np.nanpercentile(bs, [2.5, 97.5]); ok = k >= 0.80 and lo >= 0.65; res[key] = {"kappa": k, "lo": lo, "hi": hi, "use": bool(ok)}
            print(f"{key}: weighted kappa {k:.3f} [{lo:.3f}, {hi:.3f}] -> {'USE' if ok else 'NOT USED (becomes a tested range)'}")
        json.dump(res, open(f"{sys.argv[4]}_result.json", "w"))
