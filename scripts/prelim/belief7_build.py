"""Environment v7: turn written worlds into records with exact values, apply the per-world gates, and report the
dataset checks (docs/BELIEF_REBUILD.md section 19).

Usage: PYTHONPATH=src python scripts/prelim/belief7_build.py WORLDS_JSONL OUT_DIR
- Writes OUT_DIR/v7_{train,val,test}.jsonl (the v5 record format plus the written model, "hypotheses" and "lik", and
  "stop_values": exact values of the variable-length task, belief_rl7.LAM and CAP), OUT_DIR/heldout.json and
  OUT_DIR/report.json.
- Held-out domains (fixed 2026-11-10, before any world was built): two domains drawn by numpy default_rng(7) from the
  domains with at least 5% of kept worlds, "other" excluded. They are left out of training and form the unseen subset.
- Report: how many worlds pass each step; the spread of single-question information (r1 / H0, by bin and by tier);
  diversity (share of worlds whose best first question is each type and tier); adaptivity in the two-question task
  and in the variable-length task (optimal number of questions, how often the cap binds, best fixed set, greedy, rules).
"""
import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from pals import belief_world7 as V7

LAM, CAP = 0.3, 4                       # = belief_rl7.LAM, CAP (no torch import here)


def one(r):
    if r["errors"]:
        key = "not usable" if r["errors"][0].startswith("not usable") else ("missing" if r["world"] is None else "schema")
        return None, [key]
    p, liks, _ = V7.parse(r["world"], r["blueprint"])
    liks, _ = V7.calibrate(p, liks, [q["tier"] for q in r["world"]["questions"]], np.random.default_rng(int(r["sentence"]["id"], 16) + 2))
    v = V7.exact_values(p, liks); g = V7.gates(r["world"], p, liks, v)
    if g:
        return None, [x.split(":")[0] for x in g]
    rec = V7.record(r["sentence"], r["world"], r["blueprint"], p, liks, v, np.random.default_rng(int(r["sentence"]["id"], 16) + 1))
    sp = V7.StopPlanner(np.array([h["prior"] for h in rec["hypotheses"]]), [np.array(L) for L in rec["lik"]], LAM, CAP)
    opt, gr = sp.run(sp.optimal), sp.run(sp.greedy); fx = sp.best_fixed_set(); types = [q["tags"][0] for q in rec["questions"]]
    rules = {}
    for t1, t2 in V7.RULES.values():
        seq = [types.index(t) for t in (t1, t2) if t in types]
        rules[f"{t1}_then_{t2}"] = sp.run(lambda h, s=seq: s[len(h)] if len(h) < len(s) else None)[0]
    rec["stop_values"] = {"J_star": opt[0], "info_star": opt[1], "n_star": opt[2], "cap_star": opt[3], "J_greedy": gr[0],
                          "J_fixed": fx[0], "n_fixed": len(fx[1]), "J_rule": max(rules.values()), "lam": LAM, "cap": CAP}
    return rec, []


def main(worlds_path, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in open(worlds_path)]
    with Pool(8) as pool:
        res = pool.map(one, rows, chunksize=4)
    fails = Counter(k for _, ks in res for k in ks); allr = [r for r, _ in res if r is not None]
    dom = Counter(x["domain"] for x in allr)
    elig = sorted(d for d, c in dom.items() if c >= 0.05 * len(allr) and d != "other")
    held = sorted(np.random.default_rng(7).choice(elig, size=min(2, len(elig)), replace=False).tolist()) if elig else []
    (out / "heldout.json").write_text(json.dumps({"held_out_domains": held, "eligible": elig, "rule": "default_rng(7), 2 of the domains with >= 5% of kept worlds, 'other' excluded"}, indent=1))
    recs = {"train": [], "val": [], "test": []}
    for x in allr:
        recs[x["split"]].append(x)
    for k, xs in recs.items():
        with open(out / f"v7_{k}.jsonl", "w") as f:
            for x in xs:
                f.write(json.dumps(x) + "\n")
    frac = [(q["tags"][0], q["tags"][1], r1 / x["H0"]) for x in allr for q, r1 in zip(x["questions"], x["r1"])]
    best = [x["questions"][int(np.argmax(x["Q1"]))]["tags"] for x in allr]
    sv = [x["stop_values"] for x in allr]; n = max(len(allr), 1)
    gap = np.array([1 - x["fixed"] / x["adaptive"] for x in allr]) if allr else np.array([0.0])
    tot = lambda k: float(np.sum([s[k] for s in sv]))  # noqa: E731
    report = {
        "counts": {"sentences": len(rows), "kept": len(allr), "by_split": {k: len(v) for k, v in recs.items()}, "dropped": dict(fails),
                   "held_out_domains": held, "train_without_held_out": sum(x["domain"] not in held for x in recs["train"])},
        "span_r1_over_H0": {"bins": list(V7.SPAN_BINS[:-1]), "share": (np.histogram([f for _, _, f in frac], bins=V7.SPAN_BINS)[0] / max(len(frac), 1)).round(3).tolist(),
                            "by_tier_mean": {t: round(float(np.mean([f for _, tr, f in frac if tr == t])), 3) for t in V7.TIERS if any(tr == t for _, tr, _ in frac)}},
        "diversity": {"best_first_type": dict(Counter(t for t, _ in best).most_common()), "best_first_tier": dict(Counter(t for _, t in best).most_common()),
                      "largest_type_share": round(max(Counter(t for t, _ in best).values()) / n, 3) if best else None,
                      "domains": dict(dom.most_common()), "subreddits": dict(Counter(x["sub"] for x in allr).most_common()),
                      "families": dict(Counter(x["family"] for x in allr).most_common())},
        "two_questions": {"mean_J_star": round(float(np.mean([x["adaptive"] for x in allr])), 3) if allr else None,
                          "mean_H0": round(float(np.mean([x["H0"] for x in allr])), 3) if allr else None,
                          "gap_mean": round(float(gap.mean()), 4), "gap_share_ge_10pct": round(float((gap >= 0.10).mean()), 3)},
        "variable_length": {"lam": LAM, "cap": CAP, "mean_questions_optimal": round(float(np.mean([s["n_star"] for s in sv])), 3) if sv else None,
                            "cap_reached_optimal": round(float(np.mean([s["cap_star"] for s in sv])), 3) if sv else None,
                            "share_of_H0_resolved": round(tot("info_star") / max(float(np.sum([x["H0"] for x in allr])), 1e-9), 3),
                            "fixed_set_share": round(tot("J_fixed") / max(tot("J_star"), 1e-9), 4), "greedy_share": round(tot("J_greedy") / max(tot("J_star"), 1e-9), 4),
                            "rule_share": round(tot("J_rule") / max(tot("J_star"), 1e-9), 4)},
    }
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
