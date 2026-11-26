"""Environment v7.1: turn written worlds into records with exact values, apply the per-world gates, and report the
dataset checks (docs/BELIEF_REBUILD.md section 19).

Usage: PYTHONPATH=src python scripts/prelim/belief7_build.py WORLDS_JSONL OUT_DIR [--workers 4]
- Writes OUT_DIR/v7_{train,val,test}.jsonl (the v5 record format plus the written model, "hypotheses" and "lik", the
  tier "quota", and "stop_values": exact values of the variable-length task, belief_rl7.LAM and CAP),
  OUT_DIR/heldout.json and OUT_DIR/report.json.
- Held-out subreddits: belief_world7.HELD_OUT_SUBS (default_rng(7), 2 of the 12 subreddits, fixed 2026-11-11 before any
  v7.1 world was written). They are left out of training and form the unseen subset.
- Report: "counts" covers every split; every other statistic covers train and val only ("report_splits"). How many
  worlds pass each step; the world exponent and r1 / H0 by tier as written and after calibration (every calibrated
  world, kept or not); whether calibration keeps the writer's ordering of questions (mean Spearman, kept worlds); the
  spread of single-question information in kept worlds (by bin and by tier); diversity (share of worlds whose best first
  question is each type and tier); adaptivity in the two-question task and in the variable-length task (optimal number
  of questions, how often the cap binds, best fixed set, greedy, rules, asking the decisive question and stopping).
"""
import argparse
import json
import sys
import warnings
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from pals import belief_world7 as V7

LAM, CAP = 0.3, 4                       # = belief_rl7.LAM, CAP (no torch import here)
REPORT_SPLITS = ("train", "val")        # report statistics never use test worlds beyond counts
HELD_RULE = ("belief_world7.HELD_OUT_SUBS: numpy default_rng(7).choice(sorted 12 subreddits, 2, replace=False), "
             "fixed 2026-11-11 before any v7.1 world was written")


def one(r):
    """One written world -> (record or None, drop reasons, calibration stats or None)."""
    if r["errors"]:
        e = r["errors"][0]
        key = "not usable" if e.startswith("not usable") else "not asked" if e.startswith("not asked") else \
            ("missing" if r["world"] is None else "schema")
        return None, [key], None
    sid = int(r["sentence"]["id"], 16); bp = r["blueprint"]; tiers = [q["tier"] for q in r["world"]["questions"]]
    p, liks, _ = V7.parse(r["world"], bp); H0 = V7.H(p); written = [V7.info(p, L) / H0 for L in liks]
    liks, _, exps = V7.calibrate(p, liks, tiers, np.random.default_rng(sid + 2), n_base=bp.get("n_base")); cal = [V7.info(p, L) / H0 for L in liks]
    nd = [k for k, t in enumerate(tiers) if t not in ("decisive", "irrelevant")]
    st = {"split": r["sentence"]["split"], "tiers": tiers, "written": written, "calibrated": cal,
          "b": exps[nd[0]] if nd else 1.0, "best_nd_written": max((written[k] for k in nd), default=None)}
    ni = [k for k, t in enumerate(tiers) if t != "irrelevant"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                             # nan if one vector is constant
        st["order_rho"] = float(spearmanr([written[k] for k in ni], [cal[k] for k in ni]).statistic)
    v = V7.exact_values(p, liks); g = V7.gates(r["world"], p, liks, v, has_decisive=bp["quota"]["decisive"] == 1)
    if g:
        return None, [x.split(":")[0] for x in g], st
    rec = V7.record(r["sentence"], r["world"], bp, p, liks, v, np.random.default_rng(sid + 1))
    sp = V7.StopPlanner(np.array([h["prior"] for h in rec["hypotheses"]]), [np.array(L) for L in rec["lik"]], LAM, CAP)
    opt, gr = sp.run(sp.optimal), sp.run(sp.greedy); fx = sp.best_fixed_set(); types = [q["tags"][0] for q in rec["questions"]]
    rules = {}
    for t1, t2 in V7.RULES.values():
        seq = [types.index(t) for t in (t1, t2) if t in types]
        rules[f"{t1}_then_{t2}"] = sp.run(lambda h, s=seq: s[len(h)] if len(h) < len(s) else None)[0]
    dq = [i for i, q in enumerate(rec["questions"]) if q["tags"][1] == "decisive"]
    st["J_decisive_stop"] = sp.run(lambda h: None if h else dq[0])[0] if dq else None       # ask the decisive question, stop
    rec["stop_values"] = {"J_star": opt[0], "info_star": opt[1], "n_star": opt[2], "cap_star": opt[3], "J_greedy": gr[0],
                          "J_fixed": fx[0], "n_fixed": len(fx[1]), "J_rule": max(rules.values()), "lam": LAM, "cap": CAP}
    return rec, [], st


def _q(xs, nd=3):
    """Median and 10th / 90th percentiles."""
    return {"median": round(float(np.median(xs)), nd), "p10": round(float(np.percentile(xs, 10)), nd),
            "p90": round(float(np.percentile(xs, 90)), nd)}


def _mean(xs, nd=3):
    return round(float(np.mean(xs)), nd) if len(xs) else None


def _by_tier(pairs, f):
    """f of each tier's values, from (tier, value) pairs, in TIERS order; tiers with no values are left out."""
    return {t: f([v for tt, v in pairs if tt == t]) for t in V7.TIERS if any(tt == t for tt, _ in pairs)}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Environment v7.1: records with exact values, the gates and the dataset report.")
    ap.add_argument("worlds"); ap.add_argument("out_dir"); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in open(a.worlds)]
    if any(not isinstance(r["blueprint"], dict) or r["blueprint"].get("version") != "7.1" for r in rows):
        sys.exit("v7.1 worlds only (a blueprint dict with version 7.1)")
    if a.workers > 1:
        with Pool(a.workers) as pool:                  # each worker builds and frees one StopPlanner at a time
            res = pool.map(one, rows, chunksize=4)
    else:
        res = [one(r) for r in rows]
    fails = Counter(k for _, ks, _ in res for k in ks); allr = [x for x, _, _ in res if x is not None]
    held = list(V7.HELD_OUT_SUBS)
    (out / "heldout.json").write_text(json.dumps({"held_out_subreddits": held, "rule": HELD_RULE}, indent=1))
    recs = {"train": [], "val": [], "test": []}
    for x in allr:
        recs[x["split"]].append(x)
    for k, xs in recs.items():
        with open(out / f"v7_{k}.jsonl", "w") as f:
            for x in xs:
                f.write(json.dumps(x) + "\n")
    # every statistic below uses train and val worlds only
    ev = [(x, s) for x, _, s in res if x is not None and x["split"] in REPORT_SPLITS]; xs = [x for x, _ in ev]
    cal = [s for _, _, s in res if s is not None and s["split"] in REPORT_SPLITS]        # calibrated, kept or not
    by_dec = {}
    for r, (x, ks, _) in zip(rows, res):
        if r["sentence"]["split"] in REPORT_SPLITS:
            d = by_dec.setdefault(str(r["blueprint"]["quota"]["decisive"]), {"sentences": 0, "kept": 0, "dropped": Counter()})
            d["sentences"] += 1; d["kept"] += int(x is not None); d["dropped"].update(ks)
    wr = [(t, w) for s in cal for t, w in zip(s["tiers"], s["written"])]
    cr = [(t, c) for s in cal for t, c in zip(s["tiers"], s["calibrated"])]
    bs = [s["b"] for s in cal]; bnd = [s["best_nd_written"] for s in cal if s["best_nd_written"] is not None]
    rho = [s["order_rho"] for _, s in ev if not np.isnan(s["order_rho"])]               # kept worlds only
    frac = [(q["tags"][0], q["tags"][1], r1 / x["H0"]) for x in xs for q, r1 in zip(x["questions"], x["r1"])]
    best = [x["questions"][int(np.argmax(x["Q1"]))]["tags"] for x in xs]; dec = [x["quota"]["decisive"] == 1 for x in xs]
    sv = [x["stop_values"] for x in xs]; n = max(len(xs), 1)
    gap = np.array([1 - x["fixed"] / x["adaptive"] for x in xs]) if xs else np.array([0.0])
    tot = lambda k: float(np.sum([s[k] for s in sv]))  # noqa: E731
    share = lambda k: round(tot(k) / max(tot("J_star"), 1e-9), 4)  # noqa: E731
    cnt = lambda it: dict(Counter(it).most_common())  # noqa: E731
    jd = [(s["J_decisive_stop"], x["stop_values"]["J_star"]) for x, s in ev if s["J_decisive_stop"] is not None]
    jd = round(sum(j for j, _ in jd) / max(sum(s for _, s in jd), 1e-9), 4) if jd else None     # decisive, then stop / J*
    nq = {"with_decisive": _mean([s["n_star"] for s, d in zip(sv, dec) if d]),
          "without_decisive": _mean([s["n_star"] for s, d in zip(sv, dec) if not d])}
    report = {
        "report_splits": list(REPORT_SPLITS),
        "report_splits_note": "counts cover every split; every other statistic covers train and val worlds only",
        "counts": {"sentences": len(rows), "kept": len(allr), "by_split": {k: len(v) for k, v in recs.items()}, "dropped": dict(fails),
                   "held_out_subreddits": held, "train_without_held_out": sum(x["sub"] not in held for x in recs["train"])},
        "by_decisive": {k: dict(d, dropped=dict(d["dropped"])) for k, d in sorted(by_dec.items())},
        "calibrated_worlds": len(cal),
        "world_exponent": dict(_q(bs), share_at_EXP_HI=_mean([b >= V7.EXP_HI * (1 - 1e-6) for b in bs]),
                               share_at_EXP_LO=_mean([b <= V7.EXP_LO * (1 + 1e-6) for b in bs])) if bs else None,
        "written_r1_over_H0_by_tier_median": _by_tier(wr, lambda ws: round(float(np.median(ws)), 3)),
        "written_best_nondecisive_r1_over_H0_median": round(float(np.median(bnd)), 3) if bnd else None,
        "calibrated_r1_over_H0_by_tier_median": _by_tier(cr, lambda cs: round(float(np.median(cs)), 3)),
        "tier_order_kept": _mean(rho),
        "span_r1_over_H0": {"bins": list(V7.SPAN_BINS[:-1]), "share": (np.histogram([f for _, _, f in frac], bins=V7.SPAN_BINS)[0] / max(len(frac), 1)).round(3).tolist(),
                            "by_tier_mean": _by_tier([(tr, f) for _, tr, f in frac], _mean)},
        "diversity": {"best_first_type": cnt(t for t, _ in best), "best_first_tier": cnt(t for _, t in best),
                      "decisive_is_best_first_share": _mean([t == "decisive" for (_, t), d in zip(best, dec) if d]),
                      "largest_type_share": round(max(Counter(t for t, _ in best).values()) / n, 3) if best else None,
                      "domains": cnt(x["domain"] for x in xs), "subreddits": cnt(x["sub"] for x in xs),
                      "families": cnt(x["family"] for x in xs)},
        "two_questions": {"mean_J_star": _mean([x["adaptive"] for x in xs]), "mean_H0": _mean([x["H0"] for x in xs]),
                          "gap_mean": round(float(gap.mean()), 4), "gap_share_ge_10pct": round(float((gap >= 0.10).mean()), 3)},
        "variable_length": {"lam": LAM, "cap": CAP, "mean_questions_optimal": _mean([s["n_star"] for s in sv]),
                            "mean_questions_optimal_by_decisive": nq,
                            "cap_reached_optimal": _mean([s["cap_star"] for s in sv]),
                            "share_of_H0_resolved": round(tot("info_star") / max(float(np.sum([x["H0"] for x in xs])), 1e-9), 3),
                            "fixed_set_share": share("J_fixed"), "greedy_share": share("J_greedy"), "rule_share": share("J_rule"),
                            "decisive_then_stop_share": jd},
    }
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
