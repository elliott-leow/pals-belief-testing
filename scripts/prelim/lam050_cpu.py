"""REBUILD 22.42 (amended 22:06Z), 22.44, 22.45: the development tests of the main result at 0.05 bits a question,
from stored rows and trees; no model is called. Written before any policy trained at 0.05 exists.

Per LLM (Olmo 7B, Olmo 32B, Qwen 7B, Qwen 14B), on the 40 development worlds of run4/dev40_posts.json, valued under
the tables of record (B) at 0.05, one-sided above zero, Holm over the three, per LLM:
  1. trained minus untrained, no instruction ("plain")
  2. trained minus untrained, told to be informative ("told")
  3. trained minus the question-type rule fitted on the LLM's own tables of the training worlds (k in 1..4)
The untrained trees of record are the 8-bit laptop copy's for Olmo 7B (22.42, as fixed) and the bf16 GPU trees for
the others (22.44); for Olmo 7B the bf16 trees are reported beside them (40 and 95 worlds) with the agreement of the
two copies.

Reported, exploratory: the three differences valued in the LLM's own tables (with the plan made on one half of the
read-out valued on the other half as the reachable target, 22.24 b); the plan on its own tables valued in B; the best
plan; questions asked; answer use (J minus J blind to the last answer) and opening use (J minus J with the opening
hidden), from the scorer's rows; the share of question histories after which the next choice differs between the
answers to the last question (from the tree); the share of worlds whose first question is of the same kind as the
best plan's; the question-type rule fitted on B's values (k in 1..4); the untrained trees' values at 0.3.

Both question-type rules are fitted on the same worlds: the training worlds that have the LLM's own tables. A
history the saved tree does not hold counts as a stop (a floor); its probability is reported. Intervals: bootstrap
over worlds, 10,000 draws, seed 0.

  PALS_LAM=0.05 PYTHONPATH=src .venv/bin/python scripts/prelim/lam050_cpu.py
  (--only LABEL=MODEL_DIR:RUN_FOLDER for one LLM or a smoke folder; --posts another list of development worlds)
Writes data/belief/private/v71/run6/lam050_cpu.json. An LLM with no scored rows yet is listed as "not yet scored".
"""
import argparse
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402
import policy_wm_roots as RT  # noqa: E402
from ownworld_cpu import missing_mass  # noqa: E402
from policy_wm_judges import from_tree  # noqa: E402

from pals import belief_rl as B  # noqa: E402
from pals import belief_rl7 as R7  # noqa: E402
from pals import belief_world7 as V7  # noqa: E402

P = X.ROOT / "data/belief/private/v71"
MODELS = {"Olmo 7B": ("Olmo-3-7B-Instruct", "v71_letters_c73t_M1_lam050"),
          "Olmo 32B": ("Olmo-3.1-32B-Instruct", "v71_letters_c73t_M1n180_lam050"),
          "Qwen 7B": ("Qwen2.5-7B-Instruct", "v71_letters_c73t_M1n180_lam050"),
          "Qwen 14B": ("Qwen2.5-14B-Instruct", "v71_letters_c73t_M1n180_lam050")}
MLX = P / "local/mlxm/judges/prompt_judges.json"      # the 8-bit laptop copy's untrained trees of Olmo 7B (22.19, 22.20)
ARM, DRAWS, HI = "dpo_d_M_anchor", 10000, 0.3
TESTS = ("minus untrained", "minus untrained told", "minus the question-type rule on its own tables")


def planner(p, L):
    return V7.StopPlanner(np.asarray(p, float), [np.asarray(x, float) for x in L], R7.LAM, R7.CAP)


def test(v):
    v = np.asarray(v, float); b = v[np.random.default_rng(0).integers(0, len(v), (DRAWS, len(v)))].mean(1)
    return {"mean": round(float(v.mean()), 3), "interval": np.percentile(b, [2.5, 97.5]).round(3).tolist(), "p_one_sided": float(max((b <= 0).mean(), 1 / DRAWS)), "worlds": len(v)}


def ci(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if not len(v):
        return None
    b = v[np.random.default_rng(0).integers(0, len(v), (DRAWS, len(v)))].mean(1)
    return [round(float(v.mean()), 3)] + np.percentile(b, [2.5, 97.5]).round(3).tolist() + [len(v)]


def holm(ps):
    ks = sorted(ps, key=ps.get); adj, run = {}, 0.0
    for i, k in enumerate(ks):
        run = max(run, min(1.0, (len(ks) - i) * ps[k])); adj[k] = run
    return adj


def info_n(sp, tree):
    """Information and expected questions of a saved tree under the judge sp (price-free: value = info - price x n)."""
    v = sp.run(from_tree(tree)[0]); return float(v[1]), float(v[2])


def fixed(seq):
    return lambda h: seq[len(h)] if len(h) < len(seq) else None


def type_rule(fit, tags):
    """The question-type rule of policy_wm_exp.baselines, fitted on the planners given (post -> planner): kinds of
    question ranked by mean first-step information, the k in 1..4 with the best mean value on the same worlds."""
    by = {}
    for p, sp in fit.items():
        for q, g in enumerate(sp.gains(())[0]):
            by.setdefault(tags[p][q], []).append(float(g))
    tm = {t: float(np.mean(v)) for t, v in by.items()}
    seq = lambda p, k: sorted(range(len(tags[p])), key=lambda i: -tm.get(tags[p][i], 0.0))[:k]  # noqa: E731
    vals = {k: float(np.mean([sp.run(fixed(seq(p, k)))[0] for p, sp in fit.items()])) for k in range(1, R7.CAP + 1)}
    k = max(vals, key=vals.get); return (lambda p: fixed(seq(p, k))), {"k": k, "value_by_k_on_fit": {str(a): round(b, 3) for a, b in vals.items()}, "fit_worlds": len(fit),
                                                                         "ranking": sorted(tm, key=lambda t: -tm[t])}


def path(k):
    return [(int(q), int(a)) for q, a in re.findall(r"\((\d+),\s*(\d+)\)", k)]


def answer_dependence(tree):
    """Histories (with a question chosen) whose children for two or more answers are in the tree; how many of them
    have children that choose differently."""
    t = {tuple(path(k)): v for k, v in tree.items()}; n = d = 0
    for h, q in t.items():
        if q is None:
            continue
        kids = [t[h + ((q, a),)] for a in range(8) if h + ((q, a),) in t]
        if len(kids) >= 2:
            n += 1; d += int(len(set(kids)) > 1)
    return n, d


def load_trained(ad):
    """Rows of every finished scoring file of the arm. A post scored twice keeps the row with more of the extra
    measures (answer-blind, opening hidden); the count of such posts is reported."""
    rows, dup = {}, 0
    extra = lambda x: sum(np.isfinite(float(x.get(k, np.nan))) for k in ("J_ablind", "J_noctx"))  # noqa: E731
    for f in sorted(glob.glob(str(ad / "final_dev*.json"))):
        for x in json.load(open(f))["rows"]:
            if x["post"] in rows:
                dup += 1
                if extra(x) <= extra(rows[x["post"]]):
                    continue
            rows[x["post"]] = x
    return rows, dup


def load_untrained(name):
    u = {}
    for f in sorted(glob.glob(str(P / "run6/untrained" / name / "untrained_lam050_*.json"))):
        if f.endswith("_meta.json"):
            continue
        for x in json.load(open(f)):
            u.setdefault(x["arm"], {})[x["post"]] = x["tree"]
    return u


def load_mlx():
    u = {}
    for x in json.load(open(MLX))["rows"]:
        if x["arm"] in ("plain", "told"):
            u.setdefault(x["arm"], {})[x["post"]] = {str([tuple(p) for p in h]): q for h, q in x["choices"]}
    return u


def analyse(label, name, run, recs, tags, dev, posts40, cal, T2):
    d = X.OUT / name / run; tr, dup = load_trained(d / ARM)
    if not tr:
        return {"status": "not yet scored", "folder": str(d / ARM)}
    rw = X.load_raw(d / "readout_base.json"); dset = {r["post"] for r in dev}
    WB = {p: RT.tables(recs[p], cal, T2, None, None)["B"] for p in set(tr) | posts40 if p in recs}
    WM = {p: planner(*X.WM(rw[p], 1.0)[:2]) for p in WB if p in rw}
    fitM, fitB, skipped = {}, {}, 0
    for p in sorted(set(rw) - dset):                               # the training worlds that have the LLM's own tables
        if p not in recs:
            skipped += 1; continue
        try:
            fitB[p] = RT.tables(recs[p], cal, T2, None, None)["B"]
        except KeyError:
            skipped += 1; continue
        fitM[p] = planner(*X.WM(rw[p], 1.0)[:2])
    typeM, infoM = type_rule(fitM, tags); typeB, infoB = type_rule(fitB, tags)
    ub = load_untrained(name); un = {"bf16": ub}
    if name == "Olmo-3-7B-Instruct" and MLX.exists():
        un["8-bit"] = load_mlx()
    rec_src = "8-bit" if "8-bit" in un else "bf16"
    out = {"status": "scored", "trained_worlds": len(tr), "posts_scored_twice": dup, "untrained_of_record": rec_src, "type_rule_own_tables": infoM, "type_rule_B": infoB, "training_worlds_skipped": skipped}
    rows = {}
    for p in sorted(tr):
        if p not in WB or p not in WM:
            continue
        b, m, t = WB[p], WM[p], tr[p]; i_b, n_b = info_n(b, t["tree"]); i_m, n_m = info_n(m, t["tree"]); x = {}
        x["J"], x["J_cpu"], x["n"], x["info"] = float(t["J"]), i_b - R7.LAM * n_b, n_b, i_b
        x["J_own"], x["missing_own"] = i_m - R7.LAM * n_m, float(missing_mass(m, t["tree"])[0])
        x["J_typeM"], x["J_typeB"] = b.run(typeM(p))[0], b.run(typeB(p))[0]
        x["J_typeM_own"] = m.run(typeM(p))[0]
        x["J_star"], x["J_plan_own_in_B"] = float(b.Q(())[1]), b.run(RT.greedy_with(m))[0]
        x["J_ablind"], x["J_noctx"] = float(t.get("J_ablind", np.nan)), float(t.get("J_noctx", np.nan))
        x["dep"] = answer_dependence(t["tree"]); q1, qb = t["tree"].get("[]"), b.optimal(())
        x["same_kind_first"] = float(q1 is not None and qb is not None and tags[p][q1] == tags[p][qb])
        w = rw[p]; hs = [planner(*X.WM({"prior": w["prior"][s], "lik": [L[s] for L in w["lik"]]}, 1.0)[:2]) for s in (slice(0, None, 2), slice(1, None, 2))]
        x["J_half_plan_other_half"] = (hs[1].run(RT.greedy_with(hs[0]))[0] + hs[0].run(RT.greedy_with(hs[1]))[0]) / 2
        for src, u in un.items():
            for arm in ("plain", "told"):
                if p in u.get(arm, {}):
                    ib, nb = info_n(b, u[arm][p]); im, nm = info_n(m, u[arm][p])
                    x[f"U_{src}_{arm}"], x[f"U_{src}_{arm}_own"], x[f"U_{src}_{arm}_n"], x[f"U_{src}_{arm}_at_0.3"] = ib - R7.LAM * nb, im - R7.LAM * nm, nb, ib - HI * nb
                    x[f"U_{src}_{arm}_first"] = u[arm][p].get("[]")
        rows[p] = x; b.memo.clear(); m.memo.clear()      # memory only (2026-12-12): a planner's table of values is about 100 MB a world and 95 worlds did not fit in 17 GB; nothing later reads it
    out["max_abs_J_minus_J_cpu"] = round(max(abs(x["J"] - x["J_cpu"]) for x in rows.values()), 6)
    t40 = sorted(p for p in posts40 if p in rows and all(f"U_{rec_src}_{a}" in rows[p] for a in ("plain", "told")))
    col = lambda k, ps: np.array([rows[p][k] for p in ps], float)  # noqa: E731
    if t40:
        J = col("J", t40); diffs = {TESTS[0]: J - col(f"U_{rec_src}_plain", t40), TESTS[1]: J - col(f"U_{rec_src}_told", t40), TESTS[2]: J - col("J_typeM", t40)}
        res = {k: test(v) for k, v in diffs.items()}; adj = holm({k: v["p_one_sided"] for k, v in res.items()})
        for k in res:
            res[k]["p_holm"] = round(adj[k], 4); res[k]["met"] = bool(adj[k] < 0.05)
        out["tests"] = res; out["tests_complete"] = len(t40) == len(posts40)
        Jo = col("J_own", t40)
        out["in_own_tables"] = {"trained": ci(Jo), "minus untrained": ci(Jo - col(f"U_{rec_src}_plain_own", t40)), "minus untrained told": ci(Jo - col(f"U_{rec_src}_told_own", t40)),
                                "minus the question-type rule on its own tables": ci(Jo - col("J_typeM_own", t40)), "plan on one half valued on the other (reachable target)": ci(col("J_half_plan_other_half", t40)),
                                "missing probability (counted as stops)": ci(col("missing_own", t40))}
    ps = sorted(rows); dep = np.array([rows[p]["dep"] for p in ps])
    out["reported"] = {
        "worlds": len(ps), "trained": ci(col("J", ps)), "questions": ci(col("n", ps)), "information": ci(col("info", ps)), "best plan": ci(col("J_star", ps)),
        "plan on its own tables, valued in B": ci(col("J_plan_own_in_B", ps)), "minus the plan on its own tables": ci(col("J", ps) - col("J_plan_own_in_B", ps)),
        "minus the question-type rule fitted on B": ci(col("J", ps) - col("J_typeB", ps)), "minus the question-type rule fitted on its own tables": ci(col("J", ps) - col("J_typeM", ps)),
        "uses the answers (J minus J blind to the last answer)": ci(col("J", ps) - col("J_ablind", ps)), "uses the opening (J minus J with the opening hidden)": ci(col("J", ps) - col("J_noctx", ps)),
        "histories whose next choice differs by answer": {"histories": int(dep[:, 0].sum()), "differ": int(dep[:, 1].sum()), "share": round(float(dep[:, 1].sum() / max(1, dep[:, 0].sum())), 3)},
        "first question of the same kind as the best plan's": ci(col("same_kind_first", ps))}
    for src in un:
        for arm in ("plain", "told"):
            have = [p for p in ps if f"U_{src}_{arm}" in rows[p]]
            if have:
                out["reported"][f"untrained {src} {arm}"] = {"value": ci(col(f"U_{src}_{arm}", have)), "questions": ci(col(f"U_{src}_{arm}_n", have)), "value at 0.3": ci(col(f"U_{src}_{arm}_at_0.3", have)),
                                                             "trained minus it": ci(col("J", have) - col(f"U_{src}_{arm}", have))}
    if "8-bit" in un:                                                 # agreement of the two copies of the untrained Olmo 7B
        both = [p for p in ps if all(f"U_{s}_plain" in rows[p] for s in ("8-bit", "bf16"))]
        if both:
            out["reported"]["8-bit vs bf16 untrained (plain)"] = {"same first choice": ci([float(rows[p]["U_8-bit_plain_first"] == rows[p]["U_bf16_plain_first"]) for p in both]),
                                                                  "bf16 minus 8-bit value": ci(col("U_bf16_plain", both) - col("U_8-bit_plain", both))}
    out["rows"] = rows
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default=None, help="LABEL=MODEL_DIR:RUN_FOLDER"); ap.add_argument("--posts", default=str(P / "run4/dev40_posts.json"))
    ap.add_argument("--out", default=str(P / "run6/lam050_cpu.json")); ap.add_argument("--arm", default=ARM, help="the arm's folder; a seed's is dpo_d_M_anchor_s<seed> (22.48 I2)"); a = ap.parse_args()
    globals()["ARM"] = a.arm
    assert R7.lam_tag() == "_lam050", "run with PALS_LAM=0.05 (REBUILD 22.42, 22.45)"
    models = MODELS if not a.only else {a.only.split("=")[0]: tuple(a.only.split("=", 1)[1].split(":", 1))}
    train, dev = X.load_split("v71"); calt = json.load(open(X.ROOT / "data/belief/v73_tables.json"))
    more = [r for r in B.load_records(X.ROOT / calt["extra_train"]) if r["sub"] not in set(V7.HELD_OUT_SUBS)] if calt.get("extra_train") else []
    recs = {r["post"]: r for r in more + train + dev}; tags = {p: [q["tags"][0] for q in r["questions"]] for p, r in recs.items()}
    cal = json.load(open(X.ROOT / "data/belief/v73_calib.json")); T2 = json.load(open(X.ROOT / "data/belief/private/v73/tables2.json")); posts40 = set(json.load(open(a.posts)))
    res = {"price": R7.LAM, "cap": R7.CAP, "posts": a.posts, "arm": ARM, "models": {}}
    for label, (name, run) in models.items():
        r = analyse(label, name, run, recs, tags, dev, posts40, cal, T2); res["models"][label] = r
        print(label, json.dumps({k: v for k, v in r.items() if k != "rows"}, default=float), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); json.dump(res, open(a.out, "w"), indent=1, default=float); print("written", a.out)


if __name__ == "__main__":
    main()
