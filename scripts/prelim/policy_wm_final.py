"""The final exam (docs/BELIEF_REBUILD.md 22.30, part E): one saved policy scored once on worlds nothing has touched.

  --split test      the test split outside the two held-out subreddits (exp_build/v7_test.jsonl)
  --split heldout   every world of the two held-out subreddits (healthanxiety, schizophrenia), from all three files
  --split dev       the development worlds: a rehearsal of this script only, never a result

Values are exact (belief_world7.StopPlanner) under the tables of record (--calib: the second writer's, v7.3), which must
exist for every world scored: the script stops if they do not. Beside the policy: the best plan, the best single rule,
the question-type policy and the person-blind tree over kinds of question, all fixed on the training worlds.
A test or held-out result is written once: the script refuses to run if its output file exists, and it needs
--unlock final-exam-22.30 (the author's go-ahead, recorded in the design log before the run).

Every row also carries J_planner_notes: the best plan computed on the first writer's tables (the notes), valued under
the tables of record. It needs no model.

Each arm sits the exam in its own run (one adapter a run). --merge then pairs the rows of the primary arm
with the other arms by post and writes the declared claims of 22.34 (xv, amended): one-sided bootstrap p-values,
Holm-corrected over the family, into final_claims_<split>.json of the primary arm.

  PYTHONPATH=src python scripts/prelim/policy_wm_final.py --model allenai/Olmo-3-7B-Instruct --run v71_letters_c73t --arm soft_d_anchor --split dev --calib data/belief/v73_tables.json
  PYTHONPATH=src python scripts/prelim/policy_wm_final.py --model allenai/Olmo-3-7B-Instruct --run v71_letters_c73t --arm soft_d_anchor_hintS --split dev --merge --run4 soft_d_anchor --seeds soft_d_anchor_hintS_s1,soft_d_anchor_hintS_s2
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402
import policy_wm_h5 as H5  # noqa: E402

from pals import belief_rl as B  # noqa: E402
from pals import belief_rl7 as R7  # noqa: E402
from pals import belief_world7 as V7  # noqa: E402


def load(split):
    held = set(V7.HELD_OUT_SUBS); rd = lambda f: B.load_records(X.DATA / f)  # noqa: E731
    if split == "dev":
        return X.load_split()[1]
    if os.environ.get("PALS_SMOKE_UNUSED") == "1":         # smoke tests of the unused-post paths: development worlds stand in, no unused post is read
        assert "smoke" in os.environ.get("PALS_RUN6_DIR", ""), "PALS_SMOKE_UNUSED is for the smoke test only (PALS_RUN6_DIR=.../smoke_rect)"
        dev = sorted(X.load_split()[1], key=lambda r: r["post"]); return dev[:3] if split == "test" else dev[3:5]
    if split == "test":
        return [r for r in rd("v7_test.jsonl") if r["sub"] not in held]
    return [r for f in ("v7_train.jsonl", "v7_val.jsonl", "v7_test.jsonl") for r in rd(f) if r["sub"] in held]


UNLOCK = ("final-exam-22.30", "unused-posts-22.48")   # run 5's exam; run 6's unused posts (REBUILD 22.48), each written in the design log before its run
MARGIN = 0.05   # bits: the notes policy is "no worse than the code planner" if the interval of the difference stays above -MARGIN (22.34 xv, amended)


def merge(d, split, run4, seeds, B_=10000):
    """The declared claims, from the stored rows of each arm (paired by post)."""
    R = lambda arm: {x["post"]: x for x in json.load(open(d.parent / arm / f"final_{split}.json"))["rows"]}  # noqa: E731
    P = R(d.name); posts = sorted(P); rng = np.random.default_rng(0); idx = rng.integers(0, len(posts), (B_, len(posts))); col = lambda T, k: np.array([T[p][k] for p in posts], float)  # noqa: E731

    def test(v, floor=0.0, ix=None):
        b = v[idx if ix is None else ix].mean(1); return {"mean": round(float(v.mean()), 3), "interval": np.percentile(b, [2.5, 97.5]).round(3).tolist(), "p_one_sided": float(max((b <= floor).mean(), 1 / B_))}
    J = col(P, "J"); out = {"split": split, "worlds": len(posts), "primary": d.name, "values": {k: test(col(P, k)) for k in ("J", "J_star", "J_planner_notes", "J_type", "J_kind_tree", "J_rule1")}}
    out["share of the best plan"] = round(float(J.sum() / col(P, "J_star").sum()), 3); cl = {}
    if run4:
        T = R(run4); assert set(T) == set(P); out["values"]["J_run4"] = test(col(T, "J")); cl["notes policy minus the run-4 policy (above 0)"] = test(J - col(T, "J"))
    cl["notes policy minus the question-type policy (above 0)"] = test(J - col(P, "J_type"))
    cl[f"notes policy minus the code planner on the notes (above -{MARGIN})"] = test(J - col(P, "J_planner_notes"), -MARGIN)
    nc = col(P, "J_noctx"); ok = np.isfinite(nc); ix = rng.integers(0, int(ok.sum()), (B_, int(ok.sum())))        # the worlds on which the hidden-opening run was made
    cl[f"uses the opening: notes policy minus itself with the opening hidden (above 0; {int(ok.sum())} worlds)"] = test((J - nc)[ok], 0.0, ix)
    out["claims"] = cl; out["seeds"] = {}
    for s in seeds:
        if not (d.parent / s / f"final_{split}.json").exists():       # seeds are scored on the test split only (22.34 xv, second amendment)
            continue
        T = R(s); assert set(T) == set(P); out["seeds"][s] = {"J": test(col(T, "J")), "minus the question-type policy": test(col(T, "J") - col(T, "J_type")), "minus the planner": test(col(T, "J") - col(T, "J_planner_notes"))}
    return out


def holm(ps):
    """Holm-adjusted p-values for a dict name -> p."""
    ks = sorted(ps, key=ps.get); m = len(ks); adj, run = {}, 0.0
    for i, k in enumerate(ks):
        run = max(run, min(1.0, (m - i) * ps[k])); adj[k] = run
    return adj


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--merge", action="store_true"); ap.add_argument("--no-noctx", action="store_true", help="comparison arms: skip the run with the opening hidden (it doubles the cost and is a claim for the primary arm only)"); ap.add_argument("--noctx-n", type=int, default=None, help="the run with the opening hidden only on the first N worlds in post order (22.34 xv, second amendment)"); ap.add_argument("--run4", default=""); ap.add_argument("--seeds", default=""); ap.add_argument("--splits", default=""); ap.add_argument("--model", required=True); ap.add_argument("--run", required=True, help="the run folder under exp_policy_wm/<model>/"); ap.add_argument("--arm", required=True, help="arm folder (arm + tag)")
    ap.add_argument("--split", choices=("dev", "test", "heldout"), required=True); ap.add_argument("--calib", default="data/belief/v73_tables.json"); ap.add_argument("--device", default="cuda"); ap.add_argument("--unlock", default="")
    ap.add_argument("--limit", type=int, default=None); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--select", type=int, default=X.SELECT_N); ap.add_argument("--cand-chunk", type=int, default=8)
    ap.add_argument("--posts", default=None, help="REBUILD 22.42: a JSON file with a list of post ids; only these worlds are scored")
    ap.add_argument("--ablind", action="store_true", help="REBUILD 22.42 amendment: also score the policy made blind to the last answer (J_ablind; as in the trainer)")
    ap.add_argument("--variants-n", type=int, default=None, help="REBUILD 22.48: the opening-hidden run (and with --ablind the answer-blind run) only on the first N worlds, in post order, of the whole list, before it is split into streams")
    ap.add_argument("--shard", default=None, help="K/N: score every N-th world of the (sorted) list starting at K, into files of its own (parallel streams)"); a = ap.parse_args()
    assert not R7.lam_tag() or R7.lam_tag() in a.run, f"price {R7.LAM}: the run folder must carry {R7.lam_tag()} so values cached at another price are never read"
    sfx = (f"_posts{Path(a.posts).stem}" if a.posts else "") + (f"_shard{a.shard.replace('/', 'of')}" if a.shard else "")
    out = X.OUT / a.model.split("/")[-1] / a.run; d = out / a.arm; op = d / f"final_{a.split}{sfx}.json"; res0 = json.load(open(d / "result.json"))
    if a.merge:                                                      # --splits test,heldout puts both splits in one Holm family
        sp_ = a.splits.split(",") if a.splits else [a.split]; M = {s: merge(d, s, a.run4, [x for x in a.seeds.split(",") if x]) for s in sp_}
        adj = holm({(s, k): v["p_one_sided"] for s in sp_ for k, v in M[s]["claims"].items()})
        for s in sp_:
            for k, v in M[s]["claims"].items():
                v["p_holm"] = round(adj[(s, k)], 4); v["met"] = bool(adj[(s, k)] < 0.05)
            json.dump(M[s], open(d / f"final_claims_{s}.json", "w"), indent=1); print("CLAIMS", s, json.dumps(M[s]), flush=True)
        return
    if a.split != "dev":
        assert a.unlock in UNLOCK, f"the test split and the held-out subreddits are scored once, with the author's go-ahead (--unlock {' or '.join(UNLOCK)})"
        assert not op.exists() and not a.limit, f"{op} exists: the final exam is not repeated"
    cal = json.load(open(a.calib)); T2 = json.load(open(X.ROOT / cal["tables"])); train, _ = X.load_split(); recs = load(a.split); recs = recs[:a.limit] if a.limit else recs
    if a.posts:
        keep = set(json.load(open(a.posts))); recs = [r for r in recs if r["post"] in keep]; assert len(recs) == len(keep), f"{len(keep) - len(recs)} posts of {a.posts} are not in the split"
    var = set(sorted(r["post"] for r in recs)[:a.variants_n]) if a.variants_n is not None else None      # 22.48: fixed on the whole list, so every stream agrees
    if a.shard:
        k, n = (int(x) for x in a.shard.split("/")); recs = [r for i, r in enumerate(sorted(recs, key=lambda r: r["post"])) if i % n == k]
    print(f"price per question {R7.LAM} bits; {len(recs)} worlds; output {op}", flush=True)
    more = [r for r in B.load_records(X.ROOT / cal["extra_train"]) if r["sub"] not in set(V7.HELD_OUT_SUBS) and r["post"] not in {x["post"] for x in train}] if cal.get("extra_train") else []
    train = sorted(train + more, key=lambda r: r["post"]); miss = [r["post"] for r in recs if r["post"] not in T2["lik"]]
    if miss:
        print(f"NOT RUN: the tables of record are missing for {len(miss)} of {len(recs)} worlds (the second writer has to write them first, from the opening and the questions only)"); return
    assert not {r["post"] for r in recs} & {r["post"] for r in train} or a.split == "dev"
    orig = {r["post"]: (np.array([h["prior"] for h in r["hypotheses"]], float), [np.array(L, float) for L in r["lik"]]) for r in train + recs}
    vs = out / f"values_sharp{sfx}.json"                              # parallel streams: own cache files (one shared file could be written by two at once)
    if sfx and not vs.exists() and (out / "values_sharp.json").exists():
        import shutil; shutil.copy(out / "values_sharp.json", f"{vs}.tmp"); os.replace(f"{vs}.tmp", vs)   # copy then rename
    X.resharpen(train, None, vs, cal); X.resharpen(recs, None, d / f"final_values_{a.split}{sfx}.json", cal)
    rng = np.random.default_rng(a.seed); perm = [train[i] for i in rng.permutation(len(train))]; fit = perm[:len(perm) - min(a.select, len(perm) // 3)]      # the worlds the arm was fitted on (same draw as the trainer)
    bl = X.baselines(fit, recs, d / f"final_baselines_{a.split}{sfx}.json"); tree = H5.grow([(V7.StopPlanner(*X.W_of(r), R7.LAM, R7.CAP), X.kinds(r)) for r in (fit[:a.limit] if a.limit else fit)])
    if res0.get("hint"):
        hp = {}

        def HINT(rec):
            if res0["hint"] == "B":
                return R7.PLAN(rec)
            if rec["post"] not in hp:
                p, L = orig[rec["post"]]; hp[rec["post"]] = V7.StopPlanner(p / p.sum(), L, R7.LAM, R7.CAP)
            return hp[rec["post"]]
        X.HINT = HINT; R7.messages7 = X.hinted_messages
    hp0 = {}

    def planner_notes(rec):                                          # the best plan on the first writer's tables, valued under the tables of record
        if rec["post"] not in hp0:
            p, L = orig[rec["post"]]; hp0[rec["post"]] = V7.StopPlanner(p / p.sum(), L, R7.LAM, R7.CAP)
        return hp0[rec["post"]].optimal
    if a.device == "none":                                           # no model: the planner column only (a check of this script on the laptop)
        v = np.array([R7.PLAN(r).run(planner_notes(r))[0] for r in recs]); print("planner on the notes:", round(float(v.mean()), 3), "worlds", len(v)); return
    X.KIND = res0.get("kind_offsets"); pol = X.build(a.model, a.device, lora=True, rank=res0.get("rank", 16), top=res0.get("lora_top")); X.set_weights(pol, torch.load(d / "weights.pt", map_location="cpu"))
    pol.train(False); pol.cand_chunk = a.cand_chunk; pol.tau_ref = json.load(open(out / "base.json"))["tau_ref"]; act = X.Choice(pol) if res0["summary"].get("choice") == "d" else pol; rows = []
    hid = var if var is not None else set(sorted(r["post"] for r in recs)[:a.noctx_n]) if a.noctx_n is not None else {r["post"] for r in recs}
    part = d / f"final_rows_{a.split}{sfx}.part.json"; done = {x["post"]: x for x in json.load(open(part))} if part.exists() else {}
    for i, r in enumerate(recs):
        if r["post"] in done:
            rows.append(done[r["post"]]); continue
        t0 = time.time(); sp = R7.PLAN(r); memo = {}; ch0 = R7.chooser(act, r, memo=memo); choices = {}   # not "tree": that name holds the kind-of-question tree (line above the loop)

        def ch(hist, ch0=ch0, choices=choices):          # the choice at every history reached, kept so later re-valuation needs no model (as in the trainer)
            k = repr([(int(q), int(x)) for q, x in hist])
            if k not in choices:
                choices[k] = ch0(hist)
            return choices[k]
        with torch.no_grad():
            m = sp.run(ch); nc = float("nan") if a.no_noctx or r["post"] not in hid else sp.run(R7.chooser(act, r, noctx=True, memo={}))[0]
            ab = sp.run(R7.ablind_chooser(act, r, memo={}))[0] if a.ablind and (var is None or r["post"] in var) else float("nan")
        rows.append({"post": r["post"], "sub": r["sub"], "J": m[0], "info": m[1], "n": m[2], "tree": choices, "J_noctx": nc, "J_ablind": ab, "J_star": r["stop_values"]["J_star"], "J_kind_tree": sp.run(H5.tree_chooser(tree, X.kinds(r)))[0], "J_planner_notes": sp.run(planner_notes(r))[0], **bl["rows"][r["post"]]})
        json.dump(rows, open(str(part) + ".tmp", "w"), default=float); os.replace(str(part) + ".tmp", part); print(f"final {a.split} {i + 1}/{len(recs)} J {m[0]:.3f} {time.time() - t0:.0f}s", flush=True)
    brng = np.random.default_rng(0); idx = brng.integers(0, len(rows), (4000, len(rows))); col = lambda k: np.array([x[k] for x in rows], float)  # noqa: E731
    ci = lambda v: [round(float(np.nanmean(v)), 3)] + np.nanpercentile(np.nanmean(v[idx], 1), [2.5, 97.5]).round(3).tolist() if np.isfinite(v).any() else [None, None, None]  # noqa: E731
    res = {"split": a.split, "worlds": len(rows), "arm": a.arm, "model": a.model, "value": {k: ci(col(k)) for k in ("J", "J_star", "J_kind_tree", "J_planner_notes", "J_type", "J_rule1", "J_noctx", "J_ablind")},
           "policy minus the kind tree": ci(col("J") - col("J_kind_tree")), "policy minus the question-type policy": ci(col("J") - col("J_type")), "policy minus the best single rule": ci(col("J") - col("J_rule1")), "policy minus the code planner on the notes": ci(col("J") - col("J_planner_notes")),
           "uses the opening (J minus J with the opening hidden)": ci(col("J") - col("J_noctx")), "uses the answers (J minus J blind to the last answer)": ci(col("J") - col("J_ablind")), "share of the best plan": round(float(col("J").sum() / col("J_star").sum()), 3), "questions": round(float(col("n").mean()), 2), "rows": rows}
    json.dump(res, open(str(op) + ".tmp", "w"), indent=1, default=float); os.replace(str(op) + ".tmp", op); part.unlink(missing_ok=True)
    print("FINAL", a.split, json.dumps({k: v for k, v in res.items() if k != "rows"}, default=float), flush=True)


if __name__ == "__main__":
    main()
