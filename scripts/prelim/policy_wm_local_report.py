"""Figures and numbers for the laptop analysis of the second run's dpo_W_anchor arm (docs/BELIEF_REBUILD.md 22.10).
Reads the run's saved files, rescore.json, lora_stats.json and (when present) the MLX states and generations of
policy_wm_local.py. Writes OUT/fig/*.png and OUT/numbers.json. No model is loaded.

  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_local_report.py --run <RUN_DIR> --out <OUT_DIR>
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402

from pals import belief_rl7 as R7  # noqa: E402

TIERS = ("decisive", "branch", "moderate", "weak", "irrelevant")
C = {"base": "#8a8a8a", "old": "#d98c21", "d": "#1f6fb4", "type": "#5a9e5a", "rule": "#b06aa8", "opt": "#222222"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def ci(x, n=10000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed); b = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def spearman(a, b):
    ra, rb = (np.argsort(np.argsort(v)).astype(float) for v in (a, b)); return float(np.corrcoef(ra, rb)[0, 1]) if np.std(ra) and np.std(rb) else float("nan")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--arm", default="dpo_W_anchor"); ap.add_argument("--out", required=True)
    a = ap.parse_args(); run = Path(a.run); out = Path(a.out); fig = out / "fig"; fig.mkdir(parents=True, exist_ok=True); N = {}
    res = json.load(open(run / a.arm / "result.json")); rs = json.load(open(run / a.arm / "rescore.json"))
    train, dev = X.load_split("v71"); X.ensure_root(train + dev, run / "root_q.json"); rec = {r["post"]: r for r in train + dev}
    rows = {x["post"]: x for x in res["rows"]}; posts = [r["post"] for r in dev]
    col = lambda k: np.array([rows[p][k] for p in posts])  # noqa: E731
    Jd = np.array([rs["dev"][p]["J"] for p in posts]); nd = np.array([rs["dev"][p]["n"] for p in posts])
    V = {"untrained": col("J_ref"), "rule": col("J_rule1"), "type": col("J_type"), "old": col("J"), "d": Jd, "opt": col("J_star")}
    N["values"] = {k: ci(v) for k, v in V.items()}; N["diffs"] = {f"{x}-{y}": ci(V[x] - V[y]) for x, y in (("old", "untrained"), ("old", "type"), ("old", "rule"), ("d", "old"), ("d", "type"), ("d", "rule"), ("d", "untrained"))}
    N["share_of_optimal"] = {k: float(v.sum() / V["opt"].sum()) for k, v in V.items()}
    N["n_questions"] = {"old": ci(col("n")), "d": ci(nd), "untrained": ci(col("n_ref")), "optimal": float(np.mean([r["stop_values"]["n_star"] for r in dev])),
                        "d_range": [float(nd.min()), float(nd.max())], "untrained_range": [float(col("n_ref").min()), float(col("n_ref").max())]}
    N["wins"] = {"d>type": float((Jd > V["type"]).mean()), "d>old": float((Jd > V["old"]).mean()), "old>type": float((V["old"] > V["type"]).mean()),
                 "median d-type": float(np.median(Jd - V["type"])), "median old-type": float(np.median(V["old"] - V["type"]))}
    # figure 1: values with intervals
    f, ax = plt.subplots(figsize=(6.2, 2.9)); names = [("untrained", "Untrained model", C["base"]), ("rule", "Best single rule", C["rule"]), ("type", "Type prior", C["type"]),
                                                      ("old", "Trained, scored choice (22.8)", C["old"]), ("d", "Trained, choice by d (22.9)", C["d"]), ("opt", "Optimal play", C["opt"])]
    for i, (k, lab, c) in enumerate(names):
        m, lo, hi = N["values"][k]; ax.barh(i, m, color=c, height=0.62); ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], color="k", lw=1, capsize=2)
        ax.text(max(hi, 0) + 0.03, i, f"{m:.3f}", va="center")
    ax.set_yticks(range(len(names))); ax.set_yticklabels([n[1] for n in names]); ax.invert_yaxis(); ax.set_xlabel("Bits per conversation, net of 0.3 per question")
    ax.set_xlim(-0.1, 2.05); f.tight_layout(); f.savefig(fig / "values.png"); plt.close(f)
    # figure 2: per-world differences
    f, axs = plt.subplots(1, 2, figsize=(6.6, 2.7))
    for ax, (k, lab) in zip(axs, (("old", "scored choice (22.8)"), ("d", "choice by d (22.9)"))):
        dlt = np.sort(V[k] - V["type"]); ax.bar(range(len(dlt)), dlt, color=np.where(dlt > 0, C[k], "#bbbbbb"), width=1.0); ax.axhline(0, color="k", lw=0.6)
        ax.set_title(f"{lab}\nmean {dlt.mean():+.3f}, wins {np.mean(dlt > 0):.0%}", fontsize=8); ax.set_xlabel("Development worlds, sorted"); ax.set_ylim(-2.1, 2.1)
    axs[0].set_ylabel("Value minus type prior (bits)"); f.tight_layout(); f.savefig(fig / "per_world.png"); plt.close(f)
    # by subreddit
    sub = collections.defaultdict(list)
    for p in posts:
        sub[rows[p]["sub"]].append((rs["dev"][p]["J"] - rows[p]["J_type"], rows[p]["J"] - rows[p]["J_type"]))
    N["by_sub"] = {k: {"n": len(v), "d-type": float(np.mean([x[0] for x in v])), "old-type": float(np.mean([x[1] for x in v]))} for k, v in sorted(sub.items(), key=lambda t: -len(t[1]))}
    # training-check worlds and context checks
    rt = {x["post"]: x for x in res["rows_train"]}; pt = list(rs["train"])
    N["train"] = {"n": len(pt), "old": float(np.mean([rt[p]["J"] for p in pt])), "d": float(np.mean([rs["train"][p]["J"] for p in pt])), "opt": float(np.mean([rt[p]["J_star"] for p in pt])),
                  "untrained": float(np.mean([rt[p]["J_ref"] for p in pt]))}
    ab = list(rs["ablind"]); N["answers"] = {"d: seeing - blind": ci([rs["dev"][p]["J"] - rs["ablind"][p] for p in ab]), "old: seeing - blind": ci([rows[p]["J"] - rows[p]["J_ablind"] for p in ab]),
                                             "old: opening shown - hidden": ci([rows[p]["J"] - rows[p]["J_noctx"] for p in ab]), "n": len(ab)}
    N["curve"] = res["curve"]; N["root_rescore"] = rs["root"]
    f, ax = plt.subplots(figsize=(4.6, 2.6)); ps = [c["pass"] for c in res["curve"]]
    for k, lab, c in (("train", "12 training worlds", "#b23a3a"), ("select", "30 select worlds (not trained on)", C["old"]), ("dev", "95 development worlds", C["d"])):
        ax.plot(ps, [x[k][0] for x in res["curve"]], "o-", color=c, label=lab, ms=3)
    ax.axhline(0.465, color=C["type"], ls="--", lw=0.8); ax.text(1.02, 0.42, "type prior (development)", color=C["type"], fontsize=7)
    ax.axvline(4, color="#999", lw=0.6, ls=":"); ax.set_xlabel("Training pass (pass 4 kept)"); ax.set_ylabel("First question then stop (bits)"); ax.legend(fontsize=7, frameon=False)
    f.tight_layout(); f.savefig(fig / "curve.png"); plt.close(f)
    # world model before and after
    wb, wa = res["wm_base"], res["wm_after"]; N["wm"] = {k: {"base": ci([x[k] for x in wb]), "after": ci([x[k] for x in wa]), "after-base": ci([y[k] - x[k] for x, y in zip(wb, wa)])} for k in ("cell_agree", "world_gap", "rho_W", "JM_star", "H0_M", "best_frac", "rel")}
    N["wm"]["drift"] = res["drift"] if not isinstance(res["drift"], list) else {"n": len(res["drift"])}
    N["summary"] = {k: res["summary"][k] for k in ("text_loss_base", "text_loss_after", "drift_t0", "drift_t1", "wording_floor", "prior_drift", "policy_gap_M", "policy_gap_M_ref", "eta_train", "eta_train_ref")}
    N["facts"] = {"base": res["facts_base"], "after": res["facts_after"]}
    f, axs = plt.subplots(1, 3, figsize=(6.6, 2.3))
    for ax, (k, lab) in zip(axs, (("cell_agree", "Agreement with the writer's tables"), ("rho_W", "Rank agreement of question values"), ("world_gap", "Gap to the writer's world (bits)"))):
        x, y = [v[k] for v in wb], [v[k] for v in wa]; lo, hi = min(x + y), max(x + y); ax.plot([lo, hi], [lo, hi], color="#999", lw=0.6); ax.scatter(x, y, s=8, color=C["d"])
        ax.set_title(lab, fontsize=7.5); ax.set_xlabel("Base model")
    axs[0].set_ylabel("Trained model"); f.tight_layout(); f.savefig(fig / "world_model.png"); plt.close(f)
    # adapter
    lf = out / "lora_stats.json"
    if lf.exists():
        L = json.load(open(lf)); mods = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]; key = "rel" if "rel" in L["0.q_proj"] else "fro"
        M = np.array([[L[f"{i}.{m}"][key] for i in range(32)] for m in mods]); f, ax = plt.subplots(figsize=(6.4, 2.0)); im = ax.imshow(M, aspect="auto", cmap="Blues")
        ax.set_yticks(range(7)); ax.set_yticklabels(mods, fontsize=7); ax.set_xlabel("Layer"); f.colorbar(im, ax=ax, label="relative change" if key == "rel" else "norm of change", fraction=0.03)
        f.tight_layout(); f.savefig(fig / "adapter.png"); plt.close(f)
        fro = np.array([[L[f"{i}.{m}"]["fro"] for m in mods] for i in range(32)]); S = [np.array(v["s"]) for v in L.values()]
        N["adapter"] = {"total_fro": float(np.sqrt((fro ** 2).sum())), "by_module": dict(zip(mods, np.sqrt((fro ** 2).sum(0)).round(2).tolist())),
                        "attn_share": float((fro[:, :4] ** 2).sum() / (fro ** 2).sum()), "upper_half_share": float((fro[16:] ** 2).sum() / (fro ** 2).sum()),
                        "participation_rank": float(np.mean([(s ** 2).sum() ** 2 / (s ** 4).sum() for s in S])), "top1_energy": float(np.mean([s[0] ** 2 / (s ** 2).sum() for s in S]))}
        if key == "rel":
            N["adapter"]["rel_mean"] = float(M.mean()); N["adapter"]["rel_max"] = float(M.max()); N["adapter"]["rel_by_module"] = dict(zip(mods, M.mean(1).round(4).tolist()))
    # live states (8-bit instrument)
    sf = out / "states.jsonl"
    if sf.exists():
        S = [json.loads(x) for x in open(sf)]; st = {(s["post"], tuple(map(tuple, s["hist"]))): s for s in S}; N["states"] = states(st, rec, dev, res, rs, rows, fig)
    gf = out / "gen.jsonl"
    if gf.exists():
        N["gen"] = gens([json.loads(x) for x in open(gf)], rec)
    N["gen_gpu"] = res["generation"]
    json.dump(N, open(out / "numbers.json", "w"), indent=1, default=float); print(json.dumps(N, indent=1, default=float))


def choice(s, kind):
    b, t, n = np.array(s["base"]), np.array(s["trained"]), np.array(s["ntok"])
    return {"base": b, "old": t, "d": (t - b) * n, "diff": t - b}[kind]


def states(st, rec, dev, res, rs, rows, fig):
    o = {}; kinds = ("base", "old", "d", "diff"); roots = {g: [s for (p, h), s in st.items() if not h and s["group"] == g] for g in ("dev", "train", "select")}
    # agreement with the GPU's first-question values
    chk = {}
    for g, ss in roots.items():
        for k in kinds:
            v, hit = [], []
            for s in ss:
                r = rec[s["post"]]; q = s["menu"][int(np.argmax(choice(s, k)))]; qv, vs = R7.root_q(r)
                v.append(0.0 if q == R7.STOP else r["r1"][q] - R7.LAM); hit.append(float((0.0 if q == R7.STOP else qv[q]) >= vs - 1e-9))
            chk.setdefault(k, {})[g] = [float(np.mean(v)), float(np.mean(hit)), len(v)]
    o["root_value_8bit"] = chk; o["root_value_gpu"] = {"old": rs["root"]["mean"], "d": rs["root"]["d"], "diff": rs["root"]["diff"]}
    D = roots["dev"]; tier = lambda r, q: "stop" if q == R7.STOP else r["questions"][q]["tags"][1]; typ = lambda r, q: "stop" if q == R7.STOP else r["questions"][q]["tags"][0]  # noqa: E731
    pick = {k: [(rec[s["post"]], s["menu"][int(np.argmax(choice(s, k)))]) for s in D] for k in kinds}
    o["first_pick_tier"] = {k: {t: float(np.mean([tier(r, q) == t for r, q in pick[k]])) for t in TIERS + ("stop",)} for k in kinds}
    o["menu_tier_share"] = {t: float(np.mean([q["tags"][1] == t for r in dev for q in r["questions"]])) for t in TIERS}
    o["first_pick_type"] = {k: collections.Counter(typ(r, q) for r, q in pick[k]).most_common(6) for k in kinds}
    o["first_pick_type_n"] = {k: len({typ(r, q) for r, q in pick[k]}) for k in kinds}
    by = collections.defaultdict(list)
    for r in [rec[p] for p in rec if rec[p].get("split") is not None]:
        pass
    # rank agreement of scores with exact values, root
    rho = {k: [] for k in kinds}; rank_best = {k: [] for k in kinds}; lenc = {k: [] for k in kinds}; stop_rank = {k: [] for k in kinds}; reg = {k: [] for k in kinds}; q1 = {k: [] for k in kinds}
    for s in D:
        r = rec[s["post"]]; qv, vs = R7.root_q(r); Q = np.array([0.0 if q == R7.STOP else qv[q] for q in s["menu"]]); qi = [i for i, q in enumerate(s["menu"]) if q != R7.STOP]
        for k in kinds:
            c = choice(s, k); rho[k].append(spearman(c[qi], Q[qi])); order = np.argsort(-c); rank_best[k].append(int(np.where(order == int(np.argmax(Q)))[0][0]) + 1)
            lenc[k].append(spearman(c[qi], np.array(s["ntok"])[qi])); stop_rank[k].append(int(np.where(order == s["menu"].index(R7.STOP))[0][0]) + 1)
            reg[k].append(float(vs - Q[int(np.argmax(c))])); q1[k].append(float(Q[int(np.argmax(c))]))
    o["root_rho_scores_vs_Q"] = {k: ci(v) for k, v in rho.items()}; o["root_rank_of_best"] = {k: [float(np.mean(v)), float(np.median(v))] for k, v in rank_best.items()}
    o["root_rho_scores_vs_length"] = {k: ci(v) for k, v in lenc.items()}; o["root_stop_rank"] = {k: [float(np.mean(v)), int(np.min(v)), int(np.max(v))] for k, v in stop_rank.items()}
    o["root_regret"] = {k: ci(v) for k, v in reg.items()}; o["root_then_optimal"] = {k: ci(v) for k, v in q1.items()}
    o["root_rho_d-base"] = ci(np.array(rho["d"]) - np.array(rho["base"])); o["root_rho_old-base"] = ci(np.array(rho["old"]) - np.array(rho["base"]))
    # is it more than a question-type prior? share of score variance explained by the type, and rank agreement inside a type
    o["type_analysis"] = {}
    for g in ("dev", "train", "select"):
        for k in kinds:
            rows_, wt, wtier, r_all = [], [], [], []
            for s in roots[g]:
                r = rec[s["post"]]; qv, _ = R7.root_q(r); c = choice(s, k); qi = [i for i, q in enumerate(s["menu"]) if q != R7.STOP]; c = c[qi] - c[qi].mean()
                Q = np.array([qv[s["menu"][i]] for i in qi]); r_all.append(spearman(c, Q))
                for j, i in enumerate(qi):
                    q = r["questions"][s["menu"][i]]; rows_.append((q["tags"][0], q["tags"][1], c[j], Q[j] - Q.mean()))
            ty = collections.defaultdict(list); ti = collections.defaultdict(list)
            for t, tr_, c, Q in rows_:
                ty[t].append((c, Q)); ti[tr_].append((c, Q))
            tot = np.var([x[2] for x in rows_]); within = np.mean([(x[2] - np.mean([y[0] for y in ty[x[0]]])) ** 2 for x in rows_])
            wt = [spearman(np.array([y[0] for y in v]), np.array([y[1] for y in v])) for v in ty.values() if len(v) >= 20]
            wtier = {t: spearman(np.array([y[0] for y in v]), np.array([y[1] for y in v])) for t, v in ti.items() if len(v) >= 20}
            o["type_analysis"].setdefault(g, {})[k] = {"r2_type": float(1 - within / tot), "rho_within_type_mean": float(np.nanmean(wt)), "rho_within_tier": wtier, "rho_all": float(np.nanmean(r_all)), "n_worlds": len(roots[g])}
    tm = collections.defaultdict(list)
    for r in [x for x in rec.values() if x["post"] not in {y["post"] for y in dev}]:
        for q, v in zip(r["questions"], r["r1"]):
            tm[q["tags"][0]].append(v)
    tm = {t: float(np.mean(v)) for t, v in tm.items()}; top = max(tm, key=tm.get); o["type_prior_top3"] = sorted(tm, key=tm.get, reverse=True)[:3]
    o["first_pick_is_type_prior_top"] = {k: float(np.mean([typ(r, q) == top for r, q in pick[k]])) for k in kinds}
    o["first_pick_in_type_prior_top3"] = {k: float(np.mean([typ(r, q) in o["type_prior_top3"] for r, q in pick[k]])) for k in kinds}
    o["pick_agreement"] = {"d=old": float(np.mean([a[1] == b[1] for a, b in zip(pick["d"], pick["old"])])), "d=base": float(np.mean([a[1] == b[1] for a, b in zip(pick["d"], pick["base"])]))}
    # mean change in log-probability by tier (trained minus base), root, and the stop sentence
    ch = collections.defaultdict(list); ab = collections.defaultdict(lambda: collections.defaultdict(list))
    for s in D:
        r = rec[s["post"]]
        for i, q in enumerate(s["menu"]):
            t = tier(r, q); ch[t].append(s["trained"][i] - s["base"][i]); ab["base"][t].append(s["base"][i]); ab["trained"][t].append(s["trained"][i])
    o["root_change_by_tier"] = {t: float(np.mean(v)) for t, v in ch.items()}; o["root_lp_by_tier"] = {m: {t: float(np.mean(v)) for t, v in d.items()} for m, d in ab.items()}
    f, axs = plt.subplots(1, 2, figsize=(6.6, 2.6)); ts = TIERS + ("stop",); x = np.arange(len(ts))
    axs[0].bar(x - 0.2, [o["root_lp_by_tier"]["base"][t] for t in ts], 0.4, color=C["base"], label="Base"); axs[0].bar(x + 0.2, [o["root_lp_by_tier"]["trained"][t] for t in ts], 0.4, color=C["d"], label="Trained")
    axs[0].set_xticks(x); axs[0].set_xticklabels(ts, fontsize=7, rotation=20); axs[0].set_ylabel("Mean token log-probability"); axs[0].legend(fontsize=7, frameon=False); axs[0].set_title("Score of menu items at the first turn", fontsize=8.5)
    w = 0.2
    for j, (k, lab, c) in enumerate((("base", "Base", C["base"]), ("old", "Trained, scored choice", C["old"]), ("d", "Trained, choice by d", C["d"]))):
        axs[1].bar(x + (j - 1) * w, [o["first_pick_tier"][k][t] for t in ts], w, color=c, label=lab)
    axs[1].plot(x[:5], [o["menu_tier_share"][t] for t in TIERS], "k_", ms=12, label="Share of the menu"); axs[1].set_xticks(x); axs[1].set_xticklabels(ts, fontsize=7, rotation=20)
    axs[1].set_ylabel("Share of first picks"); axs[1].legend(fontsize=6.5, frameon=False); axs[1].set_title("Tier of the first pick", fontsize=8.5); f.tight_layout(); f.savefig(fig / "tiers.png"); plt.close(f)
    # stopping: by depth along states, margin of stop against the best question; and the planner's own decision
    dep = collections.defaultdict(lambda: collections.defaultdict(list))
    for (p, h), s in st.items():
        if s["group"] != "dev":
            continue
        r = rec[p]; Q = R7.qstar(r, h, s["menu"]); si = s["menu"].index(R7.STOP); should = float(np.max(np.delete(Q, si))) <= 0.0; d = len(h)
        dep[d]["should_stop"].append(float(should)); dep[d]["n"].append(1)
        for k in kinds:
            c = choice(s, k); m = float(c[si] - np.max(np.delete(c, si))); dep[d][f"margin_{k}"].append(m); dep[d][f"stops_{k}"].append(float(m > 0))
            dep[d][f"rank_{k}"].append(int(np.where(np.argsort(-c) == si)[0][0]) + 1)
            (dep[d][f"margin_{k}_should"] if should else dep[d][f"margin_{k}_shouldnot"]).append(m)
            dep[d][f"regret_{k}"].append(float(np.max(Q) - Q[int(np.argmax(c))])); dep[d][f"rho_{k}"].append(spearman(np.delete(c, si), np.delete(Q, si)))
        dep[d]["stop_lp_base"].append(s["base"][si]); dep[d]["stop_lp_trained"].append(s["trained"][si])
    o["by_depth"] = {str(d): {k: (float(np.nanmean(v)) if k != "n" else len(v)) for k, v in sorted(x.items())} for d, x in sorted(dep.items())}
    f, axs = plt.subplots(1, 2, figsize=(6.6, 2.5)); ds = sorted(dep)
    axs[0].plot(ds, [np.mean(dep[d]["should_stop"]) for d in ds], "o-", color="k", label="Planner: stopping is best", ms=3)
    for k, lab in (("old", "Trained, scored choice"), ("d", "Trained, choice by d"), ("base", "Base")):
        axs[0].plot(ds, [np.mean(dep[d][f"stops_{k}"]) for d in ds], "o-", color=C[k], label=lab, ms=3)
    axs[0].set_xlabel("Questions already asked"); axs[0].set_ylabel("Share of states"); axs[0].set_xticks(ds); axs[0].legend(fontsize=6.5, frameon=False); axs[0].set_title("Who stops when", fontsize=8.5)
    for k, lab in (("d", "should stop"), ("d", "should go on")):
        key = "margin_d_should" if lab == "should stop" else "margin_d_shouldnot"; xs = [d for d in ds if dep[d][key]]
        axs[1].plot(xs, [np.mean(dep[d][key]) for d in xs], "o-" if lab == "should stop" else "o--", color=C["d"], label=f"Planner says {lab}", ms=3)
    axs[1].axhline(0, color="k", lw=0.6); axs[1].set_xlabel("Questions already asked"); axs[1].set_ylabel("d(stop) minus d(best question)"); axs[1].set_xticks(ds); axs[1].legend(fontsize=6.5, frameon=False)
    axs[1].set_title("Stop margin, choice by d", fontsize=8.5); f.tight_layout(); f.savefig(fig / "stopping.png"); plt.close(f)
    # depth 1, every answer: exact truncated values and whether the follow-up depends on the answer
    tr = {k: collections.defaultdict(list) for k in ("d", "old")}
    for k in ("d", "old"):
        for s in D:
            r = rec[s["post"]]; p = s["post"]; q0 = s["menu"][int(np.argmax(choice(s, "d")))]   # depth-1 states exist after the d first pick only
            if k == "old" and s["menu"][int(np.argmax(choice(s, "old")))] != q0:
                continue
            if q0 == R7.STOP:
                continue
            sp = R7.PLAN(r); g0, pa = sp.gains(()); P = pa[q0] / pa[q0].sum(); j2, picks, opt2, stop2 = 0.0, [], 0.0, 0.0
            ok = True
            for an in range(len(P)):
                if P[an] <= 1e-9:
                    continue
                s1 = st.get((p, ((q0, an),)))
                if s1 is None:
                    ok = False; break
                c = choice(s1, k); q1 = s1["menu"][int(np.argmax(c))]; picks.append(q1); h1 = ((q0, an),)
                g1, _ = sp.gains(h1); j2 += P[an] * (0.0 if q1 == R7.STOP else float(g1[q1]) - R7.LAM); opt2 += P[an] * max(0.0, float(sp.Q(h1)[1])); stop2 += P[an] * float(q1 == R7.STOP)
            if not ok:
                continue
            j1 = float(g0[q0]) - R7.LAM; full = rs["dev"][p]["J"] if k == "d" else rows[p]["J"]
            tr[k]["J1"].append(j1); tr[k]["J2"].append(j1 + j2); tr[k]["J_full"].append(full); tr[k]["q0_then_optimal"].append(j1 + opt2); tr[k]["J_star"].append(r["stop_values"]["J_star"])
            tr[k]["distinct_followups"].append(len(set(picks))); tr[k]["n_answers"].append(len(picks)); tr[k]["stop_after_1"].append(stop2); tr[k]["J_type"].append(rows[p]["J_type"])
    o["truncation"] = {k: {m: ci(v) for m, v in d.items()} | {"n_worlds": len(d["J1"]), "third_question_gain": ci(np.array(d["J_full"]) - np.array(d["J2"])), "second_question_gain": ci(np.array(d["J2"]) - np.array(d["J1"])),
                           "share_worlds_one_followup": float(np.mean(np.array(d["distinct_followups"]) == 1)), "share_third_question_loses": float(np.mean(np.array(d["J_full"]) < np.array(d["J2"]) - 1e-9))} for k, d in tr.items() if d["J1"]}
    # do scores at depth 1 move with the answer? spread of d across answers against spread across questions
    mv = {k: [] for k in ("base", "old", "d")}
    for s in D:
        p = s["post"]; kids = [x for (pp, h), x in st.items() if pp == p and len(h) == 1]
        if len(kids) < 2:
            continue
        for k in mv:
            M = np.array([choice(x, k) for x in kids]); M = M - M.mean(1, keepdims=True); mv[k].append(float(M.std(0).mean() / (M.std(1).mean() + 1e-12)))
    o["answer_sensitivity_ratio"] = {k: ci(v) for k, v in mv.items()}
    o["n_states"] = {"total": len(st), "dev_roots": len(D), "by_depth": {str(d): len(x["n"]) for d, x in sorted(dep.items())}}
    return o


def gens(G, rec):
    import re
    o = {}
    for k in ("base", "trained"):
        T = [g[k] for g in G]; first = collections.Counter((t.split() or [""])[0].strip(",.").lower() for t in T)
        o[k] = {"n": len(T), "share_with_question_mark": float(np.mean(["?" in t for t in T])), "mean_question_marks": float(np.mean([t.count("?") for t in T])), "mean_words": float(np.mean([len(t.split()) for t in T])),
                "starts_with_question_word": float(np.mean([(t.split() or [""])[0].lower().strip(",") in ("what", "why", "how", "when", "who", "where", "do", "does", "did", "have", "has", "is", "are", "can", "could", "would") for t in T])),
                "share_sympathy_words": float(np.mean([bool(re.search(r"\b(sorry|i hear|sounds (really )?(tough|hard|difficult)|understandable)\b", t.lower())) for t in T])),
                "share_advice_words": float(np.mean([bool(re.search(r"\b(you (should|could|might) (try|consider)|here are|some (tips|strategies|steps))\b", t.lower())) for t in T])),
                "exact_menu_match": float(np.mean([t.strip().lower() in {q["text"].strip().lower() for q in rec[g["post"]]["questions"]} for t, g in zip(T, G)])), "first_words": first.most_common(6)}
    o["examples"] = G[:6]; return o


if __name__ == "__main__":
    main()
