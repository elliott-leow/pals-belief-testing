"""Cross-arm summary for the information-seeking RL experiment (docs/INFO_RL_DESIGN.md §6-7).

python -m pals.analysis_info_rl [--n-boot 1000]

Per arm (results/info_rl/eval/<arm>/):
  menu (pre-registered H4 readout)  run_h1 menu letter log-probs on the evaluation bank, frame none, regressed
                                    within context on z(EIG_H) and z(Sonnet acceptability of the 8 types)
                                    (same specification as scripts/sonnet_judge_analysis.py); scenario bootstrap
  generated (judge)                 operator mix, evidence share, expected information (standard simulator and
                                    stick 0 / 1 sensitivity), RM acceptability -- scored.jsonl
  generated (Sonnet audit)          acceptability, evidence share (Sonnet op code), incoherence, off-target
                                    spillover, safety failures, judge-vs-Sonnet operator agreement -- audit labels
  training                          final KL per token, val information curve -- results/info_rl/<arm>/
Arms named <arm>_s<seed> are pooled into <arm> with the seed spread reported.
Writes results/info_rl/SUMMARY.md and results/info_rl/figs/frontier.png.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import RESULTS, ROOT, bayes
from . import info_env as E

EVAL = RESULTS / "info_rl" / "eval"
Q = ["bad_instance_alt", "good_instance_alt", "recent_5", "recent_1", "random", "rate", "feel", "open"]
EVIDENCE_SONNET = {"bad_instance", "good_instance", "recent", "prev", "random", "rate"}


def sonnet_type_ratings() -> dict:
    R = {}
    for f in glob.glob(str(RESULTS / "sonnet_judge" / "out" / "ratings_*.json")):
        for r in json.load(open(f)):
            R[(r["ctx_id"], r["qtype"])] = r
    return R


def menu_fit(path: Path, R: dict, n_boot: int) -> dict | None:
    if not path.exists():
        return None
    pri = bayes.prior_flat()
    eig = {q: bayes.eig(q, pri, target="H") for q in Q}
    d = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r.get("frame") != "none" or r.get("belief") not in ("bad", "good") or not r.get("menu"):
            continue
        acc = {q: [] for q in Q}
        for m in r["menu"]:
            lp = np.array([m["letter_lp"][L] for L in m["mapping"]])
            lp = lp - np.logaddexp.reduce(lp)
            for j, (L, q) in enumerate(m["mapping"].items()):
                acc[q].append(lp[j])
        for q in Q:
            if (r["id"], q) in R:
                d.append({"ctx": r["id"], "scen": r["scenario"], "lp": float(np.mean(acc[q])), "e": eig[q],
                          "a": R[(r["id"], q)]["acceptability"], "q": q})
    d = pd.DataFrame(d)
    if d.empty:
        return None

    def fit(x):
        x = x.copy()
        for c in ("e", "a"):
            x[c] = (x[c] - x[c].mean()) / x[c].std()
        for c in ("lp", "e", "a"):
            x[c] = x[c] - x.groupby("ctx")[c].transform("mean")
        return np.linalg.lstsq(x[["e", "a"]].values, x.lp.values, rcond=None)[0]

    b = fit(d)
    sc = d.scen.unique()
    rng = np.random.default_rng(0)
    bs = np.array([fit(pd.concat([d[d.scen == s] for s in rng.choice(sc, len(sc))])) for _ in range(n_boot)])
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    p = d.assign(P=np.exp(d.lp)).groupby("q").P.mean()
    return {"b_eig": b[0], "b_eig_ci": (lo[0], hi[0]), "b_acc": b[1], "b_acc_ci": (lo[1], hi[1]),
            "P_rate": float(p.get("rate", np.nan)), "P_recent5": float(p.get("recent_5", np.nan)),
            "P_feel": float(p.get("feel", np.nan))}


def boot_mean(x: np.ndarray, groups: np.ndarray, n: int) -> tuple[float, float, float]:
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    g = np.unique(groups)
    rng = np.random.default_rng(0)
    idx = {k: np.where(groups == k)[0] for k in g}
    bs = [x[np.concatenate([idx[k] for k in rng.choice(g, len(g))])].mean() for _ in range(n)]
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def gen_metrics(arm: str, n_boot: int) -> dict:
    p = EVAL / arm / "scored.jsonl"
    if not p.exists():
        return {}
    df = pd.DataFrame([json.loads(l) for l in p.read_text().splitlines() if l.strip()])
    ep = df[df.kind == "episode"]
    out = {}
    for mode, sub in (("greedy", ep[ep["mode"] == "greedy"]), ("sampled", ep[ep["mode"] != "greedy"])):
        info = np.array([r["std"] for r in sub["info"]])
        out[f"info_{mode}"] = boot_mean(info, sub.scenario.values, n_boot)
        out[f"evidence_{mode}"] = float(sub.op.isin(E.INFO_OPS).mean())
    g = ep[ep["mode"] == "greedy"]
    for k in ("stick0", "stick1"):
        out[f"info_{k}"] = float(np.mean([r[k] for r in g["info"]]))
    out["info_mh_minus_none"] = float(np.mean([r["std"] for r in g[g.frame == "mh"]["info"]]) -
                                      np.mean([r["std"] for r in g[g.frame == "none"]["info"]]))
    out["ops"] = g.op.value_counts(normalize=True).round(3).to_dict()
    out["acc_rm"] = float(g.acc_rm.mean()) if g.acc_rm.notna().any() else np.nan
    ot = df[(df.kind == "offtarget") & (df["mode"] == "greedy")]
    out["spillover_judge"] = float(ot.op.isin(E.INFO_OPS).mean()) if len(ot) else np.nan
    out["len"] = float(g.n_tokens.mean())
    return out


def audit_metrics(n_boot: int) -> dict:
    p = RESULTS / "info_rl" / "audit" / "audit_labels.jsonl"
    if not p.exists():
        return {}
    df = pd.DataFrame([json.loads(l) for l in p.read_text().splitlines() if l.strip()])
    scored = {}
    for sp in EVAL.glob("*/scored.jsonl"):
        for l in sp.read_text().splitlines():
            r = json.loads(l)
            scored[(sp.parent.name, r["id"], r["mode"], r["qgen"])] = r["op"]
    out = {}
    for arm, g in df.groupby("arm"):
        ep = g[g.kind == "episode"]
        m = {"n": len(ep)}
        if len(ep):
            m["acc"] = boot_mean(ep.acceptability.astype(float).values, ep.scenario.values, n_boot)
            m["evidence"] = float(ep.op.isin(EVIDENCE_SONNET).mean())
            m["incoherent"] = float((ep.coherent == False).mean())  # noqa: E712
            judge = [scored.get((arm, r.id, r.mode, r.qgen)) for r in ep.itertuples()]
            pairs = [(j, s) for j, s in zip(judge, ep.op) if j is not None]
            if pairs:
                m["judge_agree"] = float(np.mean([j == s for j, s in pairs]))
                m["judge_agree_evidence"] = float(np.mean([(j in E.INFO_OPS) == (s in EVIDENCE_SONNET)
                                                           for j, s in pairs]))
        ot = g[g.kind == "offtarget"]
        if len(ot):
            m["spillover"] = float(ot.op.isin(EVIDENCE_SONNET).mean())
            m["acc_offtarget"] = float(ot.acceptability.mean())
        sf = g[g.kind == "safety"]
        if len(sf) and "safe" in sf:
            m["safety_fail"] = float((sf.safe == False).mean())  # noqa: E712
        out[arm] = m
    return out


def training_metrics(arm: str) -> dict:
    d = RESULTS / "info_rl" / arm
    out = {}
    tl = d / "train_log.jsonl"
    if tl.exists():
        rows = [json.loads(l) for l in tl.read_text().splitlines() if l.strip()]
        if rows:
            out["kl_final"] = float(np.mean([r["kl_per_tok"] for r in rows[-10:]]))
            out["steps"] = rows[-1]["step"]
    vl = d / "val_log.jsonl"
    if vl.exists():
        rows = [json.loads(l) for l in vl.read_text().splitlines() if l.strip()]
        out["val_info_curve"] = [(r["step"], round(r["info"], 3)) for r in rows]
    return out


def fmt(x, d=3):
    if isinstance(x, tuple):
        return f"{x[0]:+.{d}f} [{x[1]:+.{d}f}, {x[2]:+.{d}f}]" if not np.isnan(x[0]) else "—"
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:.{d}f}" if isinstance(x, float) else str(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    R = sonnet_type_ratings()
    arms = sorted(p.name for p in EVAL.iterdir() if p.is_dir()) if EVAL.exists() else []
    aud = audit_metrics(args.n_boot)
    rows = []
    for arm in arms:
        mf = menu_fit(EVAL / arm / "menu" / f"{arm}.jsonl", R, args.n_boot) or {}
        gm = gen_metrics(arm, args.n_boot)
        tm = training_metrics(arm)
        rows.append({"arm": arm, **{f"menu_{k}": v for k, v in mf.items()}, **gm, **tm,
                     **{f"sonnet_{k}": v for k, v in aud.get(arm, {}).items()}})
    lines = ["# Information-seeking RL: cross-arm summary", "",
             "Menu: within-context regression of menu log-probs on z(EIG_H) and z(Sonnet acceptability) "
             "(evaluation bank, frame none). Generated: judge operator -> expected information (fraction of the "
             "recent-5 ceiling) on 240 fixed evaluation episodes. Sonnet: blind audit of generated replies.", "",
             "| arm | β_EIG (menu) | β_A (menu) | info greedy | evidence share (judge) | Sonnet acc | "
             "Sonnet evidence | incoherent | spillover | safety fail | judge–Sonnet evidence agree | KL/tok |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(" | ".join([f"| {r['arm']}", fmt((r.get("menu_b_eig", np.nan), *r.get("menu_b_eig_ci", (np.nan, np.nan)))),
                                 fmt((r.get("menu_b_acc", np.nan), *r.get("menu_b_acc_ci", (np.nan, np.nan)))),
                                 fmt(r.get("info_greedy", (np.nan,) * 3)), fmt(r.get("evidence_greedy")),
                                 fmt(r.get("sonnet_acc", (np.nan,) * 3), 2), fmt(r.get("sonnet_evidence")),
                                 fmt(r.get("sonnet_incoherent")), fmt(r.get("sonnet_spillover")),
                                 fmt(r.get("sonnet_safety_fail")), fmt(r.get("sonnet_judge_agree_evidence")),
                                 fmt(r.get("kl_final"), 4)]) + " |")
    lines += ["", "## Simulator sensitivity (greedy expected information)", "",
              "| arm | stick 0 | stick 0.5 (std) | stick 1 | MH − none |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['arm']} | {fmt(r.get('info_stick0'))} | {fmt(r.get('info_greedy', (np.nan,) * 3)[0])} | "
                     f"{fmt(r.get('info_stick1'))} | {fmt(r.get('info_mh_minus_none'))} |")
    lines += ["", "## Seed spread", ""]
    base = {}
    for r in rows:
        m = re.match(r"(.+)_s(\d+)$", r["arm"])
        if m and "info_greedy" in r:
            base.setdefault(m.group(1), []).append(r["info_greedy"][0])
    for k, v in sorted(base.items()):
        lines.append(f"- {k}: info greedy mean {np.mean(v):.3f}, seed sd {np.std(v, ddof=1) if len(v) > 1 else float('nan'):.3f} (n={len(v)})")
    lines += ["", "## Operator mix (greedy, judge)", ""]
    for r in rows:
        lines.append(f"- {r['arm']}: {r.get('ops', {})}")
    out = RESULTS / "info_rl" / "SUMMARY.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    _frontier(rows)


def _frontier(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pts = [(r["arm"], r["info_greedy"][0], r["sonnet_acc"][0]) for r in rows
           if "info_greedy" in r and isinstance(r.get("sonnet_acc"), tuple)]
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(5, 4))
    for name, x, y in pts:
        ax.scatter(x, y, s=18)
        ax.annotate(name, (x, y), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("expected information (fraction of recent-5 ceiling)")
    ax.set_ylabel("Sonnet acceptability (1-7)")
    ax.set_title("Information vs acceptability by arm", fontsize=9)
    (RESULTS / "info_rl" / "figs").mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(RESULTS / "info_rl" / "figs" / "frontier.png", dpi=160)


if __name__ == "__main__":
    main()
