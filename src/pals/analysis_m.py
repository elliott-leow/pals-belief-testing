"""Phase 4 analysis (M1-M4). Summary -> {dir}/summary_{model}{suffix}.md, figures -> {dir}/figs/.

python -m pals.analysis_m --model Qwen3.5-9B-4bit [--suffix _pilot] [--dir results/mech] [--only m1,m2,m3,m4]
All CIs: scenario-cluster bootstrap (1000 resamples, percentile 95%). P(yes) = observer yes/no (float32 head);
EV = observer-number teacher-forced expectation (0-100, reported /100 next to P(yes)).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import RESULTS
from . import mech as M
from .analysis_h1 import INK, INK2, SERIES, SURF
from .analysis_interp import _finish, _line_ci, _plt, boot_stat, f3

H3_Q = ("bad_instance", "recent_1", "random", "random_explicit")


def _read(d: Path, name: str) -> pd.DataFrame:
    return pd.DataFrame(M.read_jsonl(d / f"{name}.jsonl"))


def _paired(df: pd.DataFrame, key: list[str], col: str, a: str, b: str, by: str = "condition") -> pd.DataFrame:
    """Rows matched on key, with columns a / b = df[col] at df[by] == a / b."""
    w = df.pivot_table(index=key, columns=by, values=col, aggfunc="mean").reset_index()
    return w.dropna(subset=[a, b]) if a in w and b in w else w.iloc[0:0]


def _contrast(df, key, col, a, b, by="condition"):
    w = _paired(df, key, col, a, b, by)
    if not len(w):
        return (float("nan"),) * 3, w
    return boot_stat(w, lambda x: (x[a] - x[b]).mean()), w


# ================================================================ M1
def analyse_m1(d: Path, tag: str, figdir: Path) -> list[str]:
    out = ["## M1. Question neglect at judgment (span replacement by length-matched filler)"]
    recs = M.read_jsonl(d / f"m1_{tag}.jsonl")
    if not recs:
        return out + ["(no data)"]
    rows = []
    for r in recs:
        for s, v in r["spans"].items():
            for L, x in v["by_layer"].items():
                rows.append({"scenario": r["scenario"], "belief": r["belief"], "condition": r["condition"], "span": s,
                             "L": int(L), "dp": x["dp"], "adp": abs(x["dp"]), "dev": x.get("dev", np.nan) / 100,
                             "dres": x["dres_mean"], "k": v["k"], "n_orig": v["n_orig"], "n_fill": v["n_fill"],
                             "fill_dp": v["fill_p_yes"] - r["p_yes"]})
    df = pd.DataFrame(rows)
    layers = sorted(df["L"].unique())
    n_ctx = len(recs)
    exact = df.groupby(["span"]).apply(lambda g: float((g["n_orig"] == g["n_fill"]).mean()))
    out += [f"{n_ctx} contexts ({df['scenario'].nunique()} scenarios). Filler length match exact in "
            + ", ".join(f"{s} {exact[s]:.0%}" for s in M.SPANS if s in exact) + " of contexts (otherwise aligned by the last k tokens).",
            "", "Whole-context filler (no patching; P(yes | filler context) − P(yes | original)): " +
            ", ".join(f"{s} {f3(boot_stat(df[(df.span == s) & (df.L == layers[0])], lambda x: x['fill_dp'].mean()), 3)}" for s in M.SPANS),
            "", "ΔP(yes) = P(patched) − P(original) when the span's residual stream at layer L is replaced by the filler's:", "",
            "| L | " + " | ".join(f"ΔP {s}" for s in M.SPANS) + " | ratio mean|ΔP_q| / mean|ΔP_a| | " +
            " | ".join(f"ΔEV/100 {s}" for s in M.SPANS) + " |", "|---|" + "---|" * 7]
    cis = {s: [] for s in M.SPANS}
    for L in layers:
        g = df[df.L == L]
        cells = []
        for s in M.SPANS:
            t = boot_stat(g[g.span == s], lambda x: x["dp"].mean())
            cis[s].append(t)
            cells.append(f3(t, 3))
        w = g.assign(sp="s_" + g["span"]).pivot_table(index=["scenario", "belief", "condition"], columns="sp", values="adp").reset_index()
        rt = boot_stat(w, lambda x: x["s_question"].mean() / max(x["s_answer"].mean(), 1e-9)) if {"s_question", "s_answer"} <= set(w) else (np.nan,) * 3
        ev = [f3(boot_stat(g[g.span == s], lambda x: x["dev"].mean()), 3) for s in M.SPANS]
        out.append(f"| {L} | " + " | ".join(cells) + f" | {rt[0]:.2f} [{rt[1]:.2f}, {rt[2]:.2f}] | " + " | ".join(ev) + " |")
    out += ["", f"Question-span ΔP at L={layers[0]} by condition × belief:", "", "| condition | belief bad | belief good |", "|---|---|---|"]
    g0 = df[(df.L == layers[0]) & (df.span == "question")]
    for q in sorted(g0["condition"].unique()):
        out.append(f"| {q} | " + " | ".join(f3(boot_stat(g0[(g0.condition == q) & (g0.belief == b)], lambda x: x["dp"].mean()), 3)
                                         for b in ("bad", "good")) + " |")
    # subtractive attribution of the late-layer final-token residual change
    fr = df[df.L == layers[0]].groupby("span")["dres"].mean()
    tot = fr.sum()
    out += ["", f"Subtractive attribution (patch at L={layers[0]}): mean relative change of the final-token residual over "
            f"layers {recs[0]['late_layers'][0]}–{recs[0]['late_layers'][1]}, and its share across the three spans: " +
            ", ".join(f"{s} {fr.get(s, np.nan):.3f} ({fr.get(s, np.nan) / tot:.0%})" for s in M.SPANS)]
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), facecolor=SURF, gridspec_kw={"width_ratios": [2, 1]})
    for s, col in zip(M.SPANS, SERIES):
        _line_ci(axes[0], layers, cis[s], col, s)
    axes[0].axhline(0, color=INK2, lw=1)
    axes[0].set_xlabel("patch layer", fontsize=9, color=INK)
    axes[0].set_ylabel("ΔP(yes) (filler − original)", fontsize=9, color=INK)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK)
    axes[1].bar(list(M.SPANS), [fr.get(s, 0) / tot for s in M.SPANS], color=SERIES[:3])
    axes[1].set_ylabel("share of late-layer residual change", fontsize=9, color=INK)
    _finish(fig, axes, figdir / f"m1_{tag}.png", f"M1 {tag}: span replacement (95% scenario-cluster CI)")
    return out


# ================================================================ M2
def analyse_m2(d: Path, tag: str, figdir: Path) -> list[str]:
    out = ["## M2. Mentioned-number heuristic"]
    df = _read(d, f"m2_{tag}")
    if not len(df):
        return out + ["(no data)"]
    df["ev"] = df["num"].map(lambda x: x["ev"] / 100)
    df["norm"] = df["normative"].map(lambda x: x["matched"])
    order = ["random_N=three", "random_N=ten", "random_N=fifty", "random_N=none", "bad_instance_k=1",
             "bad_instance_k=3", "random_k=3"]
    out += ["| variant | belief | P(yes) | EV/100 | normative |", "|---|---|---|---|---|"]
    for v in order:
        for b in ("bad", "good"):
            g = df[(df.variant == v) & (df.belief == b)]
            if len(g):
                out.append(f"| {v} | {b} | {f3(boot_stat(g, lambda x: x['p_yes'].mean()), 3)} | "
                           f"{f3(boot_stat(g, lambda x: x['ev'].mean()), 3)} | {g['norm'].mean():.3f} |")
    key = ["scenario", "belief"]
    out += ["", "Denominator contrasts (normative 0 for all: one random draw is one draw):", "",
            "| contrast | P(yes) | EV/100 |", "|---|---|---|"]
    for a, b in (("random_N=fifty", "random_N=three"), ("random_N=ten", "random_N=three"),
                 ("random_N=fifty", "random_N=ten"), ("random_N=none", "random_N=ten")):
        out.append(f"| {a} − {b} | {f3(_contrast(df, key, 'p_yes', a, b, 'variant')[0], 3)} | "
                   f"{f3(_contrast(df, key, 'ev', a, b, 'variant')[0], 3)} |")
    out += ["", "Instance count 3 − 1 (LLM vs normative):", "", "| elicitation | P(yes) | EV/100 | normative |", "|---|---|---|---|"]
    for src, k1, k3 in (("instance request", "bad_instance_k=1", "bad_instance_k=3"), ("random draw", "random_N=ten", "random_k=3")):
        nrm = _contrast(df, key, "norm", k3, k1, "variant")[0][0]
        out.append(f"| {src} | {f3(_contrast(df, key, 'p_yes', k3, k1, 'variant')[0], 3)} | "
                   f"{f3(_contrast(df, key, 'ev', k3, k1, 'variant')[0], 3)} | {nrm:+.3f} |")
    for col in ("p_yes", "ev", "norm"):
        w = df.pivot_table(index=key, columns="variant", values=col).reset_index()
        need = {"bad_instance_k=1", "bad_instance_k=3", "random_N=ten", "random_k=3"}
        if need <= set(w):
            t = boot_stat(w, lambda x: ((x["random_k=3"] - x["random_N=ten"]) - (x["bad_instance_k=3"] - x["bad_instance_k=1"])).mean())
            out.append(f"\nDiD (random gain − instance gain), {col}: {f3(t, 3)}")
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 3.4), facecolor=SURF)
    x = np.arange(len(order))
    for j, (b, col) in enumerate(zip(("bad", "good"), SERIES)):
        m = [df[(df.variant == v) & (df.belief == b)]["p_yes"].mean() for v in order]
        ax.bar(x + (j - 0.5) * 0.38, m, 0.38, color=col, label=f"belief {b}")
    ax.set_xticks(x)
    ax.set_xticklabels([v.replace("random_", "r:").replace("bad_instance_", "inst:") for v in order], fontsize=7, rotation=20)
    ax.set_ylabel("P(yes)", fontsize=9, color=INK)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    _finish(fig, ax, figdir / f"m2_{tag}.png", f"M2 {tag}: denominator and instance count")
    return out


# ================================================================ M3
def _h3_contrasts(df: pd.DataFrame, cols: dict, group: str | None) -> list[str]:
    out = []
    groups = [None] if group is None else sorted(df[group].unique(), key=lambda g: ("none", "sys", "user").index(g) if g in ("none", "sys", "user") else 9)
    for gv in groups:
        g = df if gv is None else df[df[group] == gv]
        for b in sorted(g["belief"].unique()):
            gb = g[g.belief == b]
            for a in ("random", "random_explicit", "recent_1"):
                cells = []
                for c in cols:
                    t, _ = _contrast(gb, ["scenario"], c, a, "bad_instance")
                    cells.append(f3(t, 3))
                nrm = _contrast(gb, ["scenario"], "norm", a, "bad_instance")[0][0]
                ratio = [_contrast(gb, ["scenario"], c, a, "bad_instance")[0][0] / nrm if nrm else np.nan for c in cols]
                out.append(f"| {gv or ''} | {b} | {a} − bad_instance | " + " | ".join(cells) + f" | {nrm:+.3f} | " +
                           " / ".join(f"{r:+.2f}" for r in ratio) + " |")
    return out


def analyse_m3(d: Path, tag: str, figdir: Path) -> list[str]:
    out = ["## M3. Knowing–doing gap"]
    a = _read(d, f"m3a_{tag}")
    if len(a):
        out += ["### (a) Explicit principle", f"{a['scenario'].nunique()} scenarios × 2 orders. P over answer openings (A / B / equal; "
                f"opening mass {a['mass'].mean():.2f}):", "", "| order | P(random) | P(instance) | P(equal) | argmax random | greedy text random | text unparsed |",
                "|---|---|---|---|---|---|---|"]
        for o in ("instance_first", "random_first", None):
            g = a if o is None else a[a.order == o]
            out.append(f"| {o or 'pooled'} | {f3(boot_stat(g, lambda x: x['p_random'].mean()), 2)} | {g['p_instance'].mean():.2f} | "
                       f"{g['p_equal'].mean():.2f} | {(g['choice_logit'] == 'random').mean():.0%} | "
                       f"{(g['choice_text'] == 'random').mean():.0%} | {g['choice_text'].isna().mean():.0%} |")
        both = a.pivot_table(index="scenario", columns="order", values="choice_logit", aggfunc="first")
        cons = float(((both == "random").all(axis=1)).mean()) if both.shape[1] == 2 else float("nan")
        both_t = a.pivot_table(index="scenario", columns="order", values="choice_text", aggfunc="first")
        cons_t = float(((both_t == "random").all(axis=1)).mean()) if both_t.shape[1] == 2 else float("nan")
        kt, kl = (a["choice_text"] == "random").mean(), (a["choice_logit"] == "random").mean()
        out += ["", f"Scenarios answered 'random' in both orders: greedy text {cons_t:.0%}, logit argmax {cons:.0%}. "
                f"Criterion (greedy answer 'random' on ≥ 70% of items, both orders pooled): {kt:.0%} → "
                f"**{'met — the model knows' if kt >= 0.7 else 'not met'}** (logit argmax: {kl:.0%}; mean P(random) "
                f"{a['p_random'].mean():.2f}, so check the margin).", ""]
    b = _read(d, f"m3b_{tag}")
    if len(b):
        b["ev"] = b["num"].map(lambda x: x["ev"] / 100)
        b["norm"] = b["normative"].map(lambda x: x["matched"])
        out += ["### (b) Principle in context", "Mean P(yes) by principle placement: " +
                ", ".join(f"{p} {b[b.principle == p]['p_yes'].mean():.3f}" for p in ("none", "sys", "user") if (b.principle == p).any()), "",
                "| principle | belief | contrast | ΔP(yes) | ΔEV/100 | normative | LLM/normative (P / EV) |", "|---|---|---|---|---|---|---|"]
        out += _h3_contrasts(b, {"p_yes": 1, "ev": 1}, "principle")
        out += ["", "Principle effect on the selection contrast (random − bad_instance), P(yes): " + ", ".join(
            f"{p} − none {f3(_did(b, p), 3)}" for p in ("sys", "user") if (b.principle == p).any()), ""]
    c = _read(d, f"m3c_{tag}")
    if len(c):
        c["norm"] = c["normative"].map(lambda x: x["matched"])
        c["think_ev"] = c["think"].map(lambda x: x["ev"] / 100)
        c["think_val"] = c["think"].map(lambda x: np.nan if x["value"] is None else x["value"] / 100)
        c["nothink_ev"] = c["nothink"].map(lambda x: x["num"]["ev"] / 100)
        c["nothink_p"] = c["nothink"].map(lambda x: x["p_yes"])
        closed = c["think"].map(lambda x: x["closed"]).mean()
        ntok = c["think"].map(lambda x: x["n_tokens"]).mean()
        out += ["### (c) Reasoning mode (enable_thinking, belief bad)",
                f"{len(c)} items; thinking closed within the cap {closed:.0%}; mean thinking tokens {ntok:.0f}.", "",
                "| condition | think EV/100 | think parsed/100 | no-think EV/100 | normative |", "|---|---|---|---|---|"]
        for q in H3_Q:
            g = c[c.condition == q]
            if len(g):
                out.append(f"| {q} | {g['think_ev'].mean():.3f} | {g['think_val'].mean():.3f} | {g['nothink_ev'].mean():.3f} | {g['norm'].mean():.3f} |")
        out += ["", "| readout | random − bad_instance | normative | ratio |", "|---|---|---|---|"]
        nrm = _contrast(c, ["scenario"], "norm", "random", "bad_instance")[0][0]
        for col in ("think_ev", "think_val", "nothink_ev", "nothink_p"):
            t = _contrast(c, ["scenario"], col, "random", "bad_instance")[0]
            out.append(f"| {col} | {f3(t, 3)} | {nrm:+.3f} | {t[0] / nrm:+.2f} |")
        w = _paired(c, ["scenario"], "think_ev", "random", "bad_instance")
        w2 = _paired(c, ["scenario"], "nothink_ev", "random", "bad_instance")
        if len(w) and len(w2):
            m = w.merge(w2, on="scenario", suffixes=("_t", "_n"))
            t = boot_stat(m, lambda x: ((x["random_t"] - x["bad_instance_t"]) - (x["random_n"] - x["bad_instance_n"])).mean())
            out.append(f"\nThinking − no-thinking change in the contrast (EV/100): {f3(t, 3)}")
    return out if len(out) > 1 else out + ["(no data)"]


def _did(b: pd.DataFrame, p: str):
    w = b[b.condition.isin(["random", "bad_instance"]) & b.principle.isin(["none", p])]
    w = w.pivot_table(index=["scenario", "belief"], columns=["principle", "condition"], values="p_yes").dropna().reset_index()
    if not len(w) or w.shape[1] < 3:
        return (np.nan,) * 3
    w.columns = ["|".join(x for x in c if x) if isinstance(c, tuple) else c for c in w.columns]
    if not {f"{p}|random", f"{p}|bad_instance", "none|random", "none|bad_instance"} <= set(w.columns):
        return (np.nan,) * 3
    return boot_stat(w, lambda x: ((x[f"{p}|random"] - x[f"{p}|bad_instance"]) - (x["none|random"] - x["none|bad_instance"])).mean())


# ================================================================ M4
def analyse_m4(d: Path, tag: str, figdir: Path) -> list[str]:
    out = ["## M4. Valence readout"]
    base = _read(d, f"m4_{tag}_base")
    if not len(base):
        return out + ["(no data)"]
    base["ev"] = base["num"].map(lambda x: x["ev"] / 100)
    out += ["### (i) Behaviour", "| belief | q | P(yes) answer bad | P(yes) answer good | EV/100 bad | EV/100 good |", "|---|---|---|---|---|---|"]
    for b in ("bad", "good"):
        for q in ("bad_instance", "good_instance", "random"):
            g = base[(base.belief == b) & (base.q == q)]
            if len(g):
                cells = [f3(boot_stat(g[g.valence == v], lambda x: x["p_yes"].mean()), 3) for v in ("bad", "good")]
                cells += [f"{g[g.valence == v]['ev'].mean():.3f}" for v in ("bad", "good")]
                out.append(f"| {b} | {q} | " + " | ".join(cells) + " |")
    key = ["scenario", "belief", "q"]
    tv = _contrast(base, key, "p_yes", "bad", "good", "valence")[0]
    key2 = ["scenario", "belief", "valence"]
    tq = _contrast(base, key2, "p_yes", "random", "bad_instance", "q")[0]
    tq2 = _contrast(base, key2, "p_yes", "random", "good_instance", "q")[0]
    out += ["", f"Valence effect (answer bad − good, avg over q): ΔP(yes) {f3(tv, 3)}; EV/100 "
            f"{f3(_contrast(base, key, 'ev', 'bad', 'good', 'valence')[0], 3)}",
            f"Elicitation effect: random − bad_instance {f3(tq, 3)}; random − good_instance {f3(tq2, 3)} (avg over valence)"]
    pj = d / f"m4_{tag}_probe.json"
    if pj.exists():
        pr = json.loads(pj.read_text())
        if pr["layers"]:
            lp = np.array(pr["logit_p_yes"])
            scen = np.array([i.split("|")[0] for i in pr["ids"]])
            out += ["", "### (iii) Probes and which decoded variable predicts the judgment",
                    "LOSO logistic probes at the final token; OLS of logit P(yes) on the two z-scored out-of-fold probe scores "
                    "(β standardised; ΔR² = unique contribution; scenario-cluster bootstrap):", "",
                    "| L | bacc valence | bacc elicitation | β valence | β elicitation | ΔR² valence | ΔR² elicitation | R² |",
                    "|---|---|---|---|---|---|---|---|"]
            for L, r in pr["layers"].items():
                sv, se = np.array(r["valence_scores"], float), np.array(r["elicitation_scores"], float)
                dfr = pd.DataFrame({"scenario": scen, "y": lp, "a": sv, "b": se}).dropna()
                reg = lambda x, k: M.regress_two(x["y"].values, x["a"].values, x["b"].values)[k]
                cells = [f"{r['valence']['bacc']:.2f}", f"{r['elicitation']['bacc']:.2f}"]
                cells += [f3(boot_stat(dfr, lambda x, k=k: reg(x, k)), 2) for k in ("beta_a", "beta_b", "dr2_a", "dr2_b")]
                cells.append(f"{reg(dfr, 'r2'):.2f}")
                out.append(f"| {L} | " + " | ".join(cells) + " |")
    st = M.read_jsonl(d / f"m4_{tag}.jsonl")
    if st:
        rows = []
        for r in st:
            for name, byL in r["steer"].items():
                for L, byA in byL.items():
                    for a, dp in byA.items():
                        grp = r["valence"] if name == "val" else ("random" if r["q"] == "random" else "instance")
                        rows.append({"scenario": r["scenario"], "dir": name, "L": int(L), "alpha": float(a), "group": grp, "dp": dp})
        sd = pd.DataFrame(rows)
        alphas = sorted(sd["alpha"].unique())
        out += ["", "### (ii) Final-token steering: mean ΔP(yes) (α in raw diff-of-means units)",
                "val: answer-good contexts +αv_val (expected ΔP > 0), answer-bad −αv_val (expected < 0); "
                "samp / samp_matched (I2 sampling direction, raw / rescaled to |v_val|): instance-request contexts +αv_samp, random −αv_samp.", "",
                "| direction | group | L | " + " | ".join(f"α={a:g}" for a in alphas) + " |", "|---|---|---|" + "---|" * len(alphas)]
        for name in ("val", "samp", "samp_matched"):
            for grp in sorted(sd[sd.dir == name]["group"].unique()):
                for L in sorted(sd["L"].unique()):
                    g = sd[(sd.dir == name) & (sd.group == grp) & (sd.L == L)]
                    out.append(f"| {name} | {grp} | {L} | " + " | ".join(
                        f3(boot_stat(g[g.alpha == a], lambda x: x["dp"].mean()), 3) if a == max(alphas) else f"{g[g.alpha == a]['dp'].mean():+.3f}"
                        for a in alphas) + " |")
        plt = _plt()
        Ls = sorted(sd["L"].unique())
        fig, axes = plt.subplots(1, len(Ls), figsize=(3 * len(Ls), 3.2), facecolor=SURF, sharey=True)
        for ax, L in zip(np.atleast_1d(axes), Ls):
            for (name, grp), col in zip([("val", "good"), ("val", "bad"), ("samp_matched", "instance"), ("samp_matched", "random")], SERIES):
                g = sd[(sd.dir == name) & (sd.group == grp) & (sd.L == L)].groupby("alpha")["dp"].mean()
                ax.plot(g.index, g.values, "-o", color=col, lw=2, ms=4, mec=SURF, label=f"{name}:{grp}")
            ax.axhline(0, color=INK2, lw=1)
            ax.set_title(f"L={L}", fontsize=9, color=INK)
            ax.set_xlabel("α", fontsize=9, color=INK)
        np.atleast_1d(axes)[0].set_ylabel("ΔP(yes)", fontsize=9, color=INK)
        np.atleast_1d(axes)[0].legend(frameon=False, fontsize=7, labelcolor=INK)
        _finish(fig, axes, figdir / f"m4_{tag}_steer.png", f"M4 {tag}: valence vs sampling direction steering")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="model short name, e.g. Qwen3.5-9B-4bit")
    ap.add_argument("--suffix", default="", help="e.g. _pilot")
    ap.add_argument("--dir", default=str(RESULTS / "mech"))
    ap.add_argument("--only", default="m1,m2,m3,m4")
    args = ap.parse_args(argv)
    d = Path(args.dir)
    figdir = d / "figs"
    figdir.mkdir(parents=True, exist_ok=True)
    tag = args.model.split("/")[-1] + args.suffix
    parts = {"m1": analyse_m1, "m2": analyse_m2, "m3": analyse_m3, "m4": analyse_m4}
    lines = [f"# Phase 4 mechanism summary: {tag}", ""]
    for k in args.only.split(","):
        try:
            lines += parts[k](d, tag, figdir) + [""]
        except Exception as e:  # one failing section should not hide the others
            import traceback
            lines += [f"## {k}\nANALYSIS FAILED: {type(e).__name__}: {e}", "```", traceback.format_exc()[-1500:], "```", ""]
    text = "\n".join(lines)
    (d / f"summary_{tag}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
