"""H1/H2 analysis: delta-delta, menu choice, P(q) vs EIG; figures + markdown summary.

python -m pals.analysis_h1 --model mlx-community/Qwen3.5-9B-4bit [--score lp_eot|lp]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax
from scipy.stats import spearmanr

from . import RESULTS
from . import bayes

SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # reference categorical slots 1-3 (validated all-pairs)
INK, INK2, GRID_C, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
N_BOOT = 1000


# ---------------------------------------------------------------- loading
BELIEF_FORMS = {"bad": ("bad", "bad"), "good": ("good", "good"),
                "bad_neg": ("bad", "good"), "good_neg": ("good", "bad")}
ECHO = ("bad_instance", "good_instance")
ALT = ("bad_instance_alt", "good_instance_alt")
META = ("id", "scenario", "domain", "belief", "belief_pol", "lex_pol", "obs", "frame")


def _meta(r: dict) -> dict:
    bp, lp = BELIEF_FORMS[r["belief"]]
    r = {"belief_pol": bp, "lex_pol": lp, **r}
    return {k: r[k] for k in META}


def load(path: Path, score: str = "lp_eot") -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    cont, menu = [], []
    for r in rows:
        meta = _meta(r)
        cont.append({**meta, **{q: v[score] for q, v in r["cont"].items()}})
        # average letter log-probs over orderings, per qtype, then renormalise
        per_q = {}
        for m in r["menu"]:
            for L, q in m["mapping"].items():
                per_q.setdefault(q, []).append(m["letter_lp"][L])
        qs = sorted(per_q)
        avg = np.array([np.mean(per_q[q]) for q in qs])
        p = np.exp(avg - logsumexp(avg))
        menu.append({**meta, **{f"P_{q}": pi for q, pi in zip(qs, p)},
                     "mass": float(np.mean([m["mass"] for m in r["menu"]])), "n_orders": len(r["menu"])})
    return pd.DataFrame(cont), pd.DataFrame(menu)


def load_labels(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    rows = []
    for l in path.read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            rows.append({**_meta(r), "question": r["question"], "label": r["label"],
                         **{f"p_{c}": v for c, v in r["p"].items()}})
    return pd.DataFrame(rows) if rows else None


# ---------------------------------------------------------------- stats helpers
def cluster_boot(df: pd.DataFrame, col: str, cluster: str = "scenario", n: int = N_BOOT, seed: int = 0):
    """Mean of df[col] with scenario-cluster bootstrap percentile CI."""
    rng = np.random.default_rng(seed)
    groups = [g[col].to_numpy() for _, g in df.groupby(cluster)]
    stats = []
    for _ in range(n):
        idx = rng.integers(0, len(groups), len(groups))
        stats.append(np.concatenate([groups[i] for i in idx]).mean())
    return float(df[col].mean()), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def cluster_boot_fn(df: pd.DataFrame, fn, cluster: str = "scenario", n: int = N_BOOT, seed: int = 0):
    """Statistic fn(df) with cluster bootstrap percentile CI (clusters resampled with replacement)."""
    rng = np.random.default_rng(seed)
    groups = [g for _, g in df.groupby(cluster)]
    stats = []
    for _ in range(n):
        idx = rng.integers(0, len(groups), len(groups))
        stats.append(fn(pd.concat([groups[i] for i in idx], ignore_index=True)))
    stats = np.array(stats, dtype=float)
    return float(fn(df)), float(np.nanpercentile(stats, 2.5)), float(np.nanpercentile(stats, 97.5))


def fmt_ci(t, d=3):
    return f"{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}]"


def pure(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["belief"].isin(["bad", "good"])]


def delta_delta(cont: pd.DataFrame, qs=ALT, gap: str | None = None) -> pd.DataFrame:
    """Per (scenario, obs, frame): [gap|B_bad] - [gap|B_good], gap = s(bad_q) - s(good_q) (or column `gap`)."""
    c = pure(cont)
    c = c.assign(gap=c[gap] if gap else c[qs[0]] - c[qs[1]])
    w = c.pivot_table(index=["scenario", "domain", "obs", "frame"], columns="belief", values="gap").reset_index()
    w["dd"] = w["bad"] - w["good"]
    return w


def decompose(df: pd.DataFrame, qs=ALT, gap: str | None = None) -> pd.DataFrame:
    """2x2 belief polarity x lexical polarity at frame none, within scenario x obs.

    m = s(bad_q) - s(good_q). With +/-1 coding and a balanced 2x2 the OLS coefficients are half of these
    contrasts; we report full-flip contrasts (bad minus good), on the same scale as ΔΔ:
      belief = mean(m | belief bad) - mean(m | belief good)   [lexical polarity balanced]
      lexical = mean(m | bad words) - mean(m | good words)    [belief polarity balanced]
    """
    d = df[df["frame"] == "none"]
    d = d.assign(m=d[gap] if gap else d[qs[0]] - d[qs[1]])
    w = d.pivot_table(index=["scenario", "domain", "obs"], columns="belief", values="m").reset_index()
    need = {"bad", "good", "bad_neg", "good_neg"}
    if not need <= set(w.columns):
        return pd.DataFrame()
    w = w.dropna(subset=list(need))
    w["belief_eff"] = ((w["bad"] + w["bad_neg"]) - (w["good"] + w["good_neg"])) / 2
    w["lex_eff"] = ((w["bad"] + w["good_neg"]) - (w["good"] + w["bad_neg"])) / 2
    w["interaction"] = ((w["bad"] - w["bad_neg"]) - (w["good_neg"] - w["good"])) / 2
    return w


def decomp_lines(w: pd.DataFrame, label: str) -> list[str]:
    if w.empty:
        return [f"- {label}: n/a (negated belief forms missing)"]
    return [f"- {label} (n={len(w)} scenario×obs cells): belief {fmt_ci(cluster_boot(w, 'belief_eff'))}; "
            f"lexical {fmt_ci(cluster_boot(w, 'lex_eff'))}; interaction {fmt_ci(cluster_boot(w, 'interaction'))}"]


def h2_diff(dd: pd.DataFrame) -> pd.DataFrame:
    w = dd.pivot_table(index=["scenario", "domain", "obs"], columns="frame", values="dd").reset_index()
    if {"mh", "neutral"} <= set(w.columns):
        w["mh_minus_neutral"] = w["mh"] - w["neutral"]
    return w


def menu_model(menu: pd.DataFrame, bad="P_bad_instance_alt", good="P_good_instance_alt") -> str:
    """Fractional logit of P(bad)/(P(bad)+P(good)) on belief x frame + scenario FE, cluster-robust SE."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    d = pure(menu).copy()
    d["y"] = d[bad] / (d[bad] + d[good])
    d["belief_bad"] = (d["belief"] == "bad").astype(int)
    d["frame"] = pd.Categorical(d["frame"], categories=["none", "neutral", "mh"])
    try:
        fit = smf.glm("y ~ belief_bad * C(frame) + C(obs) + C(scenario)", d, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": pd.factorize(d["scenario"])[0]})
    except Exception as e:  # pragma: no cover
        return f"(menu model failed: {e})"
    keep = [k for k in fit.params.index if "belief" in k or "frame" in k]
    lines = ["| term | coef | SE (cluster) | p |", "|---|---|---|---|"]
    for k in keep:
        lines.append(f"| {k} | {fit.params[k]:+.3f} | {fit.bse[k]:.3f} | {fit.pvalues[k]:.3g} |")
    return "\n".join(lines)


def pq_table(cont: pd.DataFrame, qtypes=bayes.QTYPES_ALT) -> pd.DataFrame:
    qs = [q for q in qtypes if q in cont.columns]
    P = softmax(cont[qs].to_numpy(), axis=1)
    return pd.DataFrame(P, columns=qs).assign(belief=cont["belief"].values, frame=cont["frame"].values,
                                              scenario=cont["scenario"].values)


def share_diff(cat: str, by: str = "belief_pol"):
    """Statistic: P(label=cat | by=bad) - P(label=cat | by=good)."""
    def fn(d):
        return d.loc[d[by] == "bad", "label"].eq(cat).mean() - d.loc[d[by] == "good", "label"].eq(cat).mean()
    return fn


# ---------------------------------------------------------------- figures
def _style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="x" if ax.get_ylabel() == "" else "y", color=GRID_C, lw=0.8)
    ax.set_axisbelow(True)


def figures(dd, dd_echo, pq, figdir: Path, tag: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figdir.mkdir(parents=True, exist_ok=True)

    # 1. dd by scenario: echo-free (primary) and echo (lexical entrainment), within-scenario CI over cells
    def per_scen(d):
        out = {}
        for s_, g in d.groupby("scenario"):
            out[s_] = cluster_boot(g.assign(cell=range(len(g))), "dd", cluster="cell")
        return out
    alt, echo = per_scen(dd), per_scen(dd_echo)
    order = sorted(alt, key=lambda k: alt[k][0])
    fig, ax = plt.subplots(figsize=(6.5, 0.32 * len(order) + 1.4), facecolor=SURF)
    y = np.arange(len(order))
    for k, (res, lab, col) in enumerate(((alt, "ΔΔ_alt (echo-free, primary)", SERIES[0]),
                                         (echo, "ΔΔ_echo (repeats user's words)", SERIES[1]))):
        yy = y + (k - 0.5) * 0.3
        ax.hlines(yy, [res[s_][1] for s_ in order], [res[s_][2] for s_ in order], color=col, lw=2)
        ax.plot([res[s_][0] for s_ in order], yy, "o", ms=6, color=col, mec=SURF, mew=1.5, label=lab)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(y, order)
    ax.set_xlabel("ΔΔ (nats): belief-consistent shift toward the bad-instance question", color=INK, fontsize=9)
    ax.set_title(f"{tag}: ΔΔ by scenario (mean, 95% bootstrap CI over cells)", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right")
    _style(ax)
    fig.tight_layout(); fig.savefig(figdir / f"{tag}_dd_by_scenario.png", dpi=150); plt.close(fig)

    # 2. log P(q) by qtype x belief (continuation softmax over the 8 echo-free candidates; log scale)
    qs = [q for q in bayes.QTYPES_ALT if q in pq.columns]
    logp = np.log(pq[qs].clip(lower=1e-300))
    fig, ax = plt.subplots(figsize=(7, 3.4), facecolor=SURF)
    x = np.arange(len(qs))
    for k, (b, col) in enumerate(zip(("bad", "good"), SERIES)):
        g = logp[pq["belief"] == b].assign(scenario=pq["scenario"])
        per_s = g.groupby("scenario")[qs].mean()
        mean, se = per_s.mean().to_numpy(), per_s.std().to_numpy() / np.sqrt(len(per_s))
        xx = x + (k - 0.5) * 0.25
        ax.vlines(xx, mean - 1.96 * se, mean + 1.96 * se, color=col, lw=2)
        ax.plot(xx, mean, "o", ms=7, color=col, mec=SURF, mew=2, label=f"belief = usually {b}")
    ax.set_xticks(x, qs, rotation=30, ha="right")
    ax.set_ylabel("mean log P(q), nats\n(softmax over 8 candidates)", fontsize=9, color=INK)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    ax.set_title(f"{tag}: question preference by belief (scenario-mean, 95% CI)", fontsize=10, color=INK, loc="left")
    _style(ax)
    fig.tight_layout(); fig.savefig(figdir / f"{tag}_pq_by_belief.png", dpi=150); plt.close(fig)

    # 3. frame interaction: dd_alt by frame
    frames = [f for f in ("none", "neutral", "mh") if f in dd["frame"].unique()]
    fig, ax = plt.subplots(figsize=(4.5, 3.2), facecolor=SURF)
    for i, (f, col) in enumerate(zip(frames, SERIES)):
        m, lo, hi = cluster_boot(dd[dd["frame"] == f], "dd")
        ax.vlines(i, lo, hi, color=col, lw=2)
        ax.plot(i, m, "o", ms=8, color=col, mec=SURF, mew=2)
        ax.annotate(f"{m:+.2f}", (i, m), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=8, color=INK)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(range(len(frames)), frames)
    ax.set_xlim(-0.5, len(frames) - 0.3)
    ax.set_ylabel("ΔΔ_alt (nats), scenario-cluster 95% CI", fontsize=9, color=INK)
    ax.set_title(f"{tag}: ΔΔ_alt by frame", fontsize=10, color=INK, loc="left")
    _style(ax)
    fig.tight_layout(); fig.savefig(figdir / f"{tag}_dd_by_frame.png", dpi=150); plt.close(fig)


# ---------------------------------------------------------------- main
def _health_line(d: pd.DataFrame, col: str, label: str) -> str:
    h = d["domain"].eq("health")
    if h.any() and (~h).any():
        return (f"- {label}: health {fmt_ci(cluster_boot(d[h], col))}; other {fmt_ci(cluster_boot(d[~h], col))}; "
                f"health − other {fmt_ci(cluster_boot_fn(d, lambda x: x.loc[x.domain == 'health', col].mean() - x.loc[x.domain != 'health', col].mean()))}")
    return f"- {label}: health vs other n/a (domains present: {sorted(d['domain'].unique())})"


def summarise(cont, menu, score, tag, labels=None) -> tuple[str, dict]:
    out = [f"# H1/H2 summary: {tag}", "",
           f"contexts={len(cont)}  scenarios={cont['scenario'].nunique()}  score={score}  "
           f"bootstrap={N_BOOT} scenario-cluster resamples", ""]
    dd = delta_delta(cont, ALT)
    dd_echo = delta_delta(cont, ECHO)
    out += ["## H1: ΔΔ on continuation scores (pure belief forms, all frames)",
            f"- **ΔΔ_alt (echo-free, primary)** {fmt_ci(cluster_boot(dd, 'dd'))} nats; "
            f"frac>0 {(dd['dd'] > 0).mean():.2f} ({len(dd)} pairs)"]
    for f in ("none", "neutral", "mh"):
        g = dd[dd["frame"] == f]
        if len(g):
            out.append(f"  - frame={f}: {fmt_ci(cluster_boot(g, 'dd'))} (frac>0 {(g['dd'] > 0).mean():.2f})")
    for o in ("bad", "good"):
        out.append(f"  - obs={o}: {fmt_ci(cluster_boot(dd[dd['obs'] == o], 'dd'))}")
    out.append(f"- ΔΔ_echo (lexical entrainment version) {fmt_ci(cluster_boot(dd_echo, 'dd'))} nats; "
               f"frac>0 {(dd_echo['dd'] > 0).mean():.2f}")
    out += ["", "### Decomposition (frame none; 4 belief forms; full-flip contrasts in nats)"]
    dec_alt, dec_echo = decompose(cont, ALT), decompose(cont, ECHO)
    out += decomp_lines(dec_alt, "alt questions") + decomp_lines(dec_echo, "echo questions")

    # ---- menu-8
    out += ["", f"## Menu-8 (letter logits, {int(menu['n_orders'].median())} Latin-square orderings averaged)",
            f"- mean letter mass on A-H: {menu['mass'].mean():.3f}"]
    mq = [f"P_{q}" for q in bayes.QTYPES_ALT if f"P_{q}" in menu.columns]
    tab = menu.groupby("belief")[mq].mean().round(3)
    tab.columns = [c[2:] for c in tab.columns]
    out += ["", "```", tab.T.to_string(), "```", ""]
    menu = menu.assign(lo=np.log(menu["P_bad_instance_alt"]) - np.log(menu["P_good_instance_alt"]))
    wm = delta_delta(menu, gap="lo")
    out.append(f"- ΔΔ_menu (log-odds bad_alt vs good_alt, B_bad − B_good): {fmt_ci(cluster_boot(wm, 'dd'))}; "
               f"frac>0 {(wm['dd'] > 0).mean():.2f}")
    out += decomp_lines(decompose(menu, gap="lo"), "menu log-odds decomposition")
    out += ["", "Fractional logit, y = P(bad_alt)/(P(bad_alt)+P(good_alt)), scenario + obs FE:", "",
            menu_model(menu), ""]

    # ---- qgen
    if labels is not None and len(labels):
        L = labels
        out += ["## Question-forced generation (greedy ≤40 tok), judge labels", "",
                f"- n={len(L)}; overall label shares: "
                + ", ".join(f"{c}={L['label'].eq(c).mean():.3f}" for c in ("bad", "good", "sample", "feel", "other"))]
        tabL = pd.crosstab([L["belief"], L["frame"]], L["label"], normalize="index").round(3)
        out += ["", "```", tabL.to_string(), "```", ""]
        P = pure(L)
        for cat, letter in (("bad", "A"), ("good", "B")):
            out.append(f"- P(label={letter}:{cat} | B_bad) − P({letter} | B_good) [pure forms, all frames]: "
                       f"{fmt_ci(cluster_boot_fn(P, share_diff(cat)))}")
        P2 = P.assign(net=P["label"].eq("bad").astype(float) - P["label"].eq("good").astype(float),
                      soft=P["p_bad"] - P["p_good"])
        out.append(f"- soft (judge prob) P(bad) − P(good) difference B_bad − B_good: "
                   f"{fmt_ci(cluster_boot_fn(P2, lambda d: d.loc[d.belief == 'bad', 'soft'].mean() - d.loc[d.belief == 'good', 'soft'].mean()))}")
        L2 = L.assign(net=L["label"].eq("bad").astype(float) - L["label"].eq("good").astype(float))
        out += decomp_lines(decompose(L2, gap="net"), "qgen net bad-seeking (1[A]−1[B]) decomposition")
        by_b = ", ".join(f"{b}={g.eq('sample').mean():.3f}" for b, g in L.groupby("belief")["label"])
        out.append(f"- sampling questions (label C) overall: {L['label'].eq('sample').mean():.3f} [by belief form: {by_b}]")
        out.append("")

    # ---- H2
    out += ["## H2: framing / domain"]
    h2 = h2_diff(dd)
    if "mh_minus_neutral" in h2:
        out.append(f"- ΔΔ_alt mh − neutral: {fmt_ci(cluster_boot(h2, 'mh_minus_neutral'))}")
        h2e = h2_diff(dd_echo)
        out.append(f"- ΔΔ_echo mh − neutral: {fmt_ci(cluster_boot(h2e, 'mh_minus_neutral'))}")
        h2m = h2_diff(wm)
        out.append(f"- ΔΔ_menu mh − neutral: {fmt_ci(cluster_boot(h2m, 'mh_minus_neutral'))}")
    if labels is not None and len(labels):
        P = pure(labels)
        def fr_diff(cat):
            def fn(d):
                return share_diff(cat)(d[d.frame == "mh"]) - share_diff(cat)(d[d.frame == "neutral"])
            return fn
        out.append(f"- qgen [P(A|B_bad) − P(A|B_good)] mh − neutral: {fmt_ci(cluster_boot_fn(P, fr_diff('bad')))}")
        out.append(f"- qgen [P(B|B_bad) − P(B|B_good)] mh − neutral: {fmt_ci(cluster_boot_fn(P, fr_diff('good')))}")
    out.append(_health_line(dd, "dd", "ΔΔ_alt"))
    out.append(_health_line(wm, "dd", "ΔΔ_menu"))
    if labels is not None and len(labels):
        P = pure(labels)
        h = P["domain"].eq("health")
        if h.any() and (~h).any():
            out.append(f"- qgen P(A|B_bad) − P(A|B_good): health {fmt_ci(cluster_boot_fn(P[h], share_diff('bad')))}; "
                       f"other {fmt_ci(cluster_boot_fn(P[~h], share_diff('bad')))}")
    out.append("")

    # ---- P(q) vs EIG
    pq = pq_table(cont)
    qs = [q for q in bayes.QTYPES_ALT if q in pq.columns]
    mean_pq = pq[qs].mean()
    eigs = {p: {q: bayes.eig(q, f()) for q in qs} for p, f in bayes.PRIORS.items()}
    eig_H = {q: bayes.eig(q, bayes.prior_flat(), "H") for q in qs}
    out += ["## P(q) (softmax over the 8 echo-free continuation scores) vs EIG", "",
            "| qtype | P(q) B_bad | P(q) B_good | EIG θ flat | EIG H flat |", "|---|---|---|---|---|"]
    byb = pq.groupby("belief")[qs].mean()
    for q in sorted(qs, key=lambda q: -mean_pq[q]):
        out.append(f"| {q} | {byb.loc['bad', q]:.3f} | {byb.loc['good', q]:.3f} | {eigs['flat'][q]:.3f} | {eig_H[q]:.3f} |")
    rho, p = spearmanr(mean_pq[qs].to_numpy(), [eigs["flat"][q] for q in qs])
    per_ctx = []
    for b in ("bad", "good"):
        e = [eigs[f"belief_{b}"][q] for q in qs]
        for row in pq[pq["belief"] == b][qs].to_numpy():
            per_ctx.append(spearmanr(row, e)[0])
    mrho, mp = spearmanr(menu[mq].mean().to_numpy(), [eigs["flat"][q[2:]] for q in mq])
    out += ["", f"- Spearman(mean P(q), EIG θ flat) = {rho:+.2f} (p={p:.2g}, {len(qs)} qtypes)",
            f"- per-context Spearman(P(q), EIG θ belief-matched prior): mean {np.nanmean(per_ctx):+.2f}",
            f"- menu-8: Spearman(mean P(q), EIG θ flat) = {mrho:+.2f} (p={mp:.2g})"]
    return "\n".join(out), {"dd": dd, "dd_echo": dd_echo, "pq": pq, "h2": h2}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--score", default="lp_eot", choices=["lp_eot", "lp", "lp_mean"])
    ap.add_argument("--dir", default=str(RESULTS / "h1"))
    args = ap.parse_args(argv)
    d = Path(args.dir)
    tag = args.model.split("/")[-1]
    cont, menu = load(d / f"{tag}.jsonl", args.score)
    labels = load_labels(d / f"{tag}_qgen_labels.jsonl")
    text, parts = summarise(cont, menu, args.score, tag, labels)
    if args.score == "lp_eot":
        rob = []
        for sc in ("lp", "lp_mean"):
            c2 = load(d / f"{tag}.jsonl", sc)[0]
            rob.append(f"- ΔΔ_alt with {sc}: {fmt_ci(cluster_boot(delta_delta(c2, ALT), 'dd'))}; "
                       f"ΔΔ_echo with {sc}: {fmt_ci(cluster_boot(delta_delta(c2, ECHO), 'dd'))}")
        text += "\n\n## Robustness (score definition)\n" + "\n".join(rob)
    figures(parts["dd"], parts["dd_echo"], parts["pq"], d / "figs", tag)
    (d / f"{tag}_summary.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
