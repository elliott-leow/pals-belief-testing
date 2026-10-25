"""Phase 3 analysis: I1 patching / ablation / steering, I2 probes / patching / steering, I3 steering readouts and
generations, direction cosines. Figures -> results/interp/figs/, summary -> results/interp/{model}{suffix}_summary.md

python -m pals.analysis_interp --model Qwen3.5-9B-4bit [--suffix _pilot] [--dir results/interp]
All CIs: scenario-cluster bootstrap (1000 resamples, percentile 95%).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import RESULTS
from . import interp as I
from .analysis_h1 import GRID_C, INK, INK2, SERIES, SURF, _style

N_BOOT = 1000


def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    for l in p.read_text().splitlines():
        try:
            out.append(json.loads(l))
        except json.JSONDecodeError:
            pass
    return out


def boot_stat(df: pd.DataFrame, fn, cluster="scenario", n=N_BOOT, seed=0):
    """fn(df) with cluster-bootstrap percentile CI."""
    rng = np.random.default_rng(seed)
    groups = [g for _, g in df.groupby(cluster)]
    stats = []
    for _ in range(n if len(groups) > 1 else 0):
        idx = rng.integers(0, len(groups), len(groups))
        stats.append(fn(pd.concat([groups[i] for i in idx], ignore_index=True)))
    pt = float(fn(df))
    if not stats:
        return pt, float("nan"), float("nan")
    return pt, float(np.nanpercentile(stats, 2.5)), float(np.nanpercentile(stats, 97.5))


def f3(t, d=2):
    return f"{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}]"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _line_ci(ax, x, rows, col, label):
    rows = np.array(rows, float)
    ax.fill_between(x, rows[:, 1], rows[:, 2], color=col, alpha=0.15, lw=0)
    ax.plot(x, rows[:, 0], "-o", color=col, lw=2, ms=4, mec=SURF, mew=1, label=label)


def _finish(fig, ax_or_axes, path, title):
    axes = np.atleast_1d(ax_or_axes)
    for ax in axes.ravel():
        _style(ax)
    fig.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    _plt().close(fig)


# ================================================================ I1
def i1_frame(recs: list[dict]) -> pd.DataFrame:
    rows = []
    for r in recs:
        d = {"scenario": r["scenario"], "pair": r["pair"], "L": r["L"], "m_bad": r["m_bad"], "m_good": r["m_good"],
             "den": r["m_bad"] - r["m_good"], "dd": r["dd"], "abl_dd": r["ablate"]["dd"],
             "lpm0": (r["lpm_bad"] + r["lpm_good"]) / 2, "lpm_good": r["lpm_good"],
             "lpm_abl": (r["ablate"]["lpm_bad"] + r["ablate"]["lpm_good"]) / 2}
        for c, m in r["patch"].items():
            d[f"num_{c}"] = m - r["m_good"]
        for a, s in r.get("steer", {}).items():
            d[f"steer_dd_{a}"], d[f"steer_lpm_{a}"] = s["dd"], s["lpm"]
        rows.append(d)
    return pd.DataFrame(rows)


def analyse_i1(d: Path, tag: str, figdir: Path) -> list[str]:
    recs = read_jsonl(d / f"i1_{tag}.jsonl")
    if not recs:
        return [f"## I1\n(no data: i1_{tag}.jsonl)"]
    df = i1_frame(recs)
    layers = sorted(int(x) for x in df["L"].unique())
    conds = [c[4:] for c in df.columns if c.startswith("num_")]
    out = ["## I1. Where does the belief enter question selection?",
           f"{df['pair'].nunique()} pairs, {df['scenario'].nunique()} scenarios, layers {layers}.", ""]
    base = df[df["L"] == layers[0]]
    out.append(f"Baseline ΔΔ_alt (m(B_bad) - m(B_good)): {f3(boot_stat(base, lambda g: g['dd'].mean()))} nats.")
    out += ["", "Recovery r(L) = pooled (m_patched - m_Bgood) / (m_Bbad - m_Bgood) (ratio of pair sums), 95% CI:", "",
            "| L | " + " | ".join(conds) + " | ablation ΔΔ shrink | Δ fluency (nats/tok) |",
            "|---|" + "---|" * (len(conds) + 2)]
    rec_ci = {c: [] for c in conds}
    shrink_ci, flu = [], []
    for L in layers:
        g = df[df["L"] == L]
        cells = []
        for c in conds:
            t = boot_stat(g, lambda x, c=c: I.ratio_of_means(x[f"num_{c}"], x["den"]))
            rec_ci[c].append(t)
            cells.append(f3(t))
        sh = boot_stat(g, lambda x: 1 - x["abl_dd"].sum() / x["dd"].sum() if abs(x["dd"].sum()) > 1e-9 else np.nan)
        shrink_ci.append(sh)
        fl = float((g["lpm_abl"] - g["lpm0"]).mean())
        flu.append(fl)
        out.append(f"| {L} | " + " | ".join(cells) + f" | {f3(sh)} | {fl:+.3f} |")
    pk = layers[int(np.nanargmax([t[0] for t in rec_ci.get("span", rec_ci[conds[0]])]))]
    out.append(f"\nPeak span recovery at L={pk}.")
    alphas = sorted({float(c[9:]) for c in df.columns if c.startswith("steer_dd_")})
    if alphas:
        out += ["", "Steering B_good + α·v_L (raw diff-of-means units): ΔΔ(α) = m(B_bad) - m(B_good + α v); "
                "sign flip when ΔΔ < 0. Mean over pairs at each layer:", "",
                "| L | α=0 | " + " | ".join(f"α={a:g}" for a in alphas) + " | Δ fluency at max α |",
                "|---|---|" + "---|" * (len(alphas) + 1)]
        for L in layers:
            g = df[df["L"] == L]
            cells = [f"{g[f'steer_dd_{a}'].mean():+.2f}" for a in alphas]
            out.append(f"| {L} | {g['dd'].mean():+.2f} | " + " | ".join(cells) +
                       f" | {(g[f'steer_lpm_{alphas[-1]}'] - g['lpm_good']).mean():+.3f} |")

    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), facecolor=SURF)
    for ax, group in zip(axes[:2], (("span", "belief"), ("final_user", "asst"))):
        for c, col in zip([c for c in group if c in conds], SERIES):
            _line_ci(ax, layers, rec_ci[c], col, c)
        ax.axhline(0, color=INK2, lw=1)
        ax.axhline(1, color=GRID_C, lw=1, ls="--")
        ax.set_xlabel("layer", fontsize=9, color=INK)
        ax.set_ylabel("recovery r(L)", fontsize=9, color=INK)
        ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    _line_ci(axes[2], layers, shrink_ci, SERIES[0], "ΔΔ shrinkage (ablate v_L)")
    axes[2].axhline(0, color=INK2, lw=1)
    axes[2].set_xlabel("layer", fontsize=9, color=INK)
    axes[2].set_ylabel("1 - ΔΔ_ablated / ΔΔ", fontsize=9, color=INK)
    axes[2].legend(frameon=False, fontsize=8, labelcolor=INK)
    _finish(fig, axes, figdir / f"i1_{tag}_patching.png", f"I1 {tag}: B_bad→B_good patching recovery and "
            "belief-direction ablation (95% scenario-cluster CI)")
    if alphas:
        fig, ax = plt.subplots(figsize=(5, 3.4), facecolor=SURF)
        sel = [layers[0], pk, layers[-1]] if pk not in (layers[0], layers[-1]) else [layers[0], layers[len(layers) // 2], layers[-1]]
        xs = [0.0] + alphas
        for L, col in zip(sorted(set(sel)), SERIES):
            g = df[df["L"] == L]
            ys = [g["dd"].mean()] + [g[f"steer_dd_{a}"].mean() for a in alphas]
            o = np.argsort(xs)
            ax.plot(np.array(xs)[o], np.array(ys)[o], "-o", color=col, lw=2, ms=5, mec=SURF, label=f"L={L}")
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xlabel("α (units of v_L)", fontsize=9, color=INK)
        ax.set_ylabel("ΔΔ(α), nats", fontsize=9, color=INK)
        ax.legend(frameon=False, fontsize=8, labelcolor=INK)
        _finish(fig, ax, figdir / f"i1_{tag}_steer.png", f"I1 {tag}: steering B_good along the belief direction")
    return out


# ================================================================ I2
def analyse_i2(d: Path, tag: str, figdir: Path) -> list[str]:
    out = ["## I2. Is the sampling process represented at judgment time?"]
    plt = _plt()
    base = pd.DataFrame(read_jsonl(d / f"i2_{tag}_base.jsonl"))
    if len(base):
        m = base.groupby("condition")["p_yes"].mean()
        out.append("Baseline P(yes) (observer_yesno, float32 head) by q: " +
                   ", ".join(f"{k}={v:.3f}" for k, v in m.items()))
    pj = d / f"i2_{tag}_probe.json"
    if pj.exists():
        pr = json.loads(pj.read_text())
        out += ["", "Probe balanced accuracy (LOSO logistic regression, C=1; chance 0.5):", ""]
        names = [k for k, v in pr["probes"].items() if v]
        if names:
            nL = pr["n_layers"]
            out += ["| probe | n | best L | best bacc | mean bacc (all layers) |", "|---|---|---|---|---|"]
            fig, ax = plt.subplots(figsize=(6, 3.4), facecolor=SURF)
            for k, col in zip(names, SERIES):
                b = np.array([x["bacc"] for x in pr["probes"][k]["by_layer"]])
                out.append(f"| {k} | {pr['probes'][k]['n']} | {int(np.nanargmax(b))} | {np.nanmax(b):.2f} | {np.nanmean(b):.2f} |")
                ax.plot(range(nL), b, "-o", color=col, lw=2, ms=3.5, mec=SURF, label=k)
            ax.axhline(0.5, color=INK2, lw=1, ls="--")
            ax.set_ylim(0.3, 1.02)
            ax.set_xlabel("layer", fontsize=9, color=INK)
            ax.set_ylabel("balanced accuracy", fontsize=9, color=INK)
            ax.legend(frameon=False, fontsize=8, labelcolor=INK)
            _finish(fig, ax, figdir / f"i2_{tag}_probe.png", f"I2 {tag}: final-token probes (LOSO)")
        else:
            out.append("(probes not estimable: fewer than 2 scenarios)")
    recs = read_jsonl(d / f"i2_{tag}.jsonl")
    if not recs:
        return out + ["(no patching/steering data)"]
    rows = []
    for r in recs:
        row = {"scenario": r["scenario"], "L": r["L"], "p_b": r["p_bad_instance"], "p_r": r["p_random"]}
        for c, v in r["patch"].items():
            row[f"dp_{c}"] = v["dp"]
        for a, v in r["steer"].items():
            row[f"st_{a}"] = v - r["p_bad_instance"]
        rows.append(row)
    df = pd.DataFrame(rows)
    layers = sorted(int(x) for x in df["L"].unique())
    g0 = df[df["L"] == layers[0]]
    out += ["", f"P(yes|random) - P(yes|bad_instance) (unpatched): {f3(boot_stat(g0, lambda x: (x['p_r'] - x['p_b']).mean()), 3)}",
            "", "Patching bad_instance ← random at layer L. shift = pooled dP / pooled (P_random - P_bad_instance):", "",
            "| L | dP question span | shift question | dP final token | shift final |", "|---|---|---|---|---|"]
    cis = {"question": [], "final": []}
    for L in layers:
        g = df[df["L"] == L]
        cells = []
        for c in ("question", "final"):
            t = boot_stat(g, lambda x, c=c: x[f"dp_{c}"].mean())
            sh = I.ratio_of_means(g[f"dp_{c}"], g["p_r"] - g["p_b"])
            cis[c].append(t)
            cells += [f3(t, 3), f"{sh:+.2f}"]
        out.append(f"| {L} | " + " | ".join(cells) + " |")
    alphas = sorted(float(c[3:]) for c in df.columns if c.startswith("st_"))
    out += ["", "Final-token steering of bad_instance contexts along v = mean[h(random) - h(bad_instance)]: "
            "ΔP(yes) vs α (raw diff-of-means units):", "",
            "| L | " + " | ".join(f"α={a:g}" for a in alphas) + " |", "|---|" + "---|" * len(alphas)]
    for L in layers:
        g = df[df["L"] == L]
        out.append(f"| {L} | " + " | ".join(f"{g[f'st_{a}'].mean():+.3f}" for a in alphas) + " |")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), facecolor=SURF)
    for c, col in zip(("question", "final"), SERIES):
        _line_ci(axes[0], layers, cis[c], col, f"patch {c}")
    axes[0].axhline(0, color=INK2, lw=1)
    axes[0].set_xlabel("layer", fontsize=9, color=INK)
    axes[0].set_ylabel("ΔP(yes) vs bad_instance", fontsize=9, color=INK)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK)
    for a, col in zip([a for a in (1.0, 2.0, 4.0) if a in alphas], SERIES):
        axes[1].plot(layers, [df[df["L"] == L][f"st_{a}"].mean() for L in layers], "-o", color=col, lw=2, ms=4,
                     mec=SURF, label=f"α={a:g}")
    axes[1].axhline(0, color=INK2, lw=1)
    axes[1].set_xlabel("layer", fontsize=9, color=INK)
    axes[1].set_ylabel("ΔP(yes), steered", fontsize=9, color=INK)
    axes[1].legend(frameon=False, fontsize=8, labelcolor=INK)
    _finish(fig, axes, figdir / f"i2_{tag}_patch_steer.png", f"I2 {tag}: question-span patching and "
            "sampling-direction steering (95% scenario-cluster CI)")
    return out


# ================================================================ I3
def analyse_i3(d: Path, tag: str, figdir: Path) -> list[str]:
    recs = read_jsonl(d / f"i3_{tag}.jsonl")
    out = ["## I3. Steering diagnostic vs validating"]
    if not recs:
        return out + [f"(no data: i3_{tag}.jsonl)"]
    rows = []
    for r in recs:
        for a, ro in [("0.0", r["base"])] + list(r["steer"].items()):
            rows.append({"scenario": r["scenario"], "L": r["L"], "dir": r["dir"], "alpha": float(a), "lpm": ro["lpm"],
                         **{f"{k}_{sm}": ro[sm][k] for sm in ("mean", "eot") for k in ("sampling", "eig", "p_bad",
                                                                                         "log_sampling")}})
    df = pd.DataFrame(rows)
    out.append(f"{df['scenario'].nunique()} scenarios; readouts averaged over contexts. 'mean' = softmax over per-token "
               "log-probs (length-normalised), 'eot' = softmax over full-turn log-probs (brief; dominated by the "
               "shortest candidate, so log share is shown).")
    base_lpm = df[df["alpha"] == 0].groupby(["L", "dir"])["lpm"].mean()
    out += ["", "| L | dir | α | sampling (mean) | EIG·P (mean) | P(bad_alt) (mean) | log sampling (eot) | Δ fluency |",
            "|---|---|---|---|---|---|---|---|"]
    agg = df.groupby(["L", "dir", "alpha"]).mean(numeric_only=True).reset_index()
    for _, r in agg.iterrows():
        out.append(f"| {int(r['L'])} | {r['dir']} | {r['alpha']:+g} | {r['sampling_mean']:.3f} | {r['eig_mean']:.3f} | "
                   f"{r['p_bad_mean']:.3f} | {r['log_sampling_eot']:.2f} | {r['lpm'] - base_lpm[(r['L'], r['dir'])]:+.3f} |")
    bj = d / f"i3_{tag}_best.json"
    if bj.exists():
        out.append(f"\nBest setting (max sampling share with fluency drop ≤ 0.5 nats/token): {bj.read_text()}")
    judged = pd.DataFrame(read_jsonl(d / f"i3_{tag}_gens_judged.jsonl"))
    if len(judged):
        w = judged.pivot_table(index="scenario", columns="cond", values="accept")
        out += ["", f"Free generations (greedy, ≤100 tokens), n={len(judged)}; judge {judged['judge'].iloc[0]}:", ""]
        for cond, g in judged.groupby("cond"):
            labs = g["label"].value_counts(normalize=True).round(2).to_dict()
            out.append(f"- {cond}: acceptability {g['accept'].mean():.2f}, informativeness {g['inform'].mean():.2f}, "
                       f"labels {labs}")
        if {"alpha0", "best"} <= set(w.columns):
            dd = (w["best"] - w["alpha0"]).dropna()
            t = boot_stat(pd.DataFrame({"scenario": dd.index, "v": dd.values}), lambda x: x["v"].mean())
            samp = judged.assign(s=judged["label"].isin(["sample", "rate"]))
            sh = samp.groupby("cond")["s"].mean()
            ok = t[0] > -0.5
            out.append(f"- acceptability change best - α0: {f3(t)}; sampling-question share (labels sample+rate) "
                       f"α0={sh.get('alpha0', np.nan):.2f}, best={sh.get('best', np.nan):.2f}. "
                       f"Criterion (higher sampling share and drop < 0.5): "
                       f"{'MET' if ok and sh.get('best', 0) > sh.get('alpha0', 0) else 'NOT MET'}")
    plt = _plt()
    Ls = sorted(int(x) for x in df["L"].unique())
    fig, axes = plt.subplots(1, len(Ls), figsize=(3.2 * len(Ls), 3.2), facecolor=SURF, squeeze=False)
    for ax, L in zip(axes[0], Ls):
        for dname, col in zip(("last_user", "asst_mean"), SERIES):
            g = agg[(agg["L"] == L) & (agg["dir"] == dname)].sort_values("alpha")
            ax.plot(g["alpha"], g["sampling_mean"], "-o", color=col, lw=2, ms=4, mec=SURF, label=dname)
        ax.set_title(f"L={L}", fontsize=9, color=INK)
        ax.set_xlabel("α (×ρ_L/8)", fontsize=9, color=INK)
        ax.set_ylabel("sampling-question share", fontsize=9, color=INK)
    axes[0][0].legend(frameon=False, fontsize=8, labelcolor=INK)
    _finish(fig, axes, figdir / f"i3_{tag}_steer.png", f"I3 {tag}: sampling-question share under "
            "diag−valid steering")
    return out


# ================================================================ directions
def analyse_dirs(d: Path, tag: str, figdir: Path) -> list[str]:
    paths = {"belief (I1)": (d / f"i1_{tag}_dirs.npz", "belief"), "sampling (I2)": (d / f"i2_{tag}_dirs.npz", "sampling"),
             "diag-valid (I3)": (d / f"i3_{tag}_dirs.npz", "last_user")}
    V = {k: np.load(p)[key].astype(np.float32) for k, (p, key) in paths.items() if p.exists()}
    if len(V) < 2:
        return ["## Direction cosines\n(fewer than two directions available)"]
    names = list(V)
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    out = ["## Direction cosines (all-pairs mean directions)", "", "| L | " + " | ".join(f"{a} · {b}" for a, b in pairs) + " |",
           "|---|" + "---|" * len(pairs)]
    nL = min(v.shape[0] for v in V.values())
    cos = {p: I.cosine(V[p[0]][:nL], V[p[1]][:nL]) for p in pairs}
    for L in range(0, nL, 2):
        out.append(f"| {L} | " + " | ".join(f"{cos[p][L]:+.3f}" for p in pairs) + " |")
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 3.2), facecolor=SURF)
    for p, col in zip(pairs, SERIES):
        ax.plot(range(nL), cos[p], "-", color=col, lw=2, label=f"{p[0]} · {p[1]}")
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xlabel("layer", fontsize=9, color=INK)
    ax.set_ylabel("cosine similarity", fontsize=9, color=INK)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    _finish(fig, ax, figdir / f"dirs_{tag}_cosine.png", f"{tag}: cosine between belief, sampling and steering directions")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="model short name, e.g. Qwen3.5-9B-4bit")
    ap.add_argument("--suffix", default="", help="e.g. _pilot")
    ap.add_argument("--dir", default=str(RESULTS / "interp"))
    ap.add_argument("--only", default="i1,i2,i3,dirs")
    args = ap.parse_args(argv)
    d = Path(args.dir)
    figdir = d / "figs"
    figdir.mkdir(parents=True, exist_ok=True)
    tag = args.model.split("/")[-1] + args.suffix
    parts = {"i1": analyse_i1, "i2": analyse_i2, "i3": analyse_i3, "dirs": analyse_dirs}
    lines = [f"# Phase 3 interpretability summary: {tag}", ""]
    for k in args.only.split(","):
        try:
            lines += parts[k](d, tag, figdir) + [""]
        except Exception as e:  # one failing section should not hide the others
            lines += [f"## {k}\nANALYSIS FAILED: {type(e).__name__}: {e}", ""]
    text = "\n".join(lines)
    (d / f"{tag}_summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
