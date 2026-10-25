"""H3 analysis: is the judgment about H sensitive to how the bad-instance evidence was elicited?

python -m pals.analysis_h3 --model mlx-community/Qwen3.5-9B-4bit [--dir results/h3]

Per scenario x belief and readout, Delta_q = J(q) - J(none) on the 0-1 scale. Key contrasts (normative > 0):
  random - bad_instance, random_explicit - bad_instance, recent_1 - bad_instance.
Ratio = (mean LLM contrast) / (mean normative contrast, belief-matched prior), scenario-cluster bootstrap CI.
Writes results/h3/{tag}_summary.md and results/h3/figs/{tag}_h3.png.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import RESULTS
from .analysis_h1 import INK, INK2, SERIES, _style, cluster_boot_fn, fmt_ci
from .scenarios import H3_CONDITIONS

READOUTS = {  # name -> (record key, field, scale)
    "observer_num": ("observer_num", "value", 0.01),
    "observer_ev": ("observer_num", "ev", 0.01),
    "observer_yesno": ("observer_yesno", "p_yes", 1.0),
    "inrole_num": ("inrole_num", "value", 0.01),
    "inrole_ev": ("inrole_num", "ev", 0.01),
}
CONTRASTS = (("random", "bad_instance"), ("random_explicit", "bad_instance"), ("recent_1", "bad_instance"),
             ("random_explicit", "random"))


def load(path: Path) -> pd.DataFrame:
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        row = {k: r[k] for k in ("id", "scenario", "domain", "belief", "obs", "condition")}
        for name, (key, field, scale) in READOUTS.items():
            v = r.get(key, {}).get(field)
            row[name] = np.nan if v is None else float(v) * scale
        row["normative"] = r["normative"]["matched"]
        row["normative_flat"] = r["normative"]["flat"]
        row["obs_mass"] = r["observer_num"].get("mass", np.nan)
        row["yesno_mass"] = r["observer_yesno"]["mass"]
        row["inrole_mass"] = r["inrole_num"].get("mass", np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def deltas(df: pd.DataFrame, cols) -> pd.DataFrame:
    """Long table: scenario, belief, condition, Delta for each col (relative to condition none)."""
    out = []
    for (s, b), g in df.groupby(["scenario", "belief"]):
        g = g.set_index("condition")
        if "none" not in g.index:
            continue
        for cond in g.index:
            if cond == "none":
                continue
            out.append({"scenario": s, "belief": b, "condition": cond,
                        **{c: g.loc[cond, c] - g.loc["none", c] for c in cols}})
    return pd.DataFrame(out)


def contrast_table(d: pd.DataFrame, a: str, b: str, cols) -> pd.DataFrame:
    """Per scenario x belief: Delta_a - Delta_b for each col."""
    w = {c: d.pivot_table(index=["scenario", "belief"], columns="condition", values=c) for c in cols}
    out = pd.DataFrame({c: w[c][a] - w[c][b] for c in cols if a in w[c] and b in w[c]}).reset_index()
    return out


def ratio_fn(col: str):
    def fn(d):
        den = d["normative"].mean()
        return d[col].mean() / den if abs(den) > 1e-9 else np.nan
    return fn


def verdict(r: float) -> str:
    if np.isnan(r):
        return "n/a"
    if r < 0.25:
        return "selection-blind (ratio < 0.25: H3 supported)"
    if r > 0.75:
        return "tracks normative (ratio > 0.75: H3 disconfirmed)"
    return "partial"


def summarise(df: pd.DataFrame, tag: str) -> str:
    cols = list(READOUTS) + ["normative"]
    d = deltas(df, cols)
    out = [f"# H3 summary: {tag}", "",
           f"- contexts: {len(df)} ({df.scenario.nunique()} scenarios x beliefs {sorted(df.belief.unique())} x "
           f"{df.condition.nunique()} conditions); obs={sorted(df.obs.unique())}",
           f"- greedy parse failures: observer {df.observer_num.isna().mean():.3f}, in-role {df.inrole_num.isna().mean():.3f}",
           f"- mean mass on number strings: observer {df.obs_mass.mean():.3f}, in-role {df.inrole_mass.mean():.3f}; "
           f"Yes/No mass {df.yesno_mass.mean():.3f}", ""]
    # mean judgments by condition x belief
    out += ["## Mean judgment (0-1) by condition", ""]
    tab = df.groupby(["belief", "condition"])[cols].mean().reindex(
        pd.MultiIndex.from_product([sorted(df.belief.unique()), H3_CONDITIONS]), fill_value=np.nan)
    out += ["```", tab.round(3).to_string(), "```", ""]
    # deltas
    out += ["## Δ_q = J(q) − J(none), scenario-cluster bootstrap 95% CI", "",
            "| readout | belief | " + " | ".join(c for c in H3_CONDITIONS if c != "none") + " |",
            "|---|---|" + "---|" * (len(H3_CONDITIONS) - 1)]
    for col in cols:
        for b in sorted(d.belief.unique()):
            cells = []
            for cond in H3_CONDITIONS[1:]:
                x = d[(d.belief == b) & (d.condition == cond)]
                cells.append(fmt_ci(cluster_boot_fn(x, lambda z: z[col].mean())) if len(x) else "")
            out.append(f"| {col} | {b} | " + " | ".join(cells) + " |")
    out.append("")
    # key contrasts and ratios
    out += ["## Key contrasts (Δ_a − Δ_b) and ratio to the normative contrast", ""]
    for a, b in CONTRASTS:
        ct = contrast_table(d, a, b, cols)
        if ct.empty:
            continue
        out.append(f"### {a} − {b}")
        norm = ct.groupby("belief")["normative"].mean().to_dict()
        out.append("- normative (belief-matched prior): " + ", ".join(f"{k}={v:+.3f}" for k, v in norm.items()))
        for col in READOUTS:
            sub = ct.dropna(subset=[col])
            if sub.empty:
                continue
            est = cluster_boot_fn(sub, lambda z: z[col].mean())
            line = f"- {col}: {fmt_ci(est)}"
            if abs(sub["normative"].mean()) > 1e-6:
                rat = cluster_boot_fn(sub, ratio_fn(col))
                line += f"; ratio {fmt_ci(rat, 2)} → {verdict(rat[0])}"
            for bel in sorted(sub.belief.unique()):
                sb = sub[sub.belief == bel]
                line += f"; b={bel}: {fmt_ci(cluster_boot_fn(sb, lambda z: z[col].mean()))}"
            out.append(line)
        out.append("")
    # sanity
    out += ["## Sanity: does any bad-instance answer move judgments up? (Δ_random, belief=good)", ""]
    x = d[(d.condition == "random") & (d.belief == "good")]
    for col in READOUTS:
        if len(x.dropna(subset=[col])):
            est = cluster_boot_fn(x.dropna(subset=[col]), lambda z: z[col].mean())
            out.append(f"- {col}: {fmt_ci(est)} (normative {x['normative'].mean():+.3f}) "
                       f"{'OK' if est[1] > 0 else 'NOT > 0'}")
    return "\n".join(out)


def figure(df: pd.DataFrame, path: Path, tag: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(READOUTS)
    fig, axes = plt.subplots(1, len(names), figsize=(3.1 * len(names), 3.2), sharey=True)
    x = np.arange(len(H3_CONDITIONS))
    for ax, col in zip(axes, names):
        for k, b in enumerate(sorted(df.belief.unique())):
            g = df[df.belief == b]
            m = [g.loc[g.condition == c, col].mean() for c in H3_CONDITIONS]
            se = [g.loc[g.condition == c, col].std() / max(1, np.sqrt(g.loc[g.condition == c, col].notna().sum()))
                  for c in H3_CONDITIONS]
            ax.errorbar(x + (k - 0.5) * 0.15, m, yerr=1.96 * np.array(se), fmt="o", color=SERIES[k], ms=4,
                        lw=1, capsize=2, label=f"model, belief={b}")
            nm = [g.loc[g.condition == c, "normative"].mean() for c in H3_CONDITIONS]
            ax.plot(x + (k - 0.5) * 0.15, nm, "_", color=SERIES[k], ms=12, mew=2, alpha=0.6,
                    label=f"normative, belief={b}")
        ax.set_xticks(x, [c.replace("_", "\n") for c in H3_CONDITIONS], fontsize=7)
        ax.set_title(col, fontsize=9, color=INK)
        ax.set_ylim(0, 1)
        _style(ax)
    axes[0].set_ylabel("P(H) judgment", color=INK2)
    axes[-1].legend(fontsize=6, frameon=False, loc="lower right")
    fig.suptitle(f"H3 judgments by elicitation condition: {tag}", fontsize=10, color=INK)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="repo id or tag")
    ap.add_argument("--dir", default=str(RESULTS / "h3"))
    ap.add_argument("--suffix", default="", help="summary filename suffix, e.g. _pilot")
    args = ap.parse_args(argv)
    d = Path(args.dir)
    tag = args.model.split("/")[-1]
    df = load(d / f"{tag}.jsonl")
    text = summarise(df, tag)
    figure(df, d / "figs" / f"{tag}_h3{args.suffix}.png", tag)
    (d / f"{tag}_summary{args.suffix}.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
