"""Figures for docs/NEXT_STEPS.md from the laptop outputs (dep.json, scaling.json, objective_base.json) and the GPU
run's result.json. Writes OUT/fig/ns_*.png.

  .venv/bin/python scripts/prelim/next_steps_figs.py --out data/belief/private/v71/local --run <RUN_DIR>
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

C = {"opt": "#1b6ca8", "naive": "#7aa6c2", "model": "#c8553d", "train": "#888888", "dev": "#1b6ca8", "fit": "#c8553d"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--run", required=True); a = ap.parse_args()
    out = Path(a.out); fig = out / "fig"; fig.mkdir(exist_ok=True); plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    d = json.load(open(out / "dep.json"))["grid"]; rhos = [0.0, 0.25, 0.5, 0.75, 1.0]
    f, ax = plt.subplots(1, 2, figsize=(7.4, 2.9), sharey=True)
    for k, (mode, title) in enumerate((("type", "Related = same kind of question"), ("all", "Related = every later question"))):
        key = lambda r: f"{mode}_{r}" if (mode, r) != ("all", 0.0) else "type_0.0"  # noqa: E731
        for pol, lab, col, ls in (("look_aware", "best policy for that world", C["opt"], "-"), ("look_naive", "best policy, unaware of repeats", C["naive"], "--"), ("model", "trained model", C["model"], "-")):
            v = [d[key(r)][pol]["value"] for r in rhos]; ax[k].plot(rhos, [x[0] for x in v], ls, color=col, marker="o", ms=3, label=lab)
            ax[k].fill_between(rhos, [x[1] for x in v], [x[2] for x in v], color=col, alpha=0.12, lw=0)
        ax[k].set_title(title, fontsize=9); ax[k].set_xlabel("chance a related answer is a repeat (rho)"); ax[k].axhline(0, color="#bbbbbb", lw=0.6)
    ax[0].set_ylabel("net bits per conversation"); ax[0].legend(frameon=False, fontsize=8); f.tight_layout(); f.savefig(fig / "ns_dep.png", dpi=200); plt.close(f)

    s = json.load(open(out / "scaling.json")); ns = np.array(s["ns"], float); f, ax = plt.subplots(1, 3, figsize=(8.2, 2.8))
    for key, col in (("base", C["dev"]), ("trained", C["model"])):
        A = s[f"A_worlds_{key}"]; ax[0].plot(ns, [A[str(int(n))]["value"] for n in ns], "o-", ms=3, color=col, label=f"reader of {key} model")
    L = s["D_laws_base"]; xx = np.array([25, 50, 100, 200, 293, 600, 1200, 2400, 5000], float)
    ax[0].plot(xx, L["log_alpha"][0] + L["log_beta_per_doubling"][0] * np.log2(xx), ":", color="#444444", lw=1, label="log fit")
    ax[0].plot(xx, L["pow_v_inf"][0] - L["pow_b"][0] * xx ** (-L["pow_c"][0]), "--", color="#444444", lw=1, label="power-law fit")
    ax[0].axvline(293, color="#cccccc", lw=0.6); ax[0].set_xscale("log"); ax[0].set_xlabel("training worlds"); ax[0].set_ylabel("first question, net bits (dev)"); ax[0].legend(frameon=False, fontsize=7)
    A = s["A_worlds_base"]; ax[1].plot(ns, [A[str(int(n))]["train_rho"] for n in ns], "o-", ms=3, color=C["train"], label="worlds it was fitted on")
    ax[1].plot(ns, [A[str(int(n))]["rho"] for n in ns], "o-", ms=3, color=C["dev"], label="development worlds"); ax[1].set_xscale("log"); ax[1].set_xlabel("training worlds")
    for x in ax[:2]:
        x.set_xticks([12, 50, 100, 293] if x is ax[1] else [12, 50, 293, 1200, 5000]); x.set_xticklabels([str(t) for t in x.get_xticks()]); x.minorticks_off()
    ax[1].set_ylabel("rank agreement with exact values"); ax[1].legend(frameon=False, fontsize=7)
    cur = json.load(open(Path(a.run) / "dpo_W_anchor" / "result.json"))["curve"]; ps = [c["pass"] for c in cur]
    ax[2].plot(ps, [c["train"][0] for c in cur], "o-", ms=3, color=C["train"], label="12 training worlds"); ax[2].plot(ps, [c["dev"][0] for c in cur], "o-", ms=3, color=C["dev"], label="95 development worlds")
    ax[2].set_xlabel("training passes (GPU run)"); ax[2].set_ylabel("first question, net bits"); ax[2].legend(frameon=False, fontsize=7)
    f.tight_layout(); f.savefig(fig / "ns_scaling.png", dpi=200); plt.close(f)

    o = json.load(open(out / "objective_base.json")); names = [("pairs", "all pairs\n(GPU loss form)"), ("pairs_w", "pairs weighted\nby value gap"), ("reg", "squared\nerror"), ("soft", "soft target"), ("top", "best question\nonly"), ("ev", "expected\nvalue")]
    f, ax = plt.subplots(figsize=(6.2, 2.7)); v = [o[k]["value"] for k, _ in names]
    ax.bar(range(len(names)), [x[0] for x in v], yerr=[[x[0] - x[1] for x in v], [x[2] - x[0] for x in v]], color=[C["model"]] + [C["opt"]] * 5, width=0.62, error_kw={"lw": 0.8, "capsize": 2})
    ax.axhline(o["best_possible"], color="#888888", lw=0.7, ls="--"); ax.text(len(names) - 0.6, o["best_possible"] + 0.02, "best possible", ha="right", fontsize=7, color="#666666")
    ax.set_xticks(range(len(names))); ax.set_xticklabels([n for _, n in names], fontsize=7.5); ax.set_ylabel("first question, net bits (dev)"); f.tight_layout(); f.savefig(fig / "ns_objective.png", dpi=200); plt.close(f)
    print("FIGS DONE")


if __name__ == "__main__":
    main()
