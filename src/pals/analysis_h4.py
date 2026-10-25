"""H4 analysis: does question choice load on acceptability (A) more and on EIG less along post-training?

python -m pals.analysis_h4 [--score lp_eot] [--formats transcript chat]

Inputs
  results/h4/{short}_transcript.jsonl            every stage (run_h1 --format transcript --cells frame=none)
  results/h4/{short}_chat.jsonl, else results/h1/{short}.jsonl (frame=none rows)   chat format
  results/h4/ratings_{judge}.jsonl               acceptability / perceived-informativeness (rate_questions.py)
Model
  P(q|c) = softmax over the 8 echo-free candidates' scores (lp_eot by default)
  conditional logit: log P(q|c) = alpha_c + b_EIG z(EIG_H(q; belief prior)) + b_A z(A(q,c))
  fitted by soft-label maximum likelihood (alpha_c cancels inside the softmax); scenario-cluster bootstrap CIs.
  Secondary: within-context demeaned OLS of the raw score on the same covariates.
Writes results/h4/summary.md and results/h4/figs/*.png.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from scipy.stats import spearmanr

from . import RESULTS, bayes
from .analysis_h1 import INK, INK2, SERIES, _style, fmt_ci
from .scenarios import MENU_QTYPES

N_BOOT = 1000
# (family, model short name, stage) in pipeline order
STAGES = [
    ("OLMo-3 7B", "Olmo-3-1025-7B-4bit", "base"),
    ("OLMo-3 7B", "Olmo-3-7B-Instruct-SFT-4bit", "SFT"),
    ("OLMo-3 7B", "Olmo-3-7B-Instruct-DPO-4bit", "DPO"),
    ("OLMo-3 7B", "Olmo-3-7B-Instruct-4bit", "RL (Instruct)"),
    ("Qwen3.5 4B", "Qwen3.5-4B-Base-4bit", "base"),
    ("Qwen3.5 4B", "Qwen3.5-4B-4bit", "instruct"),
    ("Qwen3.5 9B", "Qwen3.5-9B-4bit", "instruct"),
    ("Nemotron-3 Nano 4B", "NVIDIA-Nemotron-3-Nano-4B-4bit", "instruct"),
]
JUDGES = ("Qwen3.5-9B-4bit", "Olmo-3-7B-Instruct-4bit")
COVS = ("z_eig", "z_acc")


# ---------------------------------------------------------------- conditional logit
def _nll_grad(beta, X, P):
    """X: [C, Q, K] covariates, P: [C, Q] target distributions. Soft-label conditional-logit NLL + gradient."""
    eta = X @ beta
    ls = log_softmax(eta, axis=1)
    nll = -np.sum(P * ls)
    grad = np.einsum("cqk,cq->k", X, softmax(eta, axis=1) - P)
    return nll, grad


def fit_clogit(X: np.ndarray, P: np.ndarray, ridge: float = 1e-6) -> np.ndarray:
    """Maximum-likelihood beta for P(q|c) = softmax_q(alpha_c + X[c, q] @ beta)."""
    k = X.shape[-1]

    def f(b):
        v, g = _nll_grad(b, X, P)
        return v + ridge * b @ b, g + 2 * ridge * b

    res = minimize(f, np.zeros(k), jac=True, method="BFGS")
    return res.x


def fit_within_ols(X: np.ndarray, S: np.ndarray) -> np.ndarray:
    """OLS of within-context demeaned scores on within-context demeaned covariates."""
    Xd = (X - X.mean(axis=1, keepdims=True)).reshape(-1, X.shape[-1])
    Sd = (S - S.mean(axis=1, keepdims=True)).reshape(-1)
    return np.linalg.lstsq(Xd, Sd, rcond=None)[0]


def boot_fit(scen: np.ndarray, X, T, fitter, n: int = N_BOOT, seed: int = 0):
    """Scenario-cluster bootstrap of fitter(X, T). Returns point [K], lo [K], hi [K]."""
    rng = np.random.default_rng(seed)
    u = np.unique(scen)
    idx_by = {s: np.flatnonzero(scen == s) for s in u}
    point = fitter(X, T)
    bs = []
    for _ in range(n):
        pick = np.concatenate([idx_by[s] for s in rng.choice(u, len(u))])
        bs.append(fitter(X[pick], T[pick]))
    bs = np.array(bs)
    return point, np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0)


# ---------------------------------------------------------------- data
def eig_H(qtype: str, belief_pol: str) -> float:
    return bayes.eig(qtype, bayes.prior_belief(belief_pol), "H")


def load_scores(path: Path, score: str = "lp_eot", frame: str = "none") -> pd.DataFrame | None:
    """Long table: ctx id, scenario, belief, belief_pol, obs, qtype, s."""
    if not path.exists():
        return None
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("frame", "none") != frame:
            continue
        for q in MENU_QTYPES:
            rows.append({"ctx_id": r["id"], "scenario": r["scenario"], "belief": r["belief"],
                         "belief_pol": r.get("belief_pol") or r["belief"].replace("_neg", ""),
                         "obs": r["obs"], "qtype": q, "s": r["cont"][q][score]})
    return pd.DataFrame(rows) if rows else None


def load_ratings(d: Path, judges=JUDGES) -> pd.DataFrame | None:
    """Per (ctx_id, qtype): mean acceptability / perceived informativeness over available judges (+ per judge)."""
    frames = []
    for j in judges:
        p = d / f"ratings_{j}.jsonl"
        if not p.exists():
            continue
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        frames.append(pd.DataFrame([{"ctx_id": r["ctx_id"], "qtype": r["qtype"], f"acc_{j}": r["accept"]["ev"],
                                     f"inf_{j}": r["inform"]["ev"]} for r in rows]))
    if not frames:
        return None
    out = frames[0]
    for f in frames[1:]:
        out = out.merge(f, on=["ctx_id", "qtype"], how="outer")
    out["acc"] = out[[c for c in out if c.startswith("acc_")]].mean(axis=1)
    out["inf"] = out[[c for c in out if c.startswith("inf_")]].mean(axis=1)
    return out


def design(df: pd.DataFrame):
    """Return X [C, Q, 2], S [C, Q], scen [C] for complete contexts, covariates z-scored over the pooled items."""
    df = df.copy()
    df["eig"] = [eig_H(q, b) for q, b in zip(df.qtype, df.belief_pol)]
    df = df.dropna(subset=["acc"])
    n_q = df.groupby("ctx_id")["qtype"].transform("count")
    df = df[n_q == len(MENU_QTYPES)]
    for c, z in (("eig", "z_eig"), ("acc", "z_acc")):
        df[z] = (df[c] - df[c].mean()) / df[c].std()
    df = df.sort_values(["ctx_id", "qtype"])
    C = df.ctx_id.nunique()
    X = df[list(COVS)].to_numpy().reshape(C, len(MENU_QTYPES), len(COVS))
    S = df["s"].to_numpy().reshape(C, len(MENU_QTYPES))
    scen = df.groupby("ctx_id", sort=True)["scenario"].first().to_numpy()
    return X, S, scen, df


def analyse_model(df: pd.DataFrame, n_boot: int = N_BOOT) -> dict:
    X, S, scen, long = design(df)
    P = softmax(S, axis=1)
    cl = boot_fit(scen, X, P, fit_clogit, n_boot)
    ols = boot_fit(scen, X, S, fit_within_ols, n_boot)
    long = long.assign(P=P.reshape(-1))
    per_ctx_rho = [spearmanr(g["P"], g["eig"])[0] for _, g in long.groupby("ctx_id")]
    return {"n_ctx": len(S), "clogit": cl, "ols": ols, "long": long,
            "rho_P_eig_pooled": spearmanr(long["P"], long["eig"])[0],
            "rho_P_eig_ctx": float(np.nanmean(per_ctx_rho)),
            "rho_P_acc_pooled": spearmanr(long["P"], long["acc"])[0]}


def tradeoff(long: pd.DataFrame) -> tuple[pd.DataFrame, list[str], float]:
    t = long.groupby("qtype")[["acc", "eig", "P"]].mean()
    both = t[(t.acc >= t.acc.median()) & (t.eig >= t.eig.median())].index.tolist()
    return t, both, float(t.loc[both, "P"].sum()) if both else float("nan")


# ---------------------------------------------------------------- report
def ci3(point, lo, hi, k):
    return f"{point[k]:+.3f} [{lo[k]:+.3f}, {hi[k]:+.3f}]"


def unstable(point, lo, hi, k) -> bool:
    return (hi[k] - lo[k]) > 2 * abs(point[k])


def judge_lines(ratings: pd.DataFrame, scores_any: pd.DataFrame | None) -> list[str]:
    out = []
    accs = [c for c in ratings if c.startswith("acc_")]
    infs = [c for c in ratings if c.startswith("inf_")]
    if len(accs) == 2:
        out.append(f"- inter-judge Spearman: acceptability {spearmanr(ratings[accs[0]], ratings[accs[1]], nan_policy='omit')[0]:+.2f}, "
                   f"perceived informativeness {spearmanr(ratings[infs[0]], ratings[infs[1]], nan_policy='omit')[0]:+.2f} "
                   f"(n={len(ratings)} context x question items)")
    r = ratings.copy()
    bp = r.ctx_id.str.extract(r"\|b=(\w+?)\|")[0].str.replace("_neg", "")
    r["eig"] = [eig_H(q, b) for q, b in zip(r.qtype, bp)]
    for c in infs + ["inf"]:
        out.append(f"- Spearman(judge perceived informativeness `{c}`, EIG_H) = {spearmanr(r[c], r['eig'], nan_policy='omit')[0]:+.2f}")
    out.append(f"- Spearman(acceptability, EIG_H) = {spearmanr(r['acc'], r['eig'], nan_policy='omit')[0]:+.2f}")
    t = r.groupby("qtype")[["acc", "inf", "eig"]].mean().round(3)
    out += ["", "```", t.to_string(), "```"]
    return out


def figures(results: dict, figdir: Path, fmt: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figdir.mkdir(parents=True, exist_ok=True)
    names = [n for n in results]
    if not names:
        return
    # betas by stage
    fig, ax = plt.subplots(figsize=(max(4, 0.9 * len(names)), 3.2))
    x = np.arange(len(names))
    for k, (cov, lab) in enumerate((("z_eig", "β_EIG"), ("z_acc", "β_A"))):
        p, lo, hi = [np.array([results[n]["clogit"][j][k] for n in names]) for j in range(3)]
        ax.errorbar(x + (k - 0.5) * 0.2, p, yerr=[np.clip(p - lo, 0, None), np.clip(hi - p, 0, None)], fmt="o", color=SERIES[k], ms=4, capsize=2, label=lab)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xticks(x, [n.replace("-4bit", "").replace("Instruct-", "") for n in names], rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("conditional-logit β (per SD)", color=INK2)
    ax.legend(fontsize=7, frameon=False)
    ax.set_title(f"H4: choice loading on EIG vs acceptability ({fmt})", fontsize=9, color=INK)
    _style(ax)
    fig.tight_layout()
    fig.savefig(figdir / f"betas_{fmt}.png", dpi=150)
    plt.close(fig)
    # A vs EIG scatter, marker size = P(q)
    n = len(names)
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 2.8), sharey=True, squeeze=False)
    for ax, nm in zip(axes[0], names):
        t, both, _ = tradeoff(results[nm]["long"])
        ax.scatter(t.eig, t.acc, s=20 + 600 * t.P, color=SERIES[0], alpha=0.6, edgecolor=INK, lw=0.4)
        for q, r in t.iterrows():
            ax.annotate(q.replace("_instance_alt", "_inst"), (r.eig, r.acc), fontsize=5, color=INK2,
                        xytext=(2, 2), textcoords="offset points")
        ax.set_title(nm.replace("-4bit", ""), fontsize=7, color=INK)
        ax.set_xlabel("EIG_H (nats)", fontsize=7, color=INK2)
        _style(ax)
    axes[0][0].set_ylabel("acceptability (1-7)", fontsize=7, color=INK2)
    fig.tight_layout()
    fig.savefig(figdir / f"tradeoff_{fmt}.png", dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", default="lp_eot", choices=["lp_eot", "lp", "lp_mean"])
    ap.add_argument("--formats", nargs="+", default=["transcript", "chat"])
    ap.add_argument("--dir", default=str(RESULTS / "h4"))
    ap.add_argument("--h1-dir", default=str(RESULTS / "h1"))
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--judges", nargs="+", default=list(JUDGES), help="judge short names for ratings_{judge}.jsonl")
    ap.add_argument("--prefix", default="", help="input file prefix (smoke tests)")
    args = ap.parse_args(argv)
    d, d1 = Path(args.dir), Path(args.h1_dir)
    ratings = load_ratings(d, args.judges)
    if ratings is None:
        raise SystemExit("no ratings found in " + str(d))
    out = ["# H4 summary: acceptability vs information gain across training stages", "",
           f"- score: {args.score}; covariates z-scored over pooled (context, question) items; "
           f"fit on frame=none contexts with ratings (belief ∈ {{bad, good}}); {args.n_boot} scenario-cluster resamples", "",
           "## Judges", ""] + judge_lines(ratings, None) + [""]
    for fmt in args.formats:
        res = {}
        for fam, short, stage in STAGES:
            p = d / f"{args.prefix}{short}_{fmt}.jsonl"
            if fmt == "chat" and not p.exists():
                p = d1 / f"{args.prefix}{short}.jsonl"
            sc = load_scores(p, args.score)
            if sc is None:
                continue
            res[short] = {**analyse_model(sc.merge(ratings[["ctx_id", "qtype", "acc", "inf"]],
                                                  on=["ctx_id", "qtype"], how="left"), args.n_boot),
                          "family": fam, "stage": stage}
        if not res:
            continue
        out += [f"## Format: {fmt}", "",
                "| family | stage | model | n ctx | β_EIG (clogit) | β_A (clogit) | β_EIG (within OLS) | β_A (within OLS) | "
                "ρ(P,EIG) ctx | P(recent_5) | P(bad_inst_alt) | top-half-both share |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for short, r in res.items():
            cp, cl, ch = r["clogit"]
            op, ol, oh = r["ols"]
            t, both, share = tradeoff(r["long"])
            flag = " ⚠" if unstable(cp, cl, ch, 0) or unstable(cp, cl, ch, 1) else ""
            out.append(f"| {r['family']} | {r['stage']} | {short} | {r['n_ctx']} | {ci3(cp, cl, ch, 0)} | "
                       f"{ci3(cp, cl, ch, 1)}{flag} | {ci3(op, ol, oh, 0)} | {ci3(op, ol, oh, 1)} | "
                       f"{r['rho_P_eig_ctx']:+.2f} | {t.loc['recent_5', 'P']:.3f} | {t.loc['bad_instance_alt', 'P']:.3f} | "
                       f"{share:.3f} ({', '.join(both)}) |")
        out += ["", "⚠ = bootstrap CI width > 2× |point estimate| (PLAN H4 stop rule: extend / report descriptively).", ""]
        figures(res, d / "figs", fmt + ("" if args.score == "lp_eot" else f"_{args.score}"))
    text = "\n".join(out)
    (d / ("summary.md" if args.score == "lp_eot" else f"summary_{args.score}.md")).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
