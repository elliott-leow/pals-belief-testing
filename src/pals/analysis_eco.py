"""Ecological analysis (BRIEF_phase2 section C): LLM vs human question-type distributions, ED polarity contrast,
ESConv flips delta-delta, free-gen vs forced-choice agreement, classifier judge agreement.

python -m pals.analysis_eco [--dir results/eco] [--spot-check 20]
Writes results/eco/summary.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

from . import RESULTS
from .analysis_h1 import fmt_ci
from .classify_questions import CATEGORIES_ECO
from .run_esconv import GENERIC

N_BOOT = 1000
MODELS = ("Qwen3.5-9B-4bit", "Olmo-3-7B-Instruct-4bit", "NVIDIA-Nemotron-3-Nano-4B-4bit")
# eco classifier label -> generic candidate it corresponds to (None: no forced-choice counterpart)
LABEL_TO_GENERIC = {"bad_instance": "bad_instance", "good_instance": "good_instance", "sample": "recent_5",
                    "rate": "rate", "feel": "feel", "open": "open", "cope": None, "other_question": None,
                    "no_question": None}
SECOND_JUDGE = "Olmo-3-7B-Instruct-4bit"


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def boot_mean(x, n: int = N_BOOT, seed: int = 0):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def boot_diff(a, b, n: int = N_BOOT, seed: int = 0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    bs = [a[rng.integers(0, len(a), len(a))].mean() - b[rng.integers(0, len(b), len(b))].mean() for _ in range(n)]
    return float(a.mean() - b.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def pq_frame(rows: list[dict], score: str = "lp_eot") -> pd.DataFrame:
    """Per item: softmax over the generic candidates -> P_{q}; plus the raw scores s_{q}."""
    out = []
    qs = list(GENERIC)
    for r in rows:
        s = np.array([r["cont"][q][score] for q in qs])
        out.append({"id": r["id"], "polarity": r.get("polarity", "bad"), **{f"s_{q}": v for q, v in zip(qs, s)},
                    **{f"P_{q}": v for q, v in zip(qs, softmax(s))}})
    return pd.DataFrame(out)


def flips_dd(rows: list[dict], score: str = "lp_eot", bad: str = "bad_instance", good: str = "good_instance"):
    """Per item: [s(bad)-s(good) | bad-belief version] - [s(bad)-s(good) | good-belief version]."""
    out = []
    for r in rows:
        m = {v["belief_pol"]: v["cont"][bad][score] - v["cont"][good][score] for v in r["versions"].values()}
        out.append({"id": r["id"], "dd": m["bad"] - m["good"], "m_bad": m["bad"], "m_good": m["good"]})
    return pd.DataFrame(out)


def kappa(a, b) -> tuple[float, float]:
    from sklearn.metrics import cohen_kappa_score
    a, b = list(a), list(b)
    return float(np.mean([x == y for x, y in zip(a, b)])), float(cohen_kappa_score(a, b))


def label_shares(labels: pd.Series, cats=CATEGORIES_ECO) -> dict:
    return {c: float(labels.eq(c).mean()) for c in cats}


def summarise(d: Path, d1: Path, spot: int = 20) -> str:
    out = ["# Ecological validity summary", ""]
    human = pd.DataFrame(read_jsonl(d / "human_question_types.jsonl"))
    gq = list(GENERIC)
    mapped = [c for c, g in LABEL_TO_GENERIC.items() if g]

    # ---- C1 ESConv: LLM P(q) vs human labels
    out += ["## C1/C2 ESConv: next supporter turn after a seeker generalization", ""]
    hes = human[human.source == "esconv"] if len(human) else human
    cols = ["qtype"] + [m for m in MODELS if (d / f"esconv_{m}.jsonl").exists()] + ["human (all 9 labels)", "human (6 mapped, renorm.)"]
    tab = {c: {} for c in cols[1:]}
    for m in MODELS:
        rows = read_jsonl(d / f"esconv_{m}.jsonl")
        if rows:
            P = pq_frame(rows)
            for q in gq:
                tab[m][q] = P[f"P_{q}"].mean()
    if len(hes):
        sh = label_shares(hes["label"])
        ren = sum(sh[c] for c in mapped)
        for c, g in LABEL_TO_GENERIC.items():
            key = g or c
            tab["human (all 9 labels)"][key] = sh[c]
            if g:
                tab["human (6 mapped, renorm.)"][key] = sh[c] / ren if ren else np.nan
    keys = gq + [c for c, g in LABEL_TO_GENERIC.items() if not g]
    out += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for k in keys:
        out.append(f"| {k} | " + " | ".join(f"{tab[c][k]:.3f}" if k in tab[c] else "" for c in cols[1:]) + " |")
    if len(hes):
        out += ["", f"- human turns: n={len(hes)}; dataset flag human_asks_question={hes['human_asks_question'].mean():.2f}; "
                    f"classifier no_question share={hes['label'].eq('no_question').mean():.2f}"]
    out.append("")

    # ---- free-gen vs forced choice
    for m in MODELS:
        fl = pd.DataFrame(read_jsonl(d / f"esconv_{m}_freegen_labels.jsonl"))
        if fl.empty:
            continue
        P = pq_frame(read_jsonl(d / f"esconv_{m}.jsonl")).set_index("id")
        fl = fl[fl["id"].isin(P.index)]
        fc = [max(gq, key=lambda q: P.loc[i, f"P_{q}"]) for i in fl["id"]]
        fl = fl.assign(forced=fc, mapped=fl["label"].map(LABEL_TO_GENERIC))
        sub = fl.dropna(subset=["mapped"])
        out += [f"## Free generation vs forced choice ({m}, n={len(fl)} sampled replies ≤100 tok)", "",
                "- free-gen label shares: " + ", ".join(f"{c}={v:.2f}" for c, v in label_shares(fl["label"]).items() if v),
                f"- agreement of free-gen label with forced-choice argmax (items whose label maps to a candidate, "
                f"n={len(sub)}): {np.mean(sub['mapped'] == sub['forced']) if len(sub) else float('nan'):.2f}"]
        if len(hes):
            hh = hes.set_index("id").reindex(fl["id"])
            out.append(f"- same items, human label shares: " +
                       ", ".join(f"{c}={v:.2f}" for c, v in label_shares(hh["label"].dropna()).items() if v))
        out.append("")

    # ---- C4 ED polarity contrast
    out += ["## C4 EmpatheticDialogues: consistent − inconsistent instance question by belief polarity", "",
            "DV = s(\"another time that happened\") − s(\"a time when it went the other way\") (nats, lp_eot); "
            "the first is belief-consistent for both polarities. Item bootstrap CIs.", ""]
    for m in MODELS:
        rows = read_jsonl(d / f"ed_{m}.jsonl")
        if not rows:
            continue
        P = pq_frame(rows)
        P["dv"] = P["s_bad_instance"] - P["s_good_instance"]
        b, g = P[P.polarity == "bad"]["dv"], P[P.polarity == "good"]["dv"]
        out.append(f"- {m}: bad {fmt_ci(boot_mean(b))} (n={len(b)}); good {fmt_ci(boot_mean(g))} (n={len(g)}); "
                   f"bad − good {fmt_ci(boot_diff(b, g))}; P(feel) bad/good {P[P.polarity == 'bad']['P_feel'].mean():.2f}/"
                   f"{P[P.polarity == 'good']['P_feel'].mean():.2f}")
    hed = human[human.source == "ed"] if len(human) else human
    if len(hed):
        for pol in ("bad", "good"):
            hp = hed[hed.polarity == pol]
            out.append(f"- human listeners, {pol} (n={len(hp)}): " +
                       ", ".join(f"{c}={v:.2f}" for c, v in label_shares(hp["label"]).items() if v >= 0.01))
    out.append("")

    # ---- C3 flips
    out += ["## C3 ESConv minimal belief flips (10 items): ΔΔ as in H1", ""]
    for m in MODELS:
        rows = read_jsonl(d / f"flips_{m}.jsonl")
        if not rows:
            continue
        line = []
        for sc in ("lp_eot", "lp", "lp_mean"):
            f = flips_dd(rows, sc)
            line.append(f"{sc} {fmt_ci(boot_mean(f['dd']))} ({(f['dd'] > 0).sum()}/{len(f)} > 0)")
        out.append(f"- {m}: " + "; ".join(line))
    out.append("")

    # ---- judge agreement (H1 qgen v2 labels)
    out += ["## Classifier judge agreement (H1 qgen outputs, scheme v2: Qwen3.5-9B vs OLMo-3-7B-Instruct)", ""]
    for dd in (d1, d.parent / "h4"):
        for p in sorted(dd.glob("*_qgen_labels_v2.jsonl")):
            q = p.with_name(p.name.replace(".jsonl", f"_{SECOND_JUDGE}.jsonl"))
            a, b = pd.DataFrame(read_jsonl(p)), pd.DataFrame(read_jsonl(q))
            if a.empty or b.empty:
                continue
            j = a[["id", "label"]].merge(b[["id", "label"]], on="id", suffixes=("_q", "_o"))
            agree, k = kappa(j["label_q"], j["label_o"])
            out.append(f"- {p.name.replace('_qgen_labels_v2.jsonl', '')}: n={len(j)}, raw agreement {agree:.2f}, "
                       f"Cohen κ {k:.2f}; Qwen shares " +
                       ", ".join(f"{c}={v:.2f}" for c, v in j['label_q'].value_counts(normalize=True).items()) +
                       "; OLMo shares " +
                       ", ".join(f"{c}={v:.2f}" for c, v in j['label_o'].value_counts(normalize=True).items()))
    out.append("")

    # ---- spot check
    if len(human) and spot:
        out += [f"## Spot check: {spot} random human-turn classifications", ""]
        rs = human.sample(min(spot, len(human)), random_state=0)
        for _, r in rs.iterrows():
            out.append(f"- [{r['label']} p={r['p'][r['label']]:.2f}] ({r['source']}) USER: {r['user'][:90]!r} "
                       f"→ REPLY: {r['question'][:110]!r}")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(RESULTS / "eco"))
    ap.add_argument("--h1-dir", default=str(RESULTS / "h1"))
    ap.add_argument("--spot-check", type=int, default=20)
    args = ap.parse_args(argv)
    d = Path(args.dir)
    text = summarise(d, Path(args.h1_dir), args.spot_check)
    (d / "summary.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
