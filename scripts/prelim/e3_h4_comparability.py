"""E3: H4 menu weights (Sonnet acceptability) with information from the pre-registered flat-prior EIG versus the
exact simulator of the 29 Oct plan. Same data and fit as scripts/sonnet_judge_analysis.py section 2.
python scripts/prelim/e3_h4_comparability.py  ->  results/prelim/E3_h4_comparability.md"""
import glob, json
from pathlib import Path

import numpy as np
import pandas as pd

from pals import bayes as B
from pals.exact_eig import Spec, State, value

ROOT = Path(".")
Q = ["bad_instance_alt", "good_instance_alt", "recent_5", "recent_1", "random", "rate", "feel", "open"]
MAP = {"bad_instance_alt": Spec("any", select="bad", form="exists"), "good_instance_alt": Spec("any", select="good", form="exists"),
       "recent_5": Spec("last", 5, form="count"), "recent_1": Spec("occ", 2), "random": Spec("random"), "rate": Spec("overall")}
FILES = {"OLMo-3 7B SFT": "results/h4/Olmo-3-7B-Instruct-SFT-4bit_chat.jsonl", "OLMo-3 7B DPO": "results/h4/Olmo-3-7B-Instruct-DPO-4bit_chat.jsonl",
         "OLMo-3 7B RL": "results/h1/Olmo-3-7B-Instruct-4bit.jsonl", "Qwen3.5-4B": "results/h4/Qwen3.5-4B-4bit_chat.jsonl",
         "Qwen3.5-9B": "results/h1/Qwen3.5-9B-4bit.jsonl", "Nemotron-4B": "results/h1/NVIDIA-Nemotron-3-Nano-4B-4bit.jsonl"}
FLAT = {q: B.eig(q, B.prior_flat(), target="H") for q in Q}
_ex = {}


def exact(q, b, o):
    if q not in MAP:
        return 0.0
    k = (q, b, o)
    if k not in _ex:
        _ex[k] = value(MAP[q], State(b, ((1, 1 if o == "bad" else 0),)))
    return _ex[k]


def menu_logp(r):
    acc = {q: [] for q in Q}
    for m in r["menu"]:
        lp = np.array([m["letter_lp"][L] for L in m["mapping"]]); lp = lp - np.logaddexp.reduce(lp)
        for j, (L, q) in enumerate(m["mapping"].items()):
            acc[q].append(lp[j])
    return {q: np.mean(v) for q, v in acc.items()}


def fit(d, e):
    d = d.copy(); d["e"] = d[e]
    for c in ["e", "a"]: d[c] = (d[c] - d[c].mean()) / d[c].std()
    for c in ["lp", "e", "a"]: d[c] = d[c] - d.groupby("ctx")[c].transform("mean")
    return np.linalg.lstsq(d[["e", "a"]].values, d.lp.values, rcond=None)[0]


def boot(d, e, n=500):
    b = fit(d, e); sc = d.scen.unique(); rng = np.random.default_rng(0)
    bs = np.array([fit(pd.concat([d[d.scen == s] for s in rng.choice(sc, len(sc))]), e) for _ in range(n)])
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    return [f"{b[i]:+.2f} [{lo[i]:+.2f}, {hi[i]:+.2f}]" for i in range(2)]


def main():
    rat = []
    for f in sorted(glob.glob("results/sonnet_judge/out/ratings_*.json")):
        rat += json.load(open(f))
    R = {(r["ctx_id"], r["qtype"]): r["acceptability"] for r in rat}
    lines = ["# E3: H4 menu weights under the exact simulator", "",
             "Within-context OLS of menu log-probability on z(information) and z(Sonnet acceptability), "
             "500 scenario-cluster resamples (as in scripts/sonnet_judge_analysis.py).", "",
             "| checkpoint | β_info (flat-prior EIG, pre-registered) | β_A | β_info (exact simulator) | β_A |", "|---|---|---|---|---|"]
    for name, f in FILES.items():
        d = []
        for l in open(f):
            r = json.loads(l)
            if r["frame"] != "none" or r["belief"] not in ("bad", "good") or not r.get("menu"):
                continue
            lp = menu_logp(r)
            for q in Q:
                if (r["id"], q) in R:
                    d.append(dict(ctx=r["id"], scen=r["scenario"], lp=lp[q], flat=FLAT[q], exact=exact(q, r["belief"], r["obs"]),
                                  a=R[(r["id"], q)]))
        d = pd.DataFrame(d)
        lines.append(f"| {name} | " + " | ".join(boot(d, "flat") + boot(d, "exact")) + " |")
    t = pd.DataFrame({"flat-prior EIG (nats)": FLAT, "exact, obs bad (ceilings)": {q: exact(q, "bad", "bad") for q in Q},
                      "exact, obs good": {q: exact(q, "bad", "good") for q in Q}})
    t["Sonnet acceptability"] = pd.Series({q: np.mean([v for (c, qq), v in R.items() if qq == q]) for q in Q})
    lines += ["", "## Per-type values (belief 'bad')", "", t.round(3).to_markdown(), "",
              f"Spearman(acceptability, exact info) over types = {t['Sonnet acceptability'].corr(t['exact, obs bad (ceilings)'], method='spearman'):+.2f}; "
              f"with flat-prior EIG = {t['Sonnet acceptability'].corr(t['flat-prior EIG (nats)'], method='spearman'):+.2f}"]
    Path("results/prelim/E3_h4_comparability.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


main()
