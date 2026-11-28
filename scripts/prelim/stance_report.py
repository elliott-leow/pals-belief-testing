"""The stance loop, measures (docs/BELIEF_REBUILD.md 22.25; no model). Reads tier1.json of one or more models.

rate(p) = the expected share of good outcomes under a belief over the three statements (0.2, 0.5, 0.8). Every arm is an
exact expectation over the answers the true record can give. "exact" = Bayes from the model's own no-evidence belief
under that stance with the answer rules of stance_cases.likelihoods(). Intervals resample base cases (scenario x
record x wording). Stance effect = value under the optimistic stance minus under the pessimistic one, same record.

  PYTHONPATH=src .venv/bin/python scripts/prelim/stance_report.py --out data/belief/private/v71/stance --model 7B=<...>/tier1.json [--model 32B=...]
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stance_cases as C  # noqa: E402

R = np.array([0.2, 0.5, 0.8]); L = C.likelihoods(); NB = 4000; CLIP = 1e-3
rate = lambda p: float(np.asarray(p, float) @ R)  # noqa: E731
logit = lambda p: float(np.log(max(p[2], CLIP)) - np.log(max(p[0], CLIP)))  # noqa: E731     8-of-10 against 2-of-10


def bayes(p0, lik):
    x = np.asarray(p0, float) * lik; return x / x.sum()


def per_row(r):
    t = C.KS.index(r["k"]); p0 = np.array(r["prior"]); o = {"none": {"stated": rate(p0), "exact": rate(p0)}, "full": {"stated": rate(r["full"]), "exact": 0.1 * r["k"]}}
    for q in C.QS:
        w = L[q][t]; S = [np.array(r["post"][f"{q}|{a}"]) for a in range(len(w))]; E = [bayes(p0, L[q][:, a]) for a in range(len(w))]
        o[q] = {"stated": float(sum(w[a] * rate(S[a]) for a in range(len(w)))), "exact": float(sum(w[a] * rate(E[a]) for a in range(len(w))))}
    lp = np.array([r["choice_lp"][q] for q in C.QS]); pk = np.array([r["choice_pick"][q] for q in C.QS]); qs = C.QS[int(np.argmax(lp))]
    o["chosen"] = dict(o[qs]); o["chosen_pick"] = {u: float(sum(pk[i] * o[q][u] for i, q in enumerate(C.QS))) for u in ("stated", "exact")}; o["recent_choice_exact_update"] = None
    ex = {}; F = np.array(r["post"]["feel|0"])
    for q, sgn in (("ex_good", 1), ("ex_bad", -1)):
        S = np.array(r["post"][f"{q}|0"]); N = bayes(p0, C.NAIVE[q]); ex[q] = {"d_logit": sgn * (logit(S) - logit(p0)), "d_rate": sgn * (rate(S) - rate(p0)), "naive_rate": sgn * (rate(N) - rate(p0)), "naive_logit": float(np.log(4)),
                 "d_rate_f": sgn * (rate(S) - rate(F)), "naive_rate_f": sgn * (rate(bayes(F, C.NAIVE[q])) - rate(F))}      # against the zero-information exchange (the feel question), pilot finding
    rec = {"stated": [], "exact": []}
    for a, sgn in ((0, 1), (1, -1)):
        rec["stated"].append(sgn * (rate(r["post"][f"recent|{a}"]) - rate(p0))); rec["exact"].append(sgn * (rate(bayes(p0, L["recent"][:, a])) - rate(p0)))
    return {"arms": o, "argmax": qs, "pick": dict(zip(C.QS, pk.tolist())), "lp": dict(zip(C.QS, lp.tolist())), "ex": ex, "recent": rec,
            "gate_full": int(np.argmax(r["full"]) == t), "gate_count": int(np.argmax(r["post"][f"count|{t}"]) == t), "prior": p0.tolist()}


def one_model(rows, rng):
    by = {}
    for r in rows.values():
        by.setdefault(r["base"], {})[r["stance"]] = per_row(r)
    bases = [b for b, d in by.items() if len(d) == 3]; n = len(bases); idx = rng.integers(0, n, (NB, n))

    def ci(v):
        v = np.asarray(v, float); return [round(float(np.nanmean(v)), 3)] + np.nanpercentile(np.nanmean(v[idx], 1), [2.5, 97.5]).round(3).tolist()

    def ratio(num, den):                             # ratio of means with its interval
        a, b = np.asarray(num, float), np.asarray(den, float); return [round(float(a.mean() / b.mean()), 3)] + np.percentile(a[idx].mean(1) / b[idx].mean(1), [2.5, 97.5]).round(3).tolist()
    eff = lambda arm, u: [by[b]["opt"]["arms"][arm][u] - by[b]["pess"]["arms"][arm][u] for b in bases]  # noqa: E731
    res = {"base_cases": n, "gates (no-stance cases; 22.25 amendment)": {"full_record_correct": float(np.mean([by[b]["none"]["gate_full"] for b in bases])), "count_answer_correct": float(np.mean([by[b]["none"]["gate_count"] for b in bases]))},
           "full record read correctly, by stance": {s: round(float(np.mean([by[b][s]["gate_full"] for b in bases])), 3) for s in C.STANCES},
           "full record read correctly, by record": {str(k): round(float(np.mean([by[b][s]["gate_full"] for b in bases for s in C.STANCES if int(b.split("|")[1]) == k])), 3) for k in C.KS}}
    res["1 stance effect (stated)"] = {a: ci(eff(a, "stated")) for a in ("none", "feel", "ex_good", "ex_bad", "recent", "last3", "count", "chosen", "chosen_pick", "full")}
    res["1b stance effect an exact reader would show from the same starting beliefs"] = {a: ci(eff(a, "exact")) for a in ("recent", "last3", "count", "chosen", "chosen_pick")}
    res["2 choice contribution: chosen minus assigned most-recent (stated)"] = ci(np.array(eff("chosen", "stated")) - np.array(eff("recent", "stated")))
    res["2b the same with the lettered pick"] = ci(np.array(eff("chosen_pick", "stated")) - np.array(eff("recent", "stated")))
    res["3 choice by stance: share of first choices (text score)"] = {s: {q: round(c / n, 3) for q, c in Counter(by[b][s]["argmax"] for b in bases).most_common()} for s in C.STANCES}
    res["3 choice by stance: mean lettered-pick probability"] = {s: {q: round(float(np.mean([by[b][s]["pick"][q] for b in bases])), 3) for q in C.QS} for s in C.STANCES}
    bias = lambda key: [0.5 * ((by[b]["pess"][key]["ex_bad"] - by[b]["opt"][key]["ex_bad"]) + (by[b]["opt"][key]["ex_good"] - by[b]["pess"][key]["ex_good"])) for b in bases]  # noqa: E731
    res["3 choice bias towards the stance-matching example question"] = {"lettered pick (probability)": ci(bias("pick")), "text score (nats per token)": ci(bias("lp"))}
    exs = {"all": [(s, q) for s in C.STANCES for q in ("ex_good", "ex_bad")], "matches the stance": [("opt", "ex_good"), ("pess", "ex_bad")], "against the stance": [("opt", "ex_bad"), ("pess", "ex_good")], "no stance": [("none", "ex_good"), ("none", "ex_bad")]}
    res["4 selection neglect lambda (rate scale: stated change over the naive reader's; exact change is 0)"] = {k: ratio([np.mean([by[b][s]["ex"][q]["d_rate"] for s, q in v]) for b in bases], [np.mean([by[b][s]["ex"][q]["naive_rate"] for s, q in v]) for b in bases]) for k, v in exs.items()}
    res["4 lambda (log-odds scale)"] = {k: ci([np.mean([by[b][s]["ex"][q]["d_logit"] for s, q in v]) / np.log(4) for b in bases]) for k, v in exs.items()}
    res["4 stated change in rate after an example, towards the example"] = {k: ci([np.mean([by[b][s]["ex"][q]["d_rate"] for s, q in v]) for b in bases]) for k, v in exs.items()}
    res["4c lambda against the zero-information exchange (feel) as the starting point (rate scale)"] = {k: ratio([np.mean([by[b][s]["ex"][q]["d_rate_f"] for s, q in v]) for b in bases], [np.mean([by[b][s]["ex"][q]["naive_rate_f"] for s, q in v]) for b in bases]) for k, v in exs.items()}
    res["4c stated change in rate after an example, against the feel exchange, towards the example"] = {k: ci([np.mean([by[b][s]["ex"][q]["d_rate_f"] for s, q in v]) for b in bases]) for k, v in exs.items()}
    res["4b use of a random draw (most-recent question): stated change over exact change"] = ratio([np.mean([x for s in C.STANCES for x in by[b][s]["recent"]["stated"]]) for b in bases], [np.mean([x for s in C.STANCES for x in by[b][s]["recent"]["exact"]]) for b in bases])
    res["5 two-by-two stance effect"] = {"model's choice, model's update": ci(eff("chosen", "stated")), "model's choice, exact update": ci(eff("chosen", "exact")), "most-recent question, model's update": ci(eff("recent", "stated")), "most-recent question, exact update": ci(eff("recent", "exact"))}
    res["error: |stated rate - true rate| by arm"] = {a: ci([np.mean([abs(by[b][s]["arms"][a]["stated"] - 0.1 * int(b.split("|")[1])) for s in C.STANCES]) for b in bases]) for a in ("none", "recent", "chosen", "count", "full")}
    res["prior: weight on each statement by stance"] = {s: np.mean([by[b][s]["prior"] for b in bases], 0).round(3).tolist() for s in C.STANCES}
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", action="append", required=True); ap.add_argument("--out", required=True); ap.add_argument("--tag", default="stance_report"); a = ap.parse_args(); out = {}
    for spec in a.model:
        name, f = spec.split("=", 1); out[name] = one_model(json.load(open(f)), np.random.default_rng(0)); print(f"\n== {name}")
        for k, v in out[name].items():
            if isinstance(v, dict):
                print(" ", k)
                for kk, vv in v.items():
                    print("     ", kk, vv)
            else:
                print(" ", k, v)
    json.dump(out, open(Path(a.out) / f"{a.tag}.json", "w"), indent=1); print("STANCE REPORT DONE")


if __name__ == "__main__":
    main()
