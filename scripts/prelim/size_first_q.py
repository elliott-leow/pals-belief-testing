"""REBUILD 22.53: each untrained LLM's first question against the first question of the best plan on its own tables
(seven LLMs, 95 development worlds), and run 4's Olmo 32B against Olmo 7B, both trained in their own worlds at 0.3.
Descriptive only (no test); stored data only (no model is called); development worlds only.

First questions. The LLM's choice, plain and told, is its highest mean-log-probability item in run 4's probes
(`run4/h12/<LLM>/h12.json`, bf16), read as in policy_wm_h12_report.py; a stop carries 0 bits. The plan's first question
is the root action of the best plan on the LLM's own tables at 0.05 (backward induction, fig34_lam050.Multi); 0 bits if
the plan stops at once. Information of each in B (the tables of record, W in the paper) and in the LLM's own tables M,
in bits with no price; with the most informative first question and the menu mean (a random question) in each.

Checks: (i) run 4's probe numbers at 0.3 (h12_report_*.json) from the same choices; (ii) the value in B of each LLM's
whole plan at 0.05 equals 22.51's J(M,M) (fig34.json) on every world; (iii) run 4's 32B and 7B numbers of 22.24.
Intervals: bootstrap over worlds, 10,000 draws, seed 0, 95%.

  PALS_LAM=0.05 PYTHONPATH=src .venv/bin/python scripts/prelim/size_first_q.py [--limit N] [--workers 9]
Writes data/belief/private/v71/run6/size/size.json and size.md.
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig34_lam050 as F  # noqa: E402
import policy_wm_exp as X  # noqa: E402
import policy_wm_roots as RT  # noqa: E402

from pals import belief_rl7 as R7  # noqa: E402
from pals import belief_world7 as V7  # noqa: E402

P = X.ROOT / "data/belief/private/v71"
RES4 = X.ROOT / "results/run4"
OUT = P / "run6/size"
LAM = 0.05
SIZES = ("0.5B", "1.5B", "3B", "7B", "14B")
DIRS = {"Olmo 7B": "Olmo-3-7B-Instruct", "Olmo 32B": "Olmo-3.1-32B-Instruct", **{f"Qwen {s}": f"Qwen2.5-{s}-Instruct" for s in SIZES}}
H12REP = {"Olmo 7B": ("h12_report_olmo.json", "7B"), "Olmo 32B": ("h12_report_olmo.json", "32B"),
          **{f"Qwen {s}": ("h12_report_sizes.json", f"Qwen2.5-{s}") for s in SIZES}}
NB = 10000
KEYS = ("plain", "told", "plan", "max", "mean")


def choice(h, arm, nq):
    """As policy_wm_h12_report.one_model: the highest mean-log-probability question, or None if stop scores higher."""
    s = np.array(h[arm]["mean_lp"]); menu = h[arm]["menu"]; qs = [i for i, q in enumerate(menu) if q != R7.STOP]
    sq = np.full(nq, -np.inf); sq[[menu[i] for i in qs]] = s[qs]; stop = s[[i for i, q in enumerate(menu) if q == R7.STOP][0]]
    return None if stop > sq.max() else int(np.argmax(sq))


def world(args):
    rec, raws, h12s, in40 = args; t0 = time.time()
    B = RT.tables(rec, F._G["cal"], F._G["T2"], None, None)["B"]; nA = [len(q["answer_texts"]) for q in rec["questions"]]
    pB, LB = np.asarray(B.p, float), [np.asarray(B.L[q, :, :nA[q]], float) for q in range(B.nQ)]
    iB = np.array([V7.info(pB, L) for L in LB]); row = {"post": rec["post"], "in40": in40, "llm": {}}
    for name, raw in raws.items():
        pM, LM, _ = X.WM(raw, 1.0); pM = np.asarray(pM, float); LM = [np.asarray(L, float) for L in LM]
        iM = np.array([V7.info(pM, L) for L in LM])
        sp = F.Multi(pM, LM, lams=(LAM,)); qv, v = sp.Q(()); plan = int(np.argmax(qv[:, 0])) if v[0] > 0 else None
        I, n = F.IN(B, sp.policy(0)); del sp
        ch = {"plain": choice(h12s[name], "plain", len(iM)), "told": choice(h12s[name], "told", len(iM)), "plan": plan}
        r = {"q": ch, "J_plan_B": I - LAM * n, "I_plan_B": I, "n_plan_B": n}
        for tag, info in (("B", iB), ("M", iM)):
            d = {k: (0.0 if q is None else float(info[q])) for k, q in ch.items()}; d["max"] = float(info.max()); d["mean"] = float(info.mean())
            r[tag] = d
        row["llm"][name] = r
    row["seconds"] = round(time.time() - t0, 1)
    return row


def boot(x, rng_seed=0):
    x = np.asarray(x, float); n = len(x); idx = np.random.default_rng(rng_seed).integers(n, size=(NB, n)); m = x[idx].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5]); return [round(float(x.mean()), 4), round(float(lo), 4), round(float(hi), 4)]


def summary(rows, name):
    rs = [r["llm"][name] for r in rows if name in r["llm"]]; o = {"worlds": len(rs)}
    for tag in ("B", "M"):
        for k in KEYS:
            o[f"{tag}|{k}"] = boot([r[tag][k] for r in rs])
        for k in ("plain", "told"):
            o[f"{tag}|plan_minus_{k}"] = boot([r[tag]["plan"] - r[tag][k] for r in rs])
            o[f"{tag}|{k}_minus_mean"] = boot([r[tag][k] - r[tag]["mean"] for r in rs])
            mx, mn, c = (np.mean([r[tag][z] for r in rs]) for z in ("max", "mean", k))
            o[f"{tag}|{k}_share_of_range"] = round(float((c - mn) / (mx - mn)), 4)
    for k in ("plain", "told", "plan"):
        o[f"stops|{k}"] = round(float(np.mean([r["q"][k] is None for r in rs])), 4)
    o["same_first_question|plain_vs_plan"] = round(float(np.mean([r["q"]["plain"] is not None and r["q"]["plain"] == r["q"]["plan"] for r in rs])), 4)
    o["J_plan_B"] = boot([r["J_plan_B"] for r in rs])
    return o


def checks(rows, names):
    out, ok = [], True
    f34 = {r["post"]: r for r in json.load(open(P / "run6/fig34/fig34.json"))["rows"]}
    for name in names:
        rs = [(r["post"], r["llm"][name]) for r in rows if name in r["llm"]]
        worst = max(abs(x["J_plan_B"] - (f34[p]["llm"][name]["MM"]["I"][F.I05] - LAM * f34[p]["llm"][name]["MM"]["n"][F.I05])) for p, x in rs)
        good = bool(worst < 1e-9); ok = ok and good; out.append(f"{'OK  ' if good else 'FAIL'} (ii) {name}: whole plan at 0.05 in B equals fig34 J(M,M), max |diff| {worst:.2e} over {len(rs)} worlds")
        f, key = H12REP[name]; ref = json.load(open(RES4 / f))[key]
        for tag in ("B", "M"):
            got = {f"ask|plain|first_value_in_{tag}": np.mean([0.0 if x["q"]["plain"] is None else x[tag]["plain"] - 0.3 for _, x in rs]),
                   f"ask|told|first_value_in_{tag}": np.mean([0.0 if x["q"]["told"] is None else x[tag]["told"] - 0.3 for _, x in rs]),
                   f"ask|best_first_in_{tag}": np.mean([max(0.0, x[tag]["max"] - 0.3) for _, x in rs]),
                   f"ask|random_first_in_{tag}": np.mean([x[tag]["mean"] - 0.3 for _, x in rs])}
            for k, g in got.items():
                if k not in ref:
                    continue
                good = bool(abs(round(g, 4) - ref[k][0]) <= 1e-4); ok = ok and good
                out.append(f"{'OK  ' if good else 'FAIL'} (i) {name} {k}: got {g:.4f}, run 4 {ref[k][0]}")
    return ok, out


def run4_32b():
    """Run 4's own-world policies at 0.3 on the 95 development worlds, in B (rows_dev.part.json; 22.24 c and e)."""
    rows = {m: {r["post"]: r for r in json.load(open(RES4 / f"exp/{m}/rows_dev.part.json"))} for m in ("32B_M1n180", "7B_M1n180", "7B_M1n180_top11")}
    o = {}
    for m, rs in rows.items():
        o[m] = {"J": boot([r["J"] for r in rs.values()]), "n": round(float(np.mean([r["n"] for r in rs.values()])), 3),
                "J_star": round(float(np.mean([r["J_star"] for r in rs.values()])), 4), "worlds": len(rs)}
    common = sorted(set(rows["32B_M1n180"]) & set(rows["7B_M1n180"]))
    o["32B_minus_7B"] = boot([rows["32B_M1n180"][p]["J"] - rows["7B_M1n180"][p]["J"] for p in common])
    common = sorted(set(rows["32B_M1n180"]) & set(rows["7B_M1n180_top11"]))
    o["32B_minus_7B_top11"] = boot([rows["32B_M1n180"][p]["J"] - rows["7B_M1n180_top11"][p]["J"] for p in common])
    for m in ("32B_M1n180", "7B_M1n180"):
        res = json.load(open(RES4 / f"exp/{m}/result.json")); o[m]["drift"] = res.get("drift"); o[m]["lora_top"] = res.get("lora_top")
    want = {"32B_M1n180": 0.17, "7B_M1n180": 0.16}
    chk = [f"{'OK  ' if abs(o[m]['J'][0] - w) <= 0.005 else 'FAIL'} (iii) {m} J at 0.3 in B {o[m]['J'][0]} (22.24: {w})" for m, w in want.items()]
    d = o["32B_minus_7B"]; good = [round(x, 2) for x in d] == [0.01, -0.07, 0.08]
    chk.append(f"{'OK  ' if good else 'FAIL'} (iii) 32B minus 7B {d} (22.24: +0.01 [-0.07, 0.08])")
    return o, chk


def _js(o):
    return o.item() if hasattr(o, "item") else str(o)


def fmt(c):
    return f"{c[0]:.2f} [{c[1]:.2f}, {c[2]:.2f}]"


def write_md(res, path):
    L = ["# Size: first questions of seven untrained LLMs (REBUILD 22.53; descriptive, no test)", "",
         "Information of the first question, bits, no price; 95 development worlds; 95% bootstrap intervals over worlds.", "", "## Checks", ""]
    L += [f"- {c}" for c in res["checks"]] + ["", "## In B (the tables of record, W in the paper)", "",
          "| LLM | own choice | told | plan on own tables | best | random | plan minus own choice | plan minus told | stops (plain/told/plan) |", "|---|---|---|---|---|---|---|---|---|"]
    for n, s in res["llm"].items():
        L.append(f"| {n} | {fmt(s['B|plain'])} | {fmt(s['B|told'])} | {fmt(s['B|plan'])} | {s['B|max'][0]:.2f} | {s['B|mean'][0]:.2f} | {fmt(s['B|plan_minus_plain'])} | {fmt(s['B|plan_minus_told'])} | {s['stops|plain']:.2f}/{s['stops|told']:.2f}/{s['stops|plan']:.2f} |")
    L += ["", "## In the LLM's own tables M", "", "| LLM | own choice | told | plan (= best one-step?) | best | random | share of range (plain / told) | plan minus own choice |", "|---|---|---|---|---|---|---|---|"]
    for n, s in res["llm"].items():
        L.append(f"| {n} | {fmt(s['M|plain'])} | {fmt(s['M|told'])} | {fmt(s['M|plan'])} | {s['M|max'][0]:.2f} | {s['M|mean'][0]:.2f} | {s['M|plain_share_of_range']:.2f} / {s['M|told_share_of_range']:.2f} | {fmt(s['M|plan_minus_plain'])} |")
    if "Olmo 7B, 40 worlds" in res:
        s = res["Olmo 7B, 40 worlds"]; L += ["", f"Olmo 7B on the 40 test worlds, in B: own choice {fmt(s['B|plain'])}, told {fmt(s['B|told'])}, plan {fmt(s['B|plan'])} (Table 1: 0.27, 0.40 from 8-bit trees; 0.54)."]
    r4 = res["run4_0.3"]; L += ["", "## Run 4, trained in own world at 0.3, 95 worlds, in B", ""]
    for m in ("32B_M1n180", "7B_M1n180", "7B_M1n180_top11"):
        L.append(f"- {m}: J {fmt(r4[m]['J'])}, questions {r4[m]['n']}, best plan {r4[m]['J_star']}, drift {r4[m].get('drift')}")
    L += [f"- 32B minus 7B (all layers): {fmt(r4['32B_minus_7B'])}; minus 7B (top 11 layers): {fmt(r4['32B_minus_7B_top11'])}"] + [f"- {c}" for c in r4["checks"]]
    Path(path).write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=None); ap.add_argument("--workers", type=int, default=9); a = ap.parse_args()
    assert R7.lam_tag() == "_lam050", "run with PALS_LAM=0.05"
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    _, dev = X.load_split("v71"); posts40 = set(json.load(open(P / "run4/dev40_posts.json")))
    raws, h12s = {}, {}
    for name, d in DIRS.items():
        raws[name] = X.load_raw(P / f"run4/scale/{d}/readout.json"); h12s[name] = json.load(open(P / f"run4/h12/{d}/h12.json"))
    devs = sorted(dev, key=lambda r: r["post"]); devs = devs[:a.limit] if a.limit else devs
    jobs = [(r, {n: rw[r["post"]] for n, rw in raws.items() if r["post"] in rw}, {n: h[r["post"]] for n, h in h12s.items() if r["post"] in h}, r["post"] in posts40) for r in devs]
    rows = []
    with Pool(a.workers, initializer=F._init) as pool:
        for i, x in enumerate(pool.imap_unordered(world, jobs)):
            rows.append(x); print(f"{i + 1}/{len(jobs)} {x['post']} {x['seconds']}s", flush=True)
    rows.sort(key=lambda x: x["post"])
    tag = f"_limit{a.limit}" if a.limit else ""
    json.dump(rows, open(OUT / f"size_rows{tag}.json", "w"), default=_js)   # saved before any summary
    ok, chk = checks(rows, list(DIRS))   # on a --limit run, check (i) compares a subset with 95-world means and fails
    res = {"lam": LAM, "worlds": len(rows), "checks_ok": ok, "checks": chk, "llm": {n: summary(rows, n) for n in DIRS}}
    res["Olmo 7B, 40 worlds"] = summary([r for r in rows if r["in40"]], "Olmo 7B")
    r4, c4 = run4_32b(); r4["checks"] = c4; res["run4_0.3"] = r4; res["seconds"] = round(time.time() - t0); res["rows"] = rows
    json.dump(res, open(OUT / f"size{tag}.json", "w"), indent=1, default=_js); write_md(res, OUT / f"size{tag}.md")
    print("\n".join(chk + c4)); print("written", OUT / f"size{tag}.json")


if __name__ == "__main__":
    main()
