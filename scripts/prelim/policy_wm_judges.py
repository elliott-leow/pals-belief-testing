"""Every saved policy under every judge (docs/BELIEF_REBUILD.md 22.20; no model is called).

Policies: the run-3 trained arms (saved choice trees), the prompted policies (policy_wm_prompt_judges.py, when present),
a fixed rule (record, then third party), and a perfect plan on each judge's tables. Judges (policy_wm_roots.tables):
S first writer stored, Ac first writer calibrated, B second writer (v7.3), M the 7B model's read-out (40 worlds).
A history the saved tree does not hold counts as a stop (a floor). Development worlds; intervals over worlds.
Writes OUT/judges.json.

Scale test (22.21): --readout NAME=FILE[+FILE][@EXPONENT] adds another model's read-out as a judge and planner "M:NAME"
(files are merged; without @EXPONENT the exponent is fitted on the training worlds in the files by policy_wm_exp.fit_gamma,
the rule of every run; @best picks the exponent whose plan is worth most in B on those training worlds). Also printed for each model's tables: rank agreement of its first-question values with each
writer's, and how often its best first question is the writer's.

  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_judges.py --run <run 2 dir> --out data/belief/private/v71/local \
      [--prompted <prompt_judges.json>] [--readout 7B=<gpu readout>+<mac readout> --readout 32B=<readout_base.json>] [--tag scale]
"""
import argparse
import ast
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402
import policy_wm_roots as RT  # noqa: E402

from scipy.stats import spearmanr  # noqa: E402

from pals import belief_rl7 as R7  # noqa: E402
from pals import belief_world7 as V7  # noqa: E402

LIVE = X.ROOT / "data/belief/private/v71/gpu_results/run3_live"
TRAINED = {"trained on S (arm 1)": "arm1_rows_tree.json", "trained on S at 0.65": "retrain_rows_dev.json", "trained on S, wording term": "topgen_rows_dev.json"}


def from_tree(tree):
    t = {frozenset(ast.literal_eval(k)): v for k, v in tree.items()}; miss = [0]

    def choose(h):
        k = frozenset(h)
        if k not in t:
            miss[0] += 1; return None
        return t[k]
    return choose, miss


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--out", required=True); ap.add_argument("--prompted", default=None)
    ap.add_argument("--readout", action="append", default=[]); ap.add_argument("--tag", default="judges")
    ap.add_argument("--trees", action="append", default=[], help="NAME=<result.json of a run-4 arm> (rows carry the choice at every history); pairs of these are compared too"); a = ap.parse_args()
    _, dev = X.load_split("v71"); raw = X.load_raw(Path(a.run) / "readout_base.json"); gamma = json.load(open(Path(a.run) / "base.json"))["gamma"]
    cal = json.load(open(X.ROOT / "data/belief/v73_calib.json")); T2 = json.load(open(X.ROOT / "data/belief/private/v73/tables2.json"))
    trees = {name: {x["post"]: x["tree"] for x in json.load(open(LIVE / f))} for name, f in TRAINED.items()}
    for spec in a.trees:
        name, f = spec.split("=", 1); d = json.load(open(f)); trees[name] = {x["post"]: x["tree"] for x in (d["rows"] if isinstance(d, dict) else d) if "tree" in x}
    if a.prompted and Path(a.prompted).exists():
        for x in json.load(open(a.prompted))["rows"]:
            trees.setdefault(f"prompt: {x['arm']}", {})[x["post"]] = {str([tuple(p) for p in h]): q for h, q in x["choices"]}
    train, _ = X.load_split("v71"); extra = {}
    for spec in a.readout:
        name, rest = spec.split("=", 1); files, g = (rest.split("@") + [None])[:2]; rw = {}
        for f in files.split("+"):
            rw.update(X.load_raw(f))
        tr = [r for r in train if r["post"] in rw]
        if g == "best":                              # the exponent whose plan is worth most in the second writer's world, on the training worlds of the files
            WB = {r["post"]: RT.tables(r, cal, T2, None, None)["B"] for r in tr}; grid = np.exp(np.linspace(np.log(0.25), np.log(4.0), 9)); sc = []
            for x in grid:
                v = []
                for r in tr:
                    pm, Lm, _ = X.WM(rw[r["post"]], float(x)); v.append(WB[r["post"]].run(RT.greedy_with(V7.StopPlanner(np.array(pm, float), [np.array(L, float) for L in Lm], R7.LAM, R7.CAP)))[0])
                sc.append(float(np.mean(v)))
            g = float(grid[int(np.argmax(sc))]); print(f"read-out {name}: exponent grid {grid.round(2).tolist()} -> value in B on {len(tr)} training worlds {np.round(sc, 3).tolist()}", flush=True)
        else:
            g = float(g) if g else X.fit_gamma(tr, rw)[0]
        extra[name] = (rw, g)
        print(f"read-out {name}: {len(rw)} worlds, {len(tr)} training worlds, exponent {g}, development worlds {sum(r['post'] in rw for r in dev)}", flush=True)
    val = {}; missed = {}; agree = {}
    for rec in dev:
        T = RT.tables(rec, cal, T2, raw, gamma); pols = {"best plan (this judge)": None}
        for name, (rw, g) in extra.items():
            if rec["post"] in rw:
                pm, Lm, _ = X.WM(rw[rec["post"]], g); T[f"M:{name}"] = V7.StopPlanner(np.array(pm, float), [np.array(L, float) for L in Lm], R7.LAM, R7.CAP)
        for nm, (t1, t2) in V7.RULES.items():
            pols[f"rule: {nm}"] = R7.rule_chooser(rec, t1, t2)
        for m in [k for k in T if k.startswith("M")]:
            gm = T[m].gains(())[0]
            for w in ("S", "Ac", "B"):
                gw = T[w].gains(())[0]; agree.setdefault(m, {}).setdefault(w, []).append((float(spearmanr(gm, gw)[0]), float(int(np.argmax(gm)) == int(np.argmax(gw)))))
        for k in T:
            pols[f"plan on {k}"] = RT.greedy_with(T[k])
        for name, tr in trees.items():
            if rec["post"] in tr:
                pols[name], m = from_tree(tr[rec["post"]]); missed[name] = m if name not in missed else missed[name]
        for name, ch in pols.items():
            for j, sp in T.items():
                v = sp.run(RT.greedy_with(sp)) if ch is None else sp.run(ch); val.setdefault(name, {}).setdefault(j, {})[rec["post"]] = (float(v[0]), float(v[2]))
    rng = np.random.default_rng(0); res = {}

    def ci(v):
        v = np.array(v); b = rng.integers(0, len(v), (4000, len(v))); return [round(float(v.mean()), 3)] + np.percentile(v[b].mean(1), [2.5, 97.5]).round(3).tolist()
    JUDGES = ["S", "Ac", "B", "M"] + [f"M:{n}" for n in extra]
    for sub, keep in (("all", lambda p: True), ("with_M", lambda p: p in raw)):
        res[sub] = {}
        for name in val:
            res[sub][name] = {}
            for j in JUDGES:
                d = {p: v for p, v in val[name].get(j, {}).items() if keep(p)}
                if d:
                    res[sub][name][j] = {"J": ci([v[0] for v in d.values()]), "n": round(float(np.mean([v[1] for v in d.values()])), 2), "worlds": len(d)}
        base = [n for n in ("prompt: told", "prompt: plain", "rule: record_then_others") if n in val]; res[sub]["paired"] = {}
        for name in val:
            for b in base:
                if name == b or name.startswith("plan on") or name.startswith("best"):
                    continue
                for j in JUDGES:
                    ps = [p for p in val[name].get(j, {}) if p in val[b].get(j, {}) and keep(p)]
                    if ps:
                        res[sub]["paired"][f"{name} - {b} | {j}"] = ci([val[name][j][p][0] - val[b][j][p][0] for p in ps]) + [len(ps)]
        ms = [n for n in val if n.startswith("plan on M:")]; ts = [spec.split("=", 1)[0] for spec in a.trees]
        for i, x in enumerate(ts):                   # run 4: every pair of the named trained policies, under every judge
            for y in ts[:i] + [n for n in val if n.startswith("plan on M")]:
                for j in JUDGES:
                    ps = [p for p in val[x].get(j, {}) if p in val[y].get(j, {}) and keep(p)]
                    if ps:
                        res[sub]["paired"][f"{x} - {y} | {j}"] = ci([val[x][j][p][0] - val[y][j][p][0] for p in ps]) + [len(ps)]
        for i, x in enumerate(ms):                   # scale test: one model's plan against another's, same worlds, writers as judges
            for y in ms[:i]:
                for j in ("S", "Ac", "B"):
                    ps = [p for p in val[x].get(j, {}) if p in val[y].get(j, {}) and keep(p)]
                    if ps:
                        res[sub]["paired"][f"{x} - {y} | {j}"] = ci([val[x][j][p][0] - val[y][j][p][0] for p in ps]) + [len(ps)]
    res["agreement"] = {m: {w: np.nanmean(np.array(v), 0).round(3).tolist() + [len(v)] for w, v in d.items()} for m, d in agree.items()}
    json.dump({"summary": res, "values": val, "exponents": {n: g for n, (_, g) in extra.items()}}, open(Path(a.out) / f"{a.tag}.json", "w"), indent=1)
    print("agreement of each model's first-question values with each writer's (rank correlation, same best question, worlds):", res["agreement"])
    for sub in ("all", "with_M"):
        print("==", sub)
        for name, d in res[sub].items():
            if name != "paired":
                print(f"{name:32s}", "  ".join(f"{j} {x['J'][0]:.3f} [{x['J'][1]:.2f},{x['J'][2]:.2f}] n{x['n']}" for j, x in d.items()))
        for k, v in res[sub]["paired"].items():
            print("  ", k, v)
    print("JUDGES TABLE DONE", flush=True)


if __name__ == "__main__":
    main()
