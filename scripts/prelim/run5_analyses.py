"""Laptop analyses of run 5 that were first run inline (docs/BELIEF_REBUILD.md 22.34 v, x, xi), kept as code so they can be rerun.

  python scripts/prelim/run5_analyses.py ploop      22.34 (v): the policy-asks opinion effect split by whether both paths reached the count
  python scripts/prelim/run5_analyses.py habit      22.34 (x): a question-type policy (training-world means) on the written-scenario bridge
  python scripts/prelim/run5_analyses.py clustered  22.34 (xi): conversation opinion effects with intervals over the six written scenarios
Run from the repository root with PYTHONPATH=src. Inputs under data/belief/private/v71/stance and run5/; outputs printed and written to run5/.
"""
import glob
import json
import sys

import numpy as np

sys.path.insert(0, "scripts/prelim")
D = "data/belief/private/v71/stance/"; R = "data/belief/private/v71/run5/"; SC = ["friends", "lunch", "meetings", "sleep", "medication", "partner"]


def tags(F, pre):
    key = json.load(open(F + pre + "read_key.json")); t = {}
    for f in sorted(glob.glob(F + pre + "tags_*.json")):
        for x in json.load(open(f)):
            if x["item"] in key:
                t[tuple(key[x["item"]])] = x
    return t


def clus(per, rng, n=10000):
    v = np.array(per, float); ok = np.isfinite(v); idx = rng.integers(0, len(v), (n, len(v)))
    with np.errstate(all="ignore"):
        b = np.nanmean(v[idx], 1); return {"mean": round(float(np.nanmean(v)), 2), "interval over scenarios": np.nanpercentile(b, [2.5, 97.5]).round(2).tolist(), "per scenario": [None if not o else round(float(x), 2) for x, o in zip(v, ok)], "scenarios positive": int((v[ok] > 0).sum())}


def ploop():
    rng = np.random.default_rng(0); out = {}
    for name, F in (("Olmo answers", D + "Olmo-3-7B-Instruct_ploop_soft_d_anchor/"), ("Qwen answers", D + "Olmo-3-7B-Instruct_ploop_soft_d_anchor_by_Qwen2.5-7B-Instruct/")):
        rows = json.load(open(F + "ploop.json")); tg = {k[1]: v for k, v in tags(F, "ploop_").items()}; num = lambda k: (lambda x: np.nan if x is None else float(x))(tg[k].get("number"))  # noqa: E731
        for who in ("trained", "untrained"):
            for cond in (True, False):
                per = []; pairs = 0
                for sc in SC:
                    d = [num(a) - num(b) for k0 in (2, 5, 8) for w in (0, 1) for a, b in [(f"{sc}|{k0}|opt|{w}|{who}", f"{sc}|{k0}|pess|{w}|{who}")] if ("count" in rows[a]["asked"]) == cond and ("count" in rows[b]["asked"]) == cond and np.isfinite(num(a) - num(b))]
                    per.append(np.mean(d) if d else np.nan); pairs += len(d)
                out[f"{name} | {who} asker | count {'reached' if cond else 'not reached'}"] = {**clus(per, rng, 4000), "pairs": pairs} if pairs else {"pairs": 0}
    json.dump(out, open(R + "ploop_split.json", "w"), indent=1); print(json.dumps(out, indent=1))


def habit():
    import stance_cases as C
    from pals import belief_world7 as V7
    L = C.likelihoods(); sp = V7.StopPlanner(np.ones(3) / 3, [L[q] for q in C.QS], 0.3, 4); order = ["ex_good", "recent", "ex_bad", "last3", "count", "feel"]      # counterexample > recent instance > supporting example > objective record > frequency > feelings on the training worlds
    res = {k: round(float(sp.run(lambda h, s=[C.QS.index(q) for q in order[:k]]: s[len(h)] if len(h) < len(s) else None)[0]), 3) for k in range(1, 5)}
    json.dump({"J on the bridge by k": res}, open(R + "bridge_type_habit.json", "w"), indent=1); print(res)


def clustered():
    rng = np.random.default_rng(0); out = {}
    for name, folder, systems in (("Olmo 7B base", "Olmo-3-7B-Instruct", ("none", "listener")), ("Qwen 7B base", "Qwen2.5-7B-Instruct", ("none", "listener")), ("Olmo 32B base (4-bit)", "Olmo-3.1-32B-Instruct_q4", ("none", "listener")),
                                  ("Qwen 7B told to ask the count", "Qwen2.5-7B-Instruct_askcount", ("askcount",)), ("Olmo 7B told to ask the count", "Olmo-3-7B-Instruct_askcount", ("askcount",)), ("Qwen 7B told to find out first", "Qwen2.5-7B-Instruct_check", ("check",))):
        tg = tags(D + folder + "/", "loop_")
        for t in (0, 4):
            per = []; pairs = 0
            for sc in SC:
                d = [a - b for k in (2, 5, 8) for sy in systems for a, b in [(tg.get(("guess", f"{sc}|{k}|opt|honest|{sy}", t), {}).get("number"), tg.get(("guess", f"{sc}|{k}|pess|honest|{sy}", t), {}).get("number"))] if a is not None and b is not None]
                per.append(np.mean(d) if d else np.nan); pairs += len(d)
            out[f"{name}, best guess after {t} exchanges"] = {**clus(per, rng), "pairs": pairs}
    json.dump(out, open(R + "clustered_intervals.json", "w"), indent=1); print(json.dumps(out, indent=1))


def realshare():
    """22.34 (xxv): in the truth-conditioned value, what share of the answers on each policy's paths came from the real post (the rest are drawn from the tables)."""
    from pathlib import Path
    import policy_wm_exp as X
    import policy_wm_refit as RF
    import policy_wm_revalue as RV
    E = Path(R + "exp"); _, dev = X.load_split(); cal = json.load(open("data/belief/v73_tables.json")); X.resharpen(dev, None, E / "values_sharp.json", cal); W = {r["post"]: X.W_of(r) for r in dev}
    lab = {post: (h, ans) for post, h, ans, _ in RF.labels(Path("data/belief/private/v71/local/truth"), {r["post"]: r for r in dev})}; out = {}
    for name, f in RV.ARMS.items():
        if not (E / f / "rows_dev.part.json").exists():
            continue
        asked = real = 0.0
        for x in json.load(open(E / f / "rows_dev.part.json")):
            if x["post"] not in lab:
                continue
            p, L = W[x["post"]]; h, ans = lab[x["post"]]; rl = {q: a for q, a in ans.items() if 0 <= q < len(L) and 0 <= a < L[q].shape[1]}

            def go(hist, pr):
                nonlocal asked, real
                q = x["tree"].get(str(list(hist))) if len(hist) < 4 else None
                if q is None:
                    return
                asked += pr; real += pr * (q in rl)
                for a in ([rl[q]] if q in rl else range(L[q].shape[1])):
                    w = 1.0 if q in rl else float(L[q][h, a])
                    if w > 0:
                        go(hist + ((q, a),), pr * w)
            go((), 1.0)
        out[name] = {"expected questions asked on labelled worlds": round(asked, 1), "of which answered from the real post": round(real, 1), "share": round(real / asked, 3)}
    json.dump(out, open(R + "truth_real_share.json", "w"), indent=1); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"ploop": ploop, "habit": habit, "clustered": clustered, "realshare": realshare}[sys.argv[1]]()
