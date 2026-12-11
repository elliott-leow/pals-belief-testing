"""REBUILD 22.41: the policy trained on its own prior and answer tables, from stored trees (no model is called).

(a) Equal numbers of questions: the untrained LLM's tree cut after k questions (k = 0..4), its information interpolated
    to the trained policy's expected number of questions in each world; and the first question alone.
(b) Price per question: fixed policies revalued as information - price x questions; plans (greedy, as in run 4's
    "plan on ...") made again at each price.
(c) All 95 development worlds in the tables of record (B): the trained policy against the plan on its own prior and
    answer tables, the question-type policy, the best fixed rule, the policy trained on B and the 32B in its own world.

Every policy is scored exactly over its whole answer tree; a history the saved tree does not hold counts as a stop.
Intervals: 4000 bootstrap draws over worlds, seed 0.

  PYTHONPATH=src .venv/bin/python scripts/prelim/ownworld_cpu.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402
import policy_wm_roots as RT  # noqa: E402
from policy_wm_judges import from_tree  # noqa: E402

from pals import belief_rl7 as R7  # noqa: E402
from pals import belief_world7 as V7  # noqa: E402

EXT = Path("/Volumes/Crucial X8/pals_outputs/run4/gpu/exp_policy_wm")
R4 = X.ROOT / "data/belief/private/v71/run4"
TREES = {"own world 7B": EXT / "Olmo-3-7B-Instruct/v71_letters_c73t_M1/dpo_d_M_anchor/result.json",
         "trained on B, soft (no notes) 7B": EXT / "Olmo-3-7B-Instruct/v71_letters_c73t/soft_d_anchor/result.json",
         "own world 32B (180 worlds)": EXT / "Olmo-3.1-32B-Instruct/v71_letters_c73t_M1n180/dpo_d_M_anchor/result.json"}
PROMPTED = X.ROOT / "data/belief/private/v71/local/mlxm/judges/prompt_judges.json"
UNTRAINED = {"plain": "untrained, no instruction", "told": "untrained, told"}
READOUT, GAMMA = R4 / "scale/Olmo-3-7B-Instruct/readout.json", 1.0
BASELINES = EXT / "Olmo-3-7B-Instruct/v71_letters_c73t_M1/baselines_s0_373.json"
PRICES = (0.0, 0.1, 0.2, 0.3, 0.5)
MAIN = "own world 7B"
rng = np.random.default_rng(0)


def ci(v):
    v = np.asarray(v, float); b = rng.integers(0, len(v), (4000, len(v)))
    return [round(float(v.mean()), 3)] + np.percentile(v[b].mean(1), [2.5, 97.5]).round(3).tolist() + [len(v)]


def greedy(sp, price):
    """Run 4's plan ("plan on X" = RT.greedy_with), with the price as the threshold; asked questions are masked."""
    def choose(h):
        g, _ = sp.gains(h); g = np.array(g, float); g[[q for q, _ in h]] = -np.inf
        return int(np.argmax(g)) if g.max() > price else None
    return choose


def cut(choose, k):
    return lambda h: None if len(h) >= k else choose(h)


def missing_mass(sp, tree):
    """Probability, under the judge sp, of reaching a history (before the cap) that the saved tree does not hold,
    and the probability of a stop the tree itself records. Missing histories are scored as stops (a floor).
    Tree keys are strings such as "[(7, 0), (13, 1)]": pairs of (question, answer)."""
    t = {frozenset((int(q), int(a)) for q, a in re.findall(r"\((\d+),\s*(\d+)\)", k)): v for k, v in tree.items()}

    def go(h):
        if len(h) >= R7.CAP:
            return np.zeros(2)
        k = frozenset(h)
        if k not in t:
            return np.array([1.0, 0.0])
        if t[k] is None:
            return np.array([0.0, 1.0])
        q = t[k]; _, pa = sp.gains(h)
        return sum((pa[q, a] * go(h + ((q, a),)) for a in range(sp.A) if pa[q, a] > 1e-12), np.zeros(2))
    return go(())


def interp(n_t, n_u, i_u):
    """Information of the cut untrained tree at the trained policy's expected number of questions (no extrapolation)."""
    if n_t >= n_u[-1]:
        return i_u[-1]
    for k in range(len(n_u) - 1):
        if n_u[k] <= n_t <= n_u[k + 1]:
            return i_u[k + 1] if n_u[k + 1] == n_u[k] else i_u[k] + (n_t - n_u[k]) / (n_u[k + 1] - n_u[k]) * (i_u[k + 1] - i_u[k])
    return i_u[0]


def main():
    train, dev = X.load_split("v71")
    cal = json.load(open(X.ROOT / "data/belief/v73_calib.json")); T2 = json.load(open(X.ROOT / "data/belief/private/v73/tables2.json"))
    rw = X.load_raw(READOUT)
    trees = {}
    for name, f in TREES.items():
        d = json.load(open(f)); trees[name] = {x["post"]: x["tree"] for x in (d["rows"] if isinstance(d, dict) else d) if "tree" in x}
    for x in json.load(open(PROMPTED))["rows"]:
        if x["arm"] in UNTRAINED:
            trees.setdefault(UNTRAINED[x["arm"]], {})[x["post"]] = {str([tuple(p) for p in h]): q for h, q in x["choices"]}
    bl = json.load(open(BASELINES))["res"]; type_k = int(bl["type_k"]); rule1 = bl["rule1"]
    print(f"trees: { {k: len(v) for k, v in trees.items()} }; question-type policy k={type_k}; best fixed rule {rule1}", flush=True)

    rows, miss = {}, {}
    for rec in dev:
        p = rec["post"]; B = RT.tables(rec, cal, T2, None, None)["B"]
        pm, Lm, _ = X.WM(rw[p], GAMMA); M = V7.StopPlanner(np.array(pm, float), [np.array(L, float) for L in Lm], R7.LAM, R7.CAP)
        judges = {"B": B, "M:7B": M}; r = {}
        pols = {name: tr[p] for name, tr in trees.items() if p in tr}
        for name, tree in pols.items():
            ch, m = from_tree(tree)
            for j, sp in judges.items():
                full = sp.run(ch); r[(name, j)] = (full[1], full[2])
                r[(name, j, "cuts")] = [sp.run(cut(ch, k))[1:3] for k in range(R7.CAP + 1)]
                r[(name, j, "missing")] = missing_mass(sp, tree)
            miss[name] = miss.get(name, 0) + m[0]
        t1, t2 = V7.RULES[rule1]; ch = R7.rule_chooser(rec, t1, t2)
        for j, sp in judges.items():
            v = sp.run(ch); r[("best fixed rule", j)] = (v[1], v[2])
        jt = bl["rows"][p]["J_type"]; r[("question-type policy", "B")] = (jt + R7.LAM * type_k, float(type_k))
        for price in PRICES:                              # plans made again at each price, valued in B (and in M:7B)
            for pname, planner in (("best plan (B)", B), ("plan on its own prior and answer tables", M)):
                for j, sp in judges.items():
                    v = sp.run(greedy(planner, price)); r[(pname, j, price)] = (v[1], v[2])
        rows[p] = r
    print("histories not in a saved tree (counted as stops):", miss, flush=True)
    posts = [rec["post"] for rec in dev]; u40 = [p for p in posts if ("untrained, no instruction", "B") in rows[p]]
    out = {"worlds": len(posts), "untrained_worlds": len(u40), "type_k": type_k, "rule1": rule1, "missed_histories": miss}

    def val(p, name, j, price):
        if (name, j) in rows[p]:
            info, n = rows[p][(name, j)]
        else:
            info, n = rows[p][(name, j, price)]
        return info - price * n, info, n

    # (a) equal numbers
    a = {}
    for j in ("B", "M:7B"):
        for u in UNTRAINED.values():
            d_eq, d_first = [], []
            for p in u40:
                it, nt = rows[p][(MAIN, j)]; cu = rows[p][(u, j, "cuts")]
                d_eq.append(it - interp(nt, [c[1] for c in cu], [c[0] for c in cu]))
                d_first.append(rows[p][(MAIN, j, "cuts")][1][0] - cu[1][0])
            a[f"{j} | trained minus {u} at equal numbers (information)"] = ci(d_eq)
            a[f"{j} | trained minus {u}, first question only (information)"] = ci(d_first)
        for name in [MAIN] + list(UNTRAINED.values()):
            a[f"{j} | {name}: information after k questions, k=0..4 (mean)"] = np.mean([[c[0] for c in rows[p][(name, j, 'cuts')]] for p in u40], 0).round(3).tolist()
            a[f"{j} | {name}: expected questions after cut k, k=0..4 (mean)"] = np.mean([[c[1] for c in rows[p][(name, j, 'cuts')]] for p in u40], 0).round(3).tolist()
        for name in [MAIN] + list(UNTRAINED.values()):
            mm = np.array([rows[p][(name, j, "missing")] for p in u40])
            a[f"{j} | {name}: probability of a missing history (scored as a stop) mean, max, worlds over 0.05; probability of a recorded stop"] = [
                round(float(mm[:, 0].mean()), 4), round(float(mm[:, 0].max()), 4), int((mm[:, 0] > 0.05).sum()), round(float(mm[:, 1].mean()), 4)]
    out["a_equal_numbers"] = a

    # (b) price per question, in B
    b = {}
    names40 = [MAIN] + list(UNTRAINED.values()) + ["plan on its own prior and answer tables", "best plan (B)", "best fixed rule", "question-type policy"]
    for price in PRICES:
        e = {}
        for name in names40:
            s = [val(p, name, "B", price) for p in u40]
            e[f"{name} (40 worlds)"] = {"score": ci([x[0] for x in s]), "information": round(float(np.mean([x[1] for x in s])), 3), "questions": round(float(np.mean([x[2] for x in s])), 2)}
        for other in list(UNTRAINED.values()) + ["plan on its own prior and answer tables"]:
            e[f"trained minus {other} (40 worlds)"] = ci([val(p, MAIN, "B", price)[0] - val(p, other, "B", price)[0] for p in u40])
        e["trained minus plan on its own prior and answer tables (95 worlds)"] = ci([val(p, MAIN, "B", price)[0] - val(p, "plan on its own prior and answer tables", "B", price)[0] for p in posts])
        b[str(price)] = e
    be = {}
    for u in UNTRAINED.values():
        dI = np.array([rows[p][(MAIN, "B")][0] - rows[p][(u, "B")][0] for p in u40]); dn = np.array([rows[p][(MAIN, "B")][1] - rows[p][(u, "B")][1] for p in u40])
        idx = rng.integers(0, len(u40), (4000, len(u40))); ratio = dI[idx].mean(1) / dn[idx].mean(1)
        be[f"trained against {u}"] = {"information difference": round(float(dI.mean()), 3), "questions difference": round(float(dn.mean()), 3),
                                      "break-even price (trained ahead above it)": [round(float(dI.mean() / dn.mean()), 3)] + np.percentile(ratio, [2.5, 97.5]).round(3).tolist()}
    b["break_even"] = be
    out["b_price"] = b

    # (c) all 95 worlds in B, at the price of record
    c, P = {}, R7.LAM
    names95 = [MAIN, "plan on its own prior and answer tables", "question-type policy", "best fixed rule", "trained on B, soft (no notes) 7B", "own world 32B (180 worlds)", "best plan (B)"]
    for name in names95:
        s = [val(p, name, "B", P) for p in posts]
        c[name] = {"score": ci([x[0] for x in s]), "information": ci([x[1] for x in s]), "questions": round(float(np.mean([x[2] for x in s])), 2)}
    for other in names95[1:]:
        c[f"trained minus {other}"] = {"score": ci([val(p, MAIN, "B", P)[0] - val(p, other, "B", P)[0] for p in posts]),
                                       "information": ci([val(p, MAIN, "B", P)[1] - val(p, other, "B", P)[1] for p in posts])}
    out["c_95_worlds"] = c
    dst = R4 / "ownworld_cpu.json"; json.dump(out, open(dst, "w"), indent=1)
    print(json.dumps(out, indent=1)); print("written", dst)


if __name__ == "__main__":
    main()
