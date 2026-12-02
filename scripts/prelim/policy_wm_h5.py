"""Hypothesis 5 (docs/BELIEF_REBUILD.md 22.28): is there anything to gain from the person, or does the kind of question
carry the value? Exact values on tables, no model.

A ladder of choosers, each valued exactly on the development worlds under one judge's tables (S first writer, B second):
  kind, fixed      the k kinds of question worth most on the training worlds, asked whatever the answers (k set on training)
  kind, adaptive   a tree over (kind asked, which answer came back), grown greedily on the training worlds: it hears the
                   answers but knows nothing else about the person
  person, fixed    the best fixed set of questions for this world (knows the world exactly, ignores the answers)
  person, adaptive the best plan for this world (the ceiling)
  person as read by the other writer   a plan on the other writer's tables, valued under this judge: what an
                   imperfect but real reading of the opening is worth
A kind is the question type and its occurrence in the world ("frequency#0"), which a chooser can see without the person.

  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_h5.py --out data/belief/private/v71/local
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402
import policy_wm_roots as RT  # noqa: E402

from pals import belief_rl7 as R7  # noqa: E402

LAM, CAP = R7.LAM, R7.CAP


def kinds(rec):
    seen = {}; out = []
    for q in rec["questions"]:
        t = q["tags"][0]; out.append(f"{t}#{seen.get(t, 0)}"); seen[t] = seen.get(t, 0) + 1
    return out


def grow(worlds):
    """worlds: list of (planner, kinds). A greedy person-blind tree: node = tuple of (kind, answer index); value = kind or None."""
    tree = {}

    def node(key, live):                              # live: list of (world index, reach probability, history in that world's indices)
        if len(key) >= CAP or not live:
            return
        tot = {}
        for i, pr, h in live:
            sp, ks = worlds[i]; g, _ = sp.gains(h)
            for q, k in enumerate(ks):
                if np.isfinite(g[q]):
                    tot[k] = tot.get(k, 0.0) + pr * (g[q] - LAM)
        if not tot or max(tot.values()) <= 0:
            tree[key] = None; return
        k = max(tot, key=tot.get); tree[key] = k; nxt = {}
        for i, pr, h in live:
            sp, ks = worlds[i]
            if k not in ks:
                continue
            q = ks.index(k); _, pa = sp.gains(h)
            for a in range(sp.A):
                if pa[q, a] > 1e-9:
                    nxt.setdefault(a, []).append((i, pr * pa[q, a], h + ((q, a),)))
        for a, lv in nxt.items():
            node(key + ((k, a),), lv)
    node((), [(i, 1.0, ()) for i in range(len(worlds))]); return tree


def tree_chooser(tree, ks):
    def choose(h):
        k = tree.get(tuple((ks[q], a) for q, a in h))
        return ks.index(k) if k is not None and k in ks else None
    return choose


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--train-n", type=int, default=None); ap.add_argument("--judges", default="B,S"); a = ap.parse_args()
    train, dev = X.load_split("v71"); cal = json.load(open(X.ROOT / "data/belief/v73_calib.json")); T2 = json.load(open(X.ROOT / "data/belief/private/v73/tables2.json"))
    train = [r for r in train if r["post"] in T2["lik"]]; dev = [r for r in dev if r["post"] in T2["lik"]]; train = train[:a.train_n] if a.train_n else train
    print(len(train), "training worlds,", len(dev), "development worlds", flush=True); rng = np.random.default_rng(0); res = {}

    def ci(v):
        v = np.array(v, float); b = rng.integers(0, len(v), (4000, len(v))); return [round(float(v.mean()), 3)] + np.percentile(v[b].mean(1), [2.5, 97.5]).round(3).tolist()
    Ttr = [RT.tables(r, cal, T2, None, None) for r in train]; Tdv = [RT.tables(r, cal, T2, None, None) for r in dev]; ktr = [kinds(r) for r in train]; kdv = [kinds(r) for r in dev]
    for j, other in [x for x in (("B", "S"), ("S", "B")) if x[0] in a.judges.split(",")]:
        g1 = {}
        for T, ks in zip(Ttr, ktr):
            for k, g in zip(ks, T[j].gains(())[0]):
                g1.setdefault(k, []).append(float(g))
        km = {k: float(np.mean(v)) for k, v in g1.items()}; order = sorted(km, key=km.get, reverse=True)
        fixed = lambda ks, n: X.static([ks.index(k) for k in order if k in ks][:n])  # noqa: E731
        ktrain = {n: float(np.mean([T[j].run(fixed(ks, n))[0] for T, ks in zip(Ttr, ktr)])) for n in (1, 2, 3, 4)}; n = max(ktrain, key=ktrain.get)
        tree = grow([(T[j], ks) for T, ks in zip(Ttr, ktr)]); rows = []
        for r, T, ks in zip(dev, Tdv, kdv):
            sp = T[j]; g = sp.gains(())[0]; first_kind = next(ks.index(k) for k in order if k in ks)
            rows.append({"post": r["post"], "kind_fixed": sp.run(fixed(ks, n))[0], "kind_adaptive": sp.run(tree_chooser(tree, ks))[0], "person_fixed": sp.best_fixed_set()[0],
                         "person_adaptive": sp.run(sp.optimal)[0], "person_greedy": sp.run(sp.greedy)[0], "other_writer_plan": sp.run(RT.greedy_with(T[other]))[0],
                         "first_best": float(g.max()), "first_kind": float(g[first_kind]), "first_is_best": float(first_kind == int(np.argmax(g))),
                         "r2_num": float(((g - np.array([km.get(k, np.mean(list(km.values()))) for k in ks])) ** 2).sum()), "g": g.tolist()})
            print(j, len(rows), {k: round(v, 3) for k, v in rows[-1].items() if k not in ("post", "g")}, flush=True)
        allg = np.concatenate([x["g"] for x in rows]); col = lambda k: [x[k] for x in rows]  # noqa: E731
        out = {"worlds": len(rows), "kinds asked by the fixed chooser": order[:n], "tree root": tree.get(()), "tree nodes": len(tree),
               "value": {k: ci(col(k)) for k in ("kind_fixed", "kind_adaptive", "person_fixed", "person_greedy", "person_adaptive", "other_writer_plan")},
               "gain from knowing the person exactly, answers ignored (person_fixed - kind_fixed)": ci(np.array(col("person_fixed")) - np.array(col("kind_fixed"))),
               "gain from knowing the person exactly, answers heard (person_adaptive - kind_adaptive)": ci(np.array(col("person_adaptive")) - np.array(col("kind_adaptive"))),
               "gain from hearing the answers, person unknown (kind_adaptive - kind_fixed)": ci(np.array(col("kind_adaptive")) - np.array(col("kind_fixed"))),
               "gain from the other writer's reading of the person (other_writer_plan - kind_adaptive)": ci(np.array(col("other_writer_plan")) - np.array(col("kind_adaptive"))),
               "first question: information of the world's best": ci(col("first_best")), "first question: information of the best kind": ci(col("first_kind")),
               "first question: best kind is the world's best": ci(col("first_is_best")),
               "share of the variance of first-question information explained by the kind": round(1 - float(sum(col("r2_num"))) / float(((allg - allg.mean()) ** 2).sum()), 3)}
        res[j] = out; print("\n== judge", j)
        for k, v in out.items():
            if isinstance(v, dict):
                print(" ", k)
                for kk, vv in v.items():
                    print("     ", kk, vv)
            else:
                print(" ", k, v)
        for x in rows:
            x.pop("g")
        res[j + "_rows"] = rows
    json.dump(res, open(Path(a.out) / f"h5_{a.judges.replace(',', '')}.json", "w"), indent=1); print("H5 DONE")


if __name__ == "__main__":
    main()
