"""Where the value is, without a model run (docs/BELIEF_REBUILD.md 22.11). Planner only, plus the states the laptop
already scored (OUT/states.jsonl). Development worlds; prints JSON and writes OUT/headroom.json.

  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_headroom.py --out data/belief/private/v71/local
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402

from pals import belief_rl7 as R7  # noqa: E402

TIERS = ("decisive", "branch", "moderate", "weak", "irrelevant")


def ci(x, n=10000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed); b = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [round(float(x.mean()), 3), round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)]


def forced(sp, hist, k, memo):
    """Best value of asking exactly k more questions (no stop)."""
    if k == 0:
        return 0.0
    key = (frozenset(hist), k)
    if key not in memo:
        g, pa = sp.gains(hist); best = -np.inf
        order = np.argsort(-g)[:4] if k > 1 else [int(np.argmax(g))]      # the 4 best one-step questions bound the search
        for q in order:
            if not np.isfinite(g[q]):
                continue
            v = g[q] - sp.lam + sum(pa[q, a] * forced(sp, hist + ((int(q), a),), k - 1, memo) for a in range(sp.A) if pa[q, a] > 1e-12)
            best = max(best, v)
        memo[key] = best
    return memo[key]


def tier_policy(rec, seed, k=3, use_type=None):
    """Knows only each question's tier: asks a random unasked question of the best tier left, k questions."""
    tier = [TIERS.index(q["tags"][1]) for q in rec["questions"]]

    def choose(hist):
        if len(hist) >= k:
            return None
        asked = {q for q, _ in hist}; left = [q for q in range(len(tier)) if q not in asked]; b = min(tier[q] for q in left)
        c = [q for q in left if tier[q] == b]; r = np.random.default_rng(abs(hash((seed, tuple(sorted(asked))))) % (2 ** 32))
        return int(c[r.integers(len(c))])
    return choose


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--run", required=True); a = ap.parse_args(); out = Path(a.out)
    train, dev = X.load_split("v71"); by = {r["post"]: r for r in dev}; o = {}; X.ensure_root(dev, Path(a.run) / "root_q.json")   # the root recursion is stored
    # 2. what the pair loss asks of the stop sentence: its true place on the menu, by depth, against the model's
    st = [json.loads(x) for x in open(out / "states.jsonl")]; st = [s for s in st if s.get("group") == "dev"]; dep = {}
    for s in st:
        r = by[s["post"]]; hist = tuple(map(tuple, s["hist"])); menu = s["menu"]; Q = R7.qstar(r, hist, menu); si = menu.index(R7.STOP)
        d = X.BETA * (np.array(s["trained"]) - np.array(s["base"])) * np.array(s["ntok"]); qd = np.delete(d, si); qQ = np.delete(Q, si)
        g, _ = R7.PLAN(r).gains(hist); pick = menu[int(np.argmax(np.where(np.arange(len(menu)) == si, -np.inf, d)))]
        D = dep.setdefault(len(hist), {k: [] for k in ("true_rank_stop", "model_rank_stop", "share_q_beat_stop", "share_q_lose_to_stop", "pairs_stop_wins", "pairs_stop_loses",
                                                       "should_stop", "next_q_value_model", "next_q_value_best", "next_q_positive_model", "n_menu")})
        D["true_rank_stop"].append(1 + int((qQ > 0).sum())); D["model_rank_stop"].append(1 + int((qd > d[si]).sum())); D["n_menu"].append(len(menu))
        D["share_q_beat_stop"].append(float((qQ >= X.MARGIN).mean())); D["share_q_lose_to_stop"].append(float((qQ <= -X.MARGIN).mean()))
        D["pairs_stop_wins"].append(int((qQ <= -X.MARGIN).sum())); D["pairs_stop_loses"].append(int((qQ >= X.MARGIN).sum()))
        D["should_stop"].append(float(qQ.max() <= 0)); v = float(g[pick]) - R7.LAM     # the model's best question, asked and then stop
        D["next_q_value_model"].append(v); D["next_q_positive_model"].append(float(v > 0)); D["next_q_value_best"].append(float(np.max(g[np.isfinite(g)])) - R7.LAM)
    o["stop_by_depth"] = {str(k): {m: round(float(np.mean(v)), 3) for m, v in D.items()} | {"n": len(D["n_menu"])} for k, D in sorted(dep.items())}
    print(json.dumps(o, indent=1), flush=True)
    # 1. planner-only policies on the development worlds
    pol = {"optimal": [], "greedy_own_stop": [], "best_exactly_2": [], "best_exactly_3": [], "greedy_exactly_3": [],
           "tier_only_3": [], "tier_only_2": [], "best_first_then_stop": [], "n_optimal": []}
    for r in dev:
        sp = R7.PLAN(r); sv = r["stop_values"]; pol["optimal"].append(sv["J_star"]); pol["n_optimal"].append(sv["n_star"]); pol["greedy_own_stop"].append(sv["J_greedy"])
        memo = {}
        for k in (2, 3):
            pol[f"best_exactly_{k}"].append(forced(sp, (), k, memo))
        pol["greedy_exactly_3"].append(sp.run(lambda h: int(np.argmax(sp.gains(h)[0])) if len(h) < 3 else None)[0])
        for k in (2, 3):
            pol[f"tier_only_{k}"].append(float(np.mean([sp.run(tier_policy(r, s, k))[0] for s in range(8)])))
        pol["best_first_then_stop"].append(float(np.max(r["r1"])) - R7.LAM); print(len(pol["optimal"]), flush=True)
    o["planner_policies"] = {k: ci(v) for k, v in pol.items()}
    json.dump(o, open(out / "headroom.json", "w"), indent=1); print(json.dumps(o, indent=1))


if __name__ == "__main__":
    main()
