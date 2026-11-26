"""Dependent answers: how much do the exact scores rely on answers being independent given the hypothesis?
(docs/BELIEF_REBUILD.md 22.12; a sensitivity analysis, nothing adopted, no model is trained.)

The worlds draw every answer separately from the true hypothesis's row, so two questions about the same thing count as
two independent pieces of evidence. The "echo" environment relaxes that with one number rho and stays exact:

  when a question is "related" to one already asked, the person repeats themselves with probability rho, that is, they
  answer as the listener would already predict (the predictive P(a | history)), which carries no new evidence; with
  probability 1 - rho they answer from the true hypothesis's row. Likelihood of answer a to a related question:
      (1 - rho) L_q(a | h) + rho P(a | history).
  rho = 0 is the environment of record; rho = 1 makes a related question worth exactly 0 bits.

"Related" (--mode): type = same question type, with frequency/objective_record and recent_instance/record_recent merged
(the same thing asked from memory and from a record); all = every later question (person-level consistency);
cal = rho_same for the type families and rho_cross for every other later question (values measured by
policy_wm_dep_pairs.py).

Per development world, for each rho: the value of greedy and of a width-limited lookahead that plan for the echo
environment ("aware") and that plan for the environment of record but are scored in the echo one ("naive"), and the
trained model's saved conversation paths (states.jsonl; choice by d) re-scored, with importance weights where the
answer distribution differs. Writes OUT/dep.json.

  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_dep.py --out data/belief/private/v71/local [--cal RS RC]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402

from pals import belief_rl7 as R7  # noqa: E402

MERGE = {"objective_record": "frequency", "record_recent": "recent_instance"}
RHOS = (0.0, 0.25, 0.5, 0.75, 1.0)


def H(p):
    p = p[p > 0]; return float(-(p * np.log2(p)).sum())


class Echo:
    def __init__(self, rec, rho, mode, rho_cross=0.0):
        p = np.array([h["prior"] for h in rec["hypotheses"]], float); self.p = p / p.sum(); liks = [np.array(L, float) for L in rec["lik"]]
        self.nQ = len(liks); self.A = max(L.shape[1] for L in liks); self.L = np.zeros((self.nQ, len(p), self.A))
        for q, L in enumerate(liks):
            self.L[q, :, :L.shape[1]] = L
        self.fam = [MERGE.get(q["tags"][0], q["tags"][0]) for q in rec["questions"]]; self.rho, self.mode, self.rc = rho, mode, rho_cross

    def rho_of(self, q, asked):
        """Probability that the answer to q is an echo, given the questions already asked."""
        if not asked:
            return 0.0
        if self.mode == "all":
            return self.rho
        same = any(self.fam[x] == self.fam[q] for x in asked)
        return self.rho if same else (self.rc if self.mode == "cal" else 0.0)

    def gains(self, pp, asked):
        """Expected information of every question at posterior pp (bits), the answer probabilities, and the posteriors."""
        pa = np.einsum("h,qha->qa", pp, self.L); r = np.array([self.rho_of(q, asked) for q in range(self.nQ)])
        Le = (1 - r)[:, None, None] * self.L + r[:, None, None] * pa[:, None, :]; joint = pp[None, :, None] * Le
        with np.errstate(divide="ignore", invalid="ignore"):
            post = np.where(pa[:, None, :] > 0, joint / pa[:, None, :], 0.0); hc = -np.where(post > 0, post * np.log2(post), 0.0).sum(1)
        g = H(pp) - (pa * hc).sum(1); g[list(asked)] = -np.inf
        return g, pa, post

    def post_of(self, hist):
        pp = self.p.copy(); asked = []
        for q, a in hist:
            _, _, post = self.gains(pp, asked); pp = post[q, :, a]; asked.append(q)
        return pp

    def run(self, choose, hist=(), pp=None):
        """Exact expected (net value, information, questions, related questions asked) of choose(hist) -> q or None."""
        pp = self.p if pp is None else pp; q = choose(hist) if len(hist) < R7.CAP else None
        if q is None:
            return np.zeros(4)
        asked = [x for x, _ in hist]; g, pa, post = self.gains(pp, asked); tot = np.array([g[q] - R7.LAM, g[q], 1.0, float(self.rho_of(q, asked) > 0 or self._rel(q, asked))])
        for a in range(self.A):
            if pa[q, a] > 1e-12:
                tot = tot + pa[q, a] * self.run(choose, hist + ((q, a),), post[q, :, a])
        return tot

    def _rel(self, q, asked):
        return any(self.fam[x] == self.fam[q] for x in asked)

    def greedy(self):
        def choose(hist):
            g, _, _ = self.gains(self.post_of(hist), [x for x, _ in hist]); return int(np.argmax(g)) if g.max() > R7.LAM else None
        return choose

    def lookahead(self, width=5):
        """Best question by a full-depth search restricted to the `width` highest one-step gains at every state."""
        memo = {}

        def V(hist, pp):
            if hist in memo:
                return memo[hist]
            asked = [x for x, _ in hist]; g, pa, post = self.gains(pp, asked); best = (0.0, None)
            for q in np.argsort(-g)[:width]:
                if not np.isfinite(g[q]):
                    continue
                v = g[q] - R7.LAM
                if len(hist) + 1 < R7.CAP:
                    v += sum(pa[q, a] * V(hist + ((int(q), a),), post[q, :, a])[0] for a in range(self.A) if pa[q, a] > 1e-12)
                if v > best[0]:
                    best = (float(v), int(q))
            memo[hist] = best; return best

        return lambda hist: V(hist, self.post_of(hist))[1]


def model_path(env, env0, states, post):
    """The trained model's saved path (choice by d), valued in env. Where every answer's state was saved the expectation
    is exact; where one answer was sampled (under the environment of record) it is reweighted."""
    def val(hist, pp, pp0):
        s = states.get((post, hist))
        if s is None or len(hist) >= R7.CAP:
            return np.zeros(4)
        d = (np.array(s["trained"]) - np.array(s["base"])) * np.array(s["ntok"]); q = s["menu"][int(np.argmax(d))]
        if q == R7.STOP:
            return np.zeros(4)
        asked = [x for x, _ in hist]; g, pa, po = env.gains(pp, asked); _, pa0, po0 = env0.gains(pp0, asked)
        tot = np.array([g[q] - R7.LAM, g[q], 1.0, float(env._rel(q, asked))])
        kids = [a for a in range(env.A) if (post, hist + ((q, a),)) in states]; full = all(a in kids for a in range(env.A) if pa0[q, a] > 1e-9)
        for a in kids:
            w = pa[q, a] if full else pa[q, a] / pa0[q, a]
            tot = tot + w * val(hist + ((q, a),), po[q, :, a], po0[q, :, a])
        return tot
    return val((), env.p, env0.p)


def ci(x, n=10000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed); b = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [round(float(x.mean()), 3), round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--cal", type=float, nargs="+", default=None, help="pairs rho_same rho_cross: the calibrated mode only, written to dep_cal.json")
    a = ap.parse_args(); out = Path(a.out); _, dev = X.load_split("v71"); dev = dev[:a.limit] if a.limit else dev
    states = {}
    for x in open(out / "states.jsonl"):
        s = json.loads(x)
        if s["group"] == "dev":
            states[(s["post"], tuple(map(tuple, s["hist"])))] = s
    grid = [("type", r, 0.0) for r in RHOS] + [("all", r, 0.0) for r in RHOS[1:]]
    if a.cal:
        grid = [("type", 0.0, 0.0)] + [("cal", a.cal[i], a.cal[i + 1]) for i in range(0, len(a.cal), 2)]
    rows = {f"{m}_{r}": {k: [] for k in ("greedy_aware", "greedy_naive", "look_aware", "look_naive", "model")} for m, r, _ in grid}
    for i, rec in enumerate(dev):
        e0 = Echo(rec, 0.0, "type"); g0, l0 = e0.greedy(), e0.lookahead()
        for m, r, rc in grid:
            e = Echo(rec, r, m, rc); o = rows[f"{m}_{r}"]
            o["greedy_aware"].append(e.run(e.greedy()).tolist()); o["greedy_naive"].append(e.run(g0).tolist())
            o["look_aware"].append(e.run(e.lookahead()).tolist()); o["look_naive"].append(e.run(l0).tolist())
            o["model"].append(model_path(e, e0, states, rec["post"]).tolist())
        print(i, rec["post"], "J* stored", round(rec["stop_values"]["J_star"], 3), "lookahead rho 0", round(rows["type_0.0"]["look_aware"][-1][0], 3),
              "greedy", round(rows["type_0.0"]["greedy_aware"][-1][0], 3), "stored", round(rec["stop_values"]["J_greedy"], 3), flush=True)
    res = {"n": len(dev), "J_star_stored": round(float(np.mean([r["stop_values"]["J_star"] for r in dev])), 3),
           "J_greedy_stored": round(float(np.mean([r["stop_values"]["J_greedy"] for r in dev])), 3), "grid": {}}
    for k, o in rows.items():
        res["grid"][k] = {}
        for pol, v in o.items():
            v = np.array(v); res["grid"][k][pol] = {"value": ci(v[:, 0]), "info": round(float(v[:, 1].mean()), 3), "questions": round(float(v[:, 2].mean()), 3),
                                                    "related_questions": round(float(v[:, 3].mean()), 3)}
        v = {p: np.array(o[p])[:, 0] for p in o}; res["grid"][k]["model_share_of_look_aware"] = round(float(v["model"].mean() / v["look_aware"].mean()), 3)
        res["grid"][k]["look_aware_minus_model"] = ci(v["look_aware"] - v["model"]); res["grid"][k]["look_naive_loss"] = ci(v["look_aware"] - v["look_naive"])
    res["per_world"] = {k: {p: np.round(np.array(v)[:, 0], 4).tolist() for p, v in o.items()} for k, o in rows.items()}; res["posts"] = [r["post"] for r in dev]
    json.dump(res, open(out / ("dep_cal.json" if a.cal else "dep.json"), "w"), indent=1)
    for k, v in res["grid"].items():
        print(k, {p: (x["value"][0], x["related_questions"]) for p, x in v.items() if isinstance(x, dict)}, "share", v["model_share_of_look_aware"], flush=True)
    print("DEP DONE", flush=True)


if __name__ == "__main__":
    main()
