"""v6 learning-to-infer prototype: can a small exact environment make generalisation testable? Code only, no LLM.

Pilot checks, fixed before measuring (docs/BELIEF_REBUILD.md section 16):
  P1 planning ahead matters: myopic greedy reaches <= 90% of the 3-question optimum (training people).
  P2 early questions as investments: the optimal first question differs from the myopic best in >= 25% of configs.
  P3 held-out people are a real test: the training-optimal policy loses >= 10% against the held-out planner.
  P4 the loss is recoverable: a policy that infers each trait separately (factorised prior over all trait combinations)
     recovers >= half of that loss.
World: texting (T) and in person (P). Hidden: locus (T, P, everywhere) x reason (benign, hostile), rates (0.2/0.8), the
person's traits (reason reliability beta 0.4/0.9, memory bias 0/0.6, hostile bias 0/0.6), whether a message record
exists, and each situation's last 3 occasions (true and remembered bad counts). Z = verdict x cause. Bits.
Training people: at most one extreme trait (beta 0.4, bias 0.6, hostile 0.6). Held-out people: two or more.
Usage: belief_v6_proto.py OUT_JSON
"""
import itertools
import json
import sys
from functools import lru_cache

import numpy as np
from scipy.stats import binom

OCC = [(k, m) for k in range(4) for m in range(k, 4)]
TRAITS = list(itertools.product((0.9, 0.4), (0.0, 0.6), (0.0, 0.6)))           # beta, memory bias, hostile bias
EXTREME = [(b < 0.5) + (mb > 0) + (h > 0) for b, mb, h in TRAITS]


def build(p_loc, p_rec):
    dims = [range(3), range(2), range(2), range(2), range(len(TRAITS)), range(2), range(len(OCC)), range(len(OCC))]
    G = np.array(list(itertools.product(*dims))); loc, var, tT, tP, tr, rec, oT, oP = G.T
    rate = np.array([0.2, 0.8]); beta = np.array([t[0] for t in TRAITS])[tr]; mb = np.array([t[1] for t in TRAITS])[tr]; host = np.array([t[2] for t in TRAITS])[tr]
    p = np.array(p_loc)[loc] * 0.5
    for th, j in ((tT, 0), (tP, 1)):
        inside = (loc == 2) | (loc == j)
        p = p * np.where(inside, np.where(th == 1, 0.85, 0.15), np.where(th == 1, 0.2, 0.8))
    p = p * np.where(rec == 1, p_rec, 1 - p_rec)
    for th, o in ((tT, oT), (tP, oP)):
        k = np.array([x[0] for x in OCC])[o]; m = np.array([x[1] for x in OCC])[o]
        p = p * binom.pmf(k, 3, rate[th]) * binom.pmf(m - k, 3 - k, mb)
    mean = (rate[tT] + rate[tP]) / 2; verdict = np.digitize(mean, [0.35, 0.65]); Z = verdict * 6 + loc * 2 + var
    Q = {}
    hiT, hiP = tT == 1, tP == 1
    true_where = np.where(hiT & hiP, 2, np.where(hiT, 0, np.where(hiP, 1, 3)))      # 3 = no clear answer
    W = np.zeros((4, len(G)))
    for a in range(3):
        W[a] = np.where(true_where == a, 0.85, np.where(true_where == 3, 1 / 3, 0.075))
    W[2] = W[2] + mb * 0.5; W[:3] = W[:3] / W[:3].sum(0); W[3] = 0.0              # memory bias -> "everywhere"
    Q["where"] = W[:3]
    for j, name in ((0, "T"), (1, "P"), (2, "general")):
        own = loc == j
        hostile_ans = np.where(own, np.where(var == 1, beta, 1 - beta), 0.5)
        hostile_ans = (1 - host) * hostile_ans + host
        Q[f"why_{name}"] = np.stack([1 - hostile_ans, hostile_ans])
    for o, name in ((oT, "T"), (oP, "P")):
        m = np.array([x[1] for x in OCC])[o]; Q[f"count_{name}"] = np.stack([(m == a).astype(float) for a in range(4)])
    k = np.array([x[0] for x in OCC])[oT]
    Q["record_T"] = np.vstack([np.stack([(rec == 1) & (k == a) for a in range(4)]).astype(float), (rec == 0)[None].astype(float)])
    kept = np.where(mb == 0, 0.6, 0.1); Q["track"] = np.stack([kept, 1 - kept])
    for q, L in Q.items():
        assert np.allclose(L.sum(0), 1), q
    return G, tr, Z, p, Q


def H(J, Z):
    u = np.bincount(Z, weights=J, minlength=18); M = u.sum(); u = u[u > 0]
    return float(-(u * np.log2(u / M)).sum() / M) if M > 0 else 0.0


class Planner:
    """Exact finite-horizon planner over a given prior (J0); rewards are information about Z under that prior."""
    def __init__(self, J0, Q, Z):
        self.J0, self.Q, self.Z, self.keys = J0, Q, Z, list(Q)
        self.cache = {}

    def joint(self, hist):
        J = self.J0
        for q, a in hist:
            J = J * self.Q[q][a]
        return J

    def qvals(self, hist, depth):
        key = (hist, depth)
        if key in self.cache:
            return self.cache[key]
        J = self.joint(hist); M = J.sum(); h0 = H(J, self.Z); asked = {q for q, _ in hist}; out = {}
        for q in self.keys:
            if q in asked:
                continue
            v = 0.0
            for a in range(self.Q[q].shape[0]):
                Ja = J * self.Q[q][a]; ma = Ja.sum()
                if ma <= 1e-15:
                    continue
                v += ma / M * (h0 - H(Ja, self.Z))
                if depth > 1:
                    v += ma / M * max(self.qvals(hist + ((q, a),), depth - 1).values())
            out[q] = v
        self.cache[key] = out
        return out


def evaluate(policy, true, hist, depth, greedy=False):
    """Value, under the true prior, of following `policy`'s own exact plan (or its myopic choice)."""
    if depth == 0:
        return 0.0
    qv = policy.qvals(hist, 1 if greedy else depth); q = max(qv, key=qv.get)
    J = true.joint(hist); M = J.sum(); h0 = H(J, true.Z); v = 0.0
    for a in range(true.Q[q].shape[0]):
        Ja = J * true.Q[q][a]; ma = Ja.sum()
        if ma <= 1e-15:
            continue
        v += ma / M * ((h0 - H(Ja, true.Z)) + evaluate(policy, true, hist + ((q, a),), depth - 1, greedy))
    return v


def main(out):
    configs = [((0.45, 0.25, 0.30), 0.7), ((0.45, 0.25, 0.30), 0.3), ((0.25, 0.45, 0.30), 0.7), ((0.25, 0.45, 0.30), 0.3),
               ((0.30, 0.30, 0.40), 0.7), ((0.30, 0.30, 0.40), 0.3)]
    rows = []
    for p_loc, p_rec in configs:
        G, tr, Z, p, Q = build(p_loc, p_rec); ext = np.array(EXTREME)[tr]
        prior_train = p * (ext <= 1); prior_held = p * (ext >= 2); prior_fact = p.copy()
        P_tr, P_ho, P_fa = Planner(prior_train, Q, Z), Planner(prior_held, Q, Z), Planner(prior_fact, Q, Z)
        opt_tr = max(P_tr.qvals((), 3).values()); greedy_tr = evaluate(P_tr, P_tr, (), 3, greedy=True)
        q_opt = max(P_tr.qvals((), 3), key=P_tr.qvals((), 3).get); q_my = max(P_tr.qvals((), 1), key=P_tr.qvals((), 1).get)
        opt_ho = max(P_ho.qvals((), 3).values()); train_in_ho = evaluate(P_tr, P_ho, (), 3); fact_in_ho = evaluate(P_fa, P_ho, (), 3)
        rows.append({"p_loc": p_loc, "p_rec": p_rec, "train_opt": opt_tr, "train_greedy": greedy_tr, "greedy_share": greedy_tr / opt_tr,
                     "first_opt": q_opt, "first_myopic": q_my, "held_opt": opt_ho, "train_policy_in_held": train_in_ho,
                     "factorised_in_held": fact_in_ho, "loss_share": 1 - train_in_ho / opt_ho,
                     "recovered": (fact_in_ho - train_in_ho) / max(opt_ho - train_in_ho, 1e-12)})
        r = rows[-1]
        print(f"p_loc {p_loc} p_rec {p_rec}: greedy {r['greedy_share']:.1%} of optimal; first {q_opt} vs myopic {q_my}; "
              f"held-out: train policy loses {r['loss_share']:.1%}, factorised recovers {r['recovered']:.0%}", flush=True)
    g = np.mean([r["greedy_share"] for r in rows]); d = np.mean([r["first_opt"] != r["first_myopic"] for r in rows])
    lo = np.mean([r["loss_share"] for r in rows]); rc = np.mean([r["recovered"] for r in rows])
    res = {"P1_greedy_share": g, "P1_pass": bool(g <= 0.90), "P2_first_differs": d, "P2_pass": bool(d >= 0.25),
           "P3_loss": lo, "P3_pass": bool(lo >= 0.10), "P4_recovered": rc, "P4_pass": bool(rc >= 0.5), "rows": rows}
    json.dump(res, open(out, "w"), indent=1); print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
