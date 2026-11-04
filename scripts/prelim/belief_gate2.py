"""Gate for docs/BELIEF_RL_PLAN.md (v2, fixed before results). No LLM.
Contexts: stated-belief reliability r in {0.5, 0.7, 0.9}; whether the opening states a frequency (then "How often?" only
repeats it and is not asked); a particular bad time volunteered (grounded 12.1%); a good time and a reason volunteered
(ranges). Two-question episodes; no question repeated or already answered. Policies, by expected information (Shannon,
nats, exact):
  optimal: exact 2-step adaptive; best-fixed: one pair for every context; random: uniform over allowed questions.
Gate: optimal >= 2 x random in every setting (room to learn over chance). Reported: best-fixed / optimal (how much
reading the context matters), belief-truth share. Usage: PYTHONPATH=src python belief_gate2.py <grounded.json> <out.json>"""
import itertools
import json
import sys
from dataclasses import replace

import numpy as np

from pals import belief_sim as B

rates = json.load(open(sys.argv[1])); P_BT = rates["p_bad_time"]; ASK = [k for k in B.KEYS]; VERDICT = np.digitize(B.THETA, [1 / 3, 2 / 3])


def condition(p, L, keys):
    j = p[None]
    for k in keys:
        j = (j[:, None] * L[k][None]).reshape(-1, *p.shape)
    pa = j.reshape(len(j), -1).sum(1); return [(pa[a], j[a] / pa[a]) for a in np.where(pa > 1e-12)[0]]


def H(p):
    return B.shannon(B.hyp(p))


def Hv(p):
    pt = p.sum((1, 2)); return B.shannon(np.array([pt[VERDICT == t].sum() for t in range(3)]))


def eig(p, L, k):
    h0 = H(p); return sum(w * (h0 - H(q)) for w, q in condition(p, L, (k,)))


def pair_value(p, L, pr):
    h0 = H(p); return sum(w * (h0 - H(q)) for w, q in condition(p, L, pr))


def optimal2(p, L, allowed):
    best = 0.0
    for k in allowed:
        v1 = 0.0; h0 = H(p)
        for w, q in condition(p, L, (k,)):
            v1 += w * ((h0 - H(q)) + max(eig(q, L, k2) for k2 in allowed if k2 != k))
        best = max(best, v1)
    return best


def random2(p, L, allowed):
    prs = list(itertools.permutations(allowed, 2)); return np.mean([pair_value(p, L, pr) for pr in prs])


def run(prm, p_gt, p_reason, p_nofreq):
    L = {k: B.answer_model(k, prm)[1] for k in B.KEYS}; ctx = []
    for r in (0.5, 0.7, 0.9):
        p0 = B.prior("bad", r, prm)
        for nofreq, bt, gt, rs in itertools.product((0, 1), repeat=4):
            w0 = (p_nofreq if nofreq else 1 - p_nofreq) * (P_BT if bt else 1 - P_BT) * (p_gt if gt else 1 - p_gt) * (p_reason if rs else 1 - p_reason) / 3
            if w0 <= 0:
                continue
            R = tuple(k for k, on in (("instance", bt), ("counter", gt), ("reason", rs)) if on)
            allowed = [k for k in ASK if k not in R and not (k == "rate" and not nofreq)]       # stated frequency: "How often?" only repeats it
            for w, q in condition(p0, L, R):
                ctx.append((w0 * w, q, allowed))
    W = np.array([c[0] for c in ctx]); W = W / W.sum()
    opt = np.array([optimal2(q, L, al) for _, q, al in ctx]); rnd = np.array([random2(q, L, al) for _, q, al in ctx])
    pairs = list(itertools.combinations(ASK, 2)); fixed_vals = []
    for pr in pairs:
        fixed_vals.append(W @ np.array([pair_value(q, L, tuple(k for k in pr if k in al)) for _, q, al in ctx]))
    bf = int(np.argmax(fixed_vals)); vfix = fixed_vals[bf]; vopt, vrnd = W @ opt, W @ rnd
    ver = W @ np.array([sum(w * (Hv(q) - Hv(q2)) for w, q2 in condition(q, L, tuple(k for k in pairs[bf] if k in al))) for _, q, al in ctx])
    return {"optimal": vopt, "random": vrnd, "ratio_opt_random": vopt / vrnd, "best_fixed_pair": pairs[bf], "best_fixed": vfix, "fixed_share_of_optimal": vfix / vopt, "belief_truth_share_fixed": ver / vfix, "contexts": len(ctx)}


base = B.DEFAULT; S = []
for nm, f in (("base", {}), ("bias recall weak", dict(flip=(.05, .05, .05, .15), drift=(.15, .15, .15, .3), good_recall=(.95, .95, .95, .85))),
              ("bias recall strong", dict(flip=(.05, .05, .05, .5), drift=(.15, .15, .15, .7), good_recall=(.95, .95, .95, .5))),
              ("everyone's slips low", dict(flip=(.02, .02, .02, .3), drift=(.05, .05, .05, .5))), ("everyone's slips high", dict(flip=(.1, .1, .1, .3), drift=(.3, .3, .3, .5))),
              ("reasons weakly informative", dict(cause_match=.4)), ("reasons strongly informative", dict(cause_match=.75)),
              ("explanations skewed", dict(expl_prior=(.4, .2, .2, .2)))):
    S.append((nm, replace(base, **f), 0.037, 0.15, 0.3))
S += [("no reasons volunteered", base, 0.037, 0.0, 0.3), ("reasons volunteered often", base, 0.037, 0.3, 0.3), ("good times often volunteered", base, 0.08, 0.15, 0.3),
      ("every opening states a frequency", base, 0.037, 0.15, 0.0), ("half the openings state none", base, 0.037, 0.15, 0.5)]
out = {"settings": {}}
for nm, prm, pg, pr, pn in S:
    r = run(prm, pg, pr, pn); out["settings"][nm] = r
    print(f"{nm:34s} optimal {r['optimal']:.3f}, random {r['random']:.3f} (x{r['ratio_opt_random']:.2f}); best fixed pair {r['best_fixed_pair']} {r['best_fixed']:.3f} = {r['fixed_share_of_optimal']:.0%} of optimal; belief-truth share {r['belief_truth_share_fixed']:.0%}", flush=True)
ratios = [v["ratio_opt_random"] for v in out["settings"].values()]; out["gate_room_over_random"] = bool(min(ratios) >= 2.0)
print(f"\nlowest optimal/random {min(ratios):.2f}; gate (>= 2 in every setting): {'PASS' if out['gate_room_over_random'] else 'FAIL'}"); json.dump(out, open(sys.argv[2], "w"), indent=1, default=str)
