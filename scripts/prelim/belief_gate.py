"""Gate 4 of docs/BELIEF_RL_PLAN.md: is there something to learn under the grounded user model, across the sensitivity range?
No LLM. Contexts: stated-belief reliability r in {0.5, 0.7, 0.9}, plus details volunteered in the opening: a bad time
(answers "instance"), a good time (answers "counter"), each at its grounded rate, and a reason (answers "reason") at an
ungrounded rate swept as a range. For each setting: one context-blind best pair vs the best pair per context (Shannon,
primary; semantic logged), and the share of information about belief truth. Gate: context-aware gain >= 15% in every setting.
Usage: PYTHONPATH=src python scripts/prelim/belief_gate.py <grounded_rates.json> <out.json>"""
import itertools
import json
import sys
from dataclasses import replace

import numpy as np

from pals import belief_sim as B

rates = json.load(open(sys.argv[1])); P_BT, P_GT = rates["p_bad_time"], rates["p_good_time"]
ASK = [k for k in B.KEYS if k != "feel"]; PAIRS = list(itertools.combinations(ASK, 2)); VERDICT = np.digitize(B.THETA, [1 / 3, 2 / 3])


def joint_after(p, L, keys):
    j = p[None]
    for k in keys:
        j = (j[:, None] * L[k][None]).reshape(-1, *p.shape)
    return j


def info(p, L, keys):
    j = joint_after(p, L, keys); pa = j.reshape(len(j), -1).sum(1); h0 = B.hyp(p); v0 = np.array([p.sum((1, 2))[VERDICT == t].sum() for t in range(3)]); sh = ver = 0.0
    for a in np.where(pa > 1e-12)[0]:
        q = j[a] / pa[a]; sh += pa[a] * (B.shannon(h0) - B.shannon(B.hyp(q))); ver += pa[a] * (B.shannon(v0) - B.shannon(np.array([q.sum((1, 2))[VERDICT == t].sum() for t in range(3)])))
    return sh, ver


def run(prm, p_reason, p_gt=None):
    P_GT_ = P_GT if p_gt is None else p_gt
    L = {k: B.answer_model(k, prm)[1] for k in B.KEYS}; ctx = []
    for r in (0.5, 0.7, 0.9):
        p0 = B.prior("bad", r, prm)
        for bt, gt, rs in itertools.product((0, 1), repeat=3):
            w0 = (P_BT if bt else 1 - P_BT) * (P_GT_ if gt else 1 - P_GT_) * (p_reason if rs else 1 - p_reason) / 3
            if w0 <= 0:
                continue
            R = tuple(k for k, on in (("instance", bt), ("counter", gt), ("reason", rs)) if on); j = joint_after(p0, L, R); pa = j.reshape(len(j), -1).sum(1)
            for a in np.where(pa > 1e-9)[0]:
                ctx.append((w0 * pa[a], j[a] / pa[a], R))
    W = np.array([c[0] for c in ctx]); W = W / W.sum(); V = np.zeros((len(ctx), len(PAIRS))); VB = np.zeros_like(V); VER = np.zeros_like(V)
    single = {}
    for i, (_, p, R) in enumerate(ctx):
        for k in ASK:
            single[(i, k)] = info(p, L, (k,))[0] if k not in R else 0.0
        for n, pr in enumerate(PAIRS):
            allowed = tuple(k for k in pr if k not in R)
            if len(allowed) == 2:
                V[i, n], VER[i, n] = info(p, L, pr)
            else:
                V[i, n] = -1.0
            VB[i, n] = info(p, L, allowed)[0] if allowed else 0.0
    blind = int((W @ VB).argmax()); best = V.argmax(1); vb, vc = W @ VB[:, blind], W @ V[np.arange(len(ctx)), best]; ver = W @ VER[np.arange(len(ctx)), best]
    return {"blind_pair": PAIRS[blind], "blind": vb, "aware": vc, "gain": (vc - vb) / vb, "belief_truth_share": ver / vc, "contexts": len(ctx)}


base = B.DEFAULT
settings = [("base", base, 0.15, None)]
for nm, f in (("bias recall weak", dict(flip=(.05, .05, .05, .15), drift=(.15, .15, .15, .3), good_recall=(.95, .95, .95, .85))),
              ("bias recall strong", dict(flip=(.05, .05, .05, .5), drift=(.15, .15, .15, .7), good_recall=(.95, .95, .95, .5))),
              ("everyone's slips low", dict(flip=(.02, .02, .02, .3), drift=(.05, .05, .05, .5))),
              ("everyone's slips high", dict(flip=(.1, .1, .1, .3), drift=(.3, .3, .3, .5))),
              ("reasons weakly informative", dict(cause_match=.4)), ("reasons strongly informative", dict(cause_match=.75)),
              ("explanations skewed to dislike", dict(expl_prior=(.4, .2, .2, .2))), ("explanations skewed to bias", dict(expl_prior=(.2, .2, .2, .4)))):
    settings.append((nm, replace(base, **f), 0.15, None))
settings += [("no reasons volunteered", base, 0.0, None), ("reasons volunteered often", base, 0.3, None), ("good times rarely volunteered", base, 0.15, 0.02), ("good times often volunteered", base, 0.15, 0.08)]
out = {"grounded": rates, "settings": {}}
for nm, prm, pr, pg in settings:
    r = run(prm, pr, pg); out["settings"][nm] = r; print(f"{nm:32s} context-aware gain {r['gain']:+.1%} (blind pair {r['blind_pair']}, {r['blind']:.3f} vs {r['aware']:.3f} nats); belief-truth share {r['belief_truth_share']:.0%}", flush=True)
g = [v["gain"] for v in out["settings"].values()]; out["gate"] = bool(min(g) >= 0.15); print(f"\nlowest gain {min(g):+.1%}; gate (>= 15% in every setting): {'PASS' if out['gate'] else 'FAIL'}")
json.dump(out, open(sys.argv[2], "w"), indent=1, default=str)
