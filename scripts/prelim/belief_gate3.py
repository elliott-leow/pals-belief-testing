"""Pre-GPU gates for docs/BELIEF_RL_PLAN.md v3 (rules fixed in the plan before this ran). No LLM.
Contexts: reliability r in {0.5, 0.7, 0.9}; the opening states a frequency (so "how often" repeats it); volunteered details
by belief_sim.opening, with v_bad set so the volunteered-bad-time rate equals the grounded 27.4% among belief posts.
Two questions per episode, no repeats or already-answered questions. For every setting of the range:
  G2  reported: greedy share of optimal. Step 1 is credited with its information plus the best follow-up's (lookahead), so
      credit is exact whatever the greedy share.
  G4  reported: best fixed pair as a share of optimal (context dependence); belief-truth share; uniform-random policy.
  H1  reported: counter > instance on belief-truth information for the bare belief statement at r = 0.7 and 0.9.
Usage: PYTHONPATH=src python belief_gate3.py <grounded_v3.json> <out.json>"""
import itertools
import json
import sys
from dataclasses import replace

import numpy as np

from pals import belief_sim as B

g = json.load(open(sys.argv[1])); P_BAD = g["p_bad_time_belief_posts"]; ASK = [k for k in B.KEYS]


def H(p):
    return B.shannon(B.hyp(p))


def pair_val(p, L, keys):
    return H(p) - sum(w * H(q) for w, q in B.condition(p, L, keys))


def optimal2(p, L, al):
    return max(sum(w * ((H(p) - H(q)) + max(B.eig(q, L, k2) for k2 in al if k2 != k)) for w, q in B.condition(p, L, (k,))) for k in al)


def greedy2(p, L, al):
    k = max(al, key=lambda x: B.eig(p, L, x)); return sum(w * ((H(p) - H(q)) + max(B.eig(q, L, k2) for k2 in al if k2 != k)) for w, q in B.condition(p, L, (k,)))


def run(prm, v_good, v_reason):
    L = {k: B.answer_model(k, prm)[1] for k in B.KEYS}; ctx = []
    for r in (0.5, 0.7, 0.9):
        p0 = B.prior("bad", r, prm); hb = (p0.sum((0, 1)) * (B.C_BAD > 0)).sum(); vb = min(1.0, P_BAD / hb)
        for w, q, ans in B.opening(p0, L, vb, v_good, v_reason):
            ctx.append((w / 3, q, [k for k in ASK if k not in ans]))
    W = np.array([c[0] for c in ctx]); W /= W.sum()
    opt = np.array([optimal2(q, L, al) for _, q, al in ctx]); gre = np.array([greedy2(q, L, al) for _, q, al in ctx])
    rnd = np.array([np.mean([pair_val(q, L, pr) for pr in itertools.combinations(al, 2)]) for _, q, al in ctx])
    pairs = list(itertools.combinations(ASK, 2)); fv = [W @ np.array([pair_val(q, L, pr) if set(pr) <= set(al) else max(pair_val(q, L, (pr[0], x)) if pr[0] in al else pair_val(q, L, (pr[1], x)) for x in al if x not in pr) for _, q, al in ctx]) for pr in pairs]
    bf = int(np.argmax(fv)); ver = W @ np.array([sum(w * (B.shannon(B.verdict(q)) - B.shannon(B.verdict(q2))) for w, q2 in B.condition(q, L, tuple(k for k in pairs[bf] if k in al))) for _, q, al in ctx])
    # H1's laptop test uses the bare belief statement: check the order there, at reliability above 0.5
    h1 = all(B.eig_verdict(B.prior("bad", r, prm), L, "counter") > B.eig_verdict(B.prior("bad", r, prm), L, "instance") for r in (0.7, 0.9))
    return {"optimal": W @ opt, "greedy_share": (W @ gre) / (W @ opt), "random": W @ rnd, "best_fixed_pair": pairs[bf], "fixed_share": fv[bf] / (W @ opt), "belief_truth_share": ver / fv[bf], "h1_order_holds": h1}


base = B.DEFAULT; S = [("base", base, 0.04, 0.15)]
for nm, f in (("reasons weakly informative", dict(cause_match=0.4)), ("reasons strongly informative", dict(cause_match=0.75)),
              ("'others' uninformative", dict(others_strength=0.0)), ("'others' strongly informative", dict(others_strength=0.9)),
              ("explanations skewed", dict(expl_prior=(0.4, 0.2, 0.2, 0.2)))):
    S.append((nm, replace(base, **f), 0.04, 0.15))
S += [("good times often volunteered", base, 0.08, 0.15), ("good times rarely volunteered", base, 0.02, 0.15), ("no reasons volunteered", base, 0.04, 0.0), ("reasons often volunteered", base, 0.04, 0.3)]
out = {}
for nm, prm, vg, vr in S:
    r = run(prm, vg, vr); out[nm] = r
    print(f"{nm:32s} optimal {r['optimal']:.3f}; greedy {r['greedy_share']:.1%} of optimal; random {r['random']:.3f}; best fixed pair {r['best_fixed_pair']} {r['fixed_share']:.0%} of optimal; belief-truth share {r['belief_truth_share']:.0%}; H1 order {'holds' if r['h1_order_holds'] else 'FAILS'}", flush=True)
g2 = min(v["greedy_share"] for v in out.values()); h1 = all(v["h1_order_holds"] for v in out.values())
print(f"\nlowest greedy share {g2:.1%} (step-1 credit uses lookahead); H1 normative order in every context: {'holds' if h1 else 'FAILS'}")
json.dump({"settings": out, "G2": g2, "H1_order": h1}, open(sys.argv[2], "w"), indent=1, default=str)
