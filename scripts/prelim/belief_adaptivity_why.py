"""Why does adapting the next question to the last answer gain so little? Tests the hypotheses directly. No LLM.
  1. Independence: does a "how often" answer change beliefs about "why" at all? Is information additive?
  2. Episode length: adaptive vs best fixed set for 2 and 3 questions.
  3. Coupling: a prior where "I notice the bad times more" goes with a lower true rate.
  4. Targeted questions: add "Did they apologise or explain afterwards?", whose value depends on which explanations remain.
Usage: PYTHONPATH=src python belief_adaptivity_why.py"""
import itertools

import numpy as np

from pals import belief_sim as B

E = len(B.EXPL)
L0 = {k: B.answer_model(k)[1] for k in B.KEYS}
APOL = np.array([0.1, 0.7, 0.6, 0.4])                       # P("yes, they apologised or explained" | explanation)
L_ap = np.stack([np.broadcast_to(APOL[None, :, None], (len(B.THETA), E, len(B.SEQ))), np.broadcast_to(1 - APOL[None, :, None], (len(B.THETA), E, len(B.SEQ)))]).copy()


def prior(coupled):
    p = sum(B.prior("bad", r) for r in (0.5, 0.7, 0.9)) / 3
    if coupled:                                              # bias explanation twice as likely when the true rate is low, half as likely when high
        w = np.where(B.THETA < 0.4, 2.0, np.where(B.THETA > 0.6, 0.5, 1.0)); f = np.ones((len(B.THETA), E)); f[:, B.BIAS] = w; p = p * f[:, :, None]; p = p / p.sum()
    return p


def cond(p, L, keys):
    j = p[None]
    for k in keys:
        j = (j[:, None] * L[k][None]).reshape(-1, *p.shape)
    pa = j.reshape(len(j), -1).sum(1); return [(pa[a], j[a] / pa[a]) for a in np.where(pa > 1e-12)[0]]


H = lambda p: B.shannon(B.hyp(p)); He = lambda p: B.shannon(p.sum((0, 2))); Hr = lambda p: B.shannon(np.array([p.sum((1, 2))[B.RATE_BIN == b].sum() for b in range(5)]))
info = lambda p, L, keys: (lambda h0: sum(w * (h0 - H(q)) for w, q in cond(p, L, keys)))(H(p))


def opt(p, L, allowed, depth):
    if depth == 0:
        return 0.0
    best = 0.0
    for k in allowed:
        h0 = H(p); v = sum(w * ((h0 - H(q)) + opt(q, L, [x for x in allowed if x != k], depth - 1)) for w, q in cond(p, L, (k,))); best = max(best, v)
    return best


def report(name, coupled, extra):
    L = dict(L0); allowed = [k for k in B.KEYS if k not in ("feel", "open", "rate")]   # openings state a frequency, so "how often" adds nothing
    if extra:
        L["apol"] = L_ap; allowed = allowed + ["apol"]
    p = prior(coupled)
    out = [f"{name}:"]
    for d in (2, 3):
        fixed = max(info(p, L, s) for s in itertools.combinations(allowed, d)); ad = opt(p, L, allowed, d); out.append(f"{d} questions: adaptive {ad:.3f}, best fixed {fixed:.3f}, adapting adds {(ad - fixed) / fixed:+.1%}")
    print("  " + "; ".join(out), flush=True)
    return L, p, allowed


print("1. Independence (base model): how a 'last five times' answer moves beliefs")
p = prior(False); print(f"   before: uncertainty about why {He(p):.3f} nats, about how often {Hr(p):.3f}")
for w, q in cond(p, L0, ("last5",)):
    print(f"   answer prob {w:.2f}: why {He(q):.3f}, how often {Hr(q):.3f}")
a, b, ab = info(p, L0, ("last5",)), info(p, L0, ("instance",)), info(p, L0, ("last5", "instance")); print(f"   additivity: last5 {a:.3f} + instance {b:.3f} = {a + b:.3f}; asked together {ab:.3f}")
print("\n2-4. Adapting vs best fixed set")
report("base (independent parts, broad questions)", False, False)
report("coupled prior", False, False) if False else report("coupled prior (bias goes with low true rate)", True, False)
report("base + targeted question (apologised?)", False, True)
report("coupled + targeted", True, True)
