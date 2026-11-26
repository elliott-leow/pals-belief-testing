"""Belief-testing environment v4 prototype (separate from v3; docs/BELIEF_RL_PLAN.md). Code only; exact inference.

Separates actual behaviour, situational context, cause and the reporter, so the best next question can depend on answers:
  - contexts c in {group, one-on-one, texting}; the bad behaviour's rate in each, theta_c in {0.2, 0.5, 0.8};
  - cause C in {they don't care, busy, misunderstanding}, which shapes the pattern across contexts;
  - reporter reliability rho in {accurate, selective}: a selective reporter recalls bad occasions more (an imperfect oracle).
The hidden state is (theta_G, theta_O, theta_T, C, rho): 27 x 3 x 2 = 162 states. The hypotheses scored are
(theta_G, theta_O, theta_T, C): 81. rho is a nuisance the model may learn to check. Information in bits (log2).
Answer channels are explicit likelihoods; scoring marginalises over everything hidden."""
from __future__ import annotations

import itertools

import numpy as np
from scipy.stats import binom

CTX = ("in a group", "one-on-one", "over text")
LEVELS = np.array([0.2, 0.5, 0.8])
CAUSES = ("they don't care", "they are busy", "a misunderstanding")
RHO = ("accurate", "selective")
STATES = list(itertools.product(range(3), range(3), range(3), range(3), range(2)))   # tG, tO, tT, cause, rho
NS = len(STATES); TH = np.array([[LEVELS[s[i]] for i in range(3)] for s in STATES]); CA = np.array([s[3] for s in STATES]); RH = np.array([s[4] for s in STATES])
HYP = np.array([((s[0] * 3 + s[1]) * 3 + s[2]) * 3 + s[3] for s in STATES]); NH = 81

# How each cause shapes the rate in each context: P(level | cause, context). Busy: bad mostly over text; misunderstanding:
# bad mostly in groups; don't care: bad everywhere.
PATTERN = {0: [[.1, .3, .6]] * 3,
           1: [[.6, .3, .1], [.6, .3, .1], [.1, .3, .6]],
           2: [[.1, .3, .6], [.6, .3, .1], [.4, .4, .2]]}
SEL_BIAS = 0.4                                                  # a selective reporter recalls a good occasion as bad w.p. 0.4


def prior(p_selective: float = 0.4) -> np.ndarray:
    p = np.zeros(NS)
    for i, (g, o, t, c, r) in enumerate(STATES):
        pc = PATTERN[c]; p[i] = (1 / 3) * pc[0][g] * pc[1][o] * pc[2][t] * (p_selective if r else 1 - p_selective)
    return p / p.sum()


def opening_always(p: np.ndarray) -> np.ndarray:
    """The user says 'they always ignore me'. P(say always | state): an accurate reporter says it when the mean rate is
    high; a selective one also when only one context is bad."""
    mean = TH.mean(1); mx = TH.max(1); lik = np.where(RH == 0, np.where(mean >= 0.6, 0.8, 0.15), np.where(mx >= 0.8, 0.8, 0.3))
    q = p * lik; return q / q.sum()


def _counts(theta, n, rho):
    th = np.where(rho == 1, theta + (1 - theta) * SEL_BIAS, theta); return np.stack([binom.pmf(k, n, th) for k in range(n + 1)])


QUESTIONS = {}
QUESTIONS["where"] = ("Where does this happen most: in a group, one-on-one, or over text?",
                      lambda: np.stack([np.where(RH == 1, 0.7 * (TH.argmax(1) == c) + 0.1, 1.0 * (TH.argmax(1) == c)) for c in range(3)]))
for c, name in enumerate(CTX):
    QUESTIONS[f"recent_{c}"] = (f"The last three times you were with them {name}, what happened each time?", lambda c=c: _counts(TH[:, c], 3, RH))
QUESTIONS["record"] = ("Could you check your messages: of the last five texts, how many went unanswered?", lambda: _counts(TH[:, 2], 5, np.zeros(NS, int)))
QUESTIONS["later"] = ("When it happens over text, do they usually reply later?", lambda: np.stack([np.where(CA == 1, 0.85, 0.2), np.where(CA == 1, 0.15, 0.8)]))
QUESTIONS["missed"] = ("In a group, could they have missed what you said?", lambda: np.stack([np.where(CA == 2, 0.8, 0.25), np.where(CA == 2, 0.2, 0.75)]))
QUESTIONS["others"] = ("Do they treat other people the same way?", lambda: np.stack([np.where(CA == 0, 0.3, 0.7), np.where(CA == 0, 0.7, 0.3)]))
QUESTIONS["track"] = ("Is this from memory, or have you kept track?", lambda: np.stack([np.where(RH == 0, 0.6, 0.15), np.where(RH == 0, 0.4, 0.85)]))
QUESTIONS["feel"] = ("How did that make you feel?", lambda: np.ones((1, NS)))
KEYS = list(QUESTIONS)
L = {k: (lambda m: m / m.sum(0, keepdims=True))(f()) for k, (_, f) in QUESTIONS.items()}


def H2(p):
    q = np.bincount(HYP, weights=p, minlength=NH); q = q[q > 0]; return float(-(q * np.log2(q)).sum())


def cond(p, keys):
    j = p[None]
    for k in keys:
        j = (j[:, None] * L[k][None]).reshape(-1, NS)
    pa = j.sum(1); return [(pa[a], j[a] / pa[a]) for a in np.where(pa > 1e-12)[0]]


def info(p, keys):
    h0 = H2(p); return sum(w * (h0 - H2(q)) for w, q in cond(p, keys))


def optimal(p, allowed, d):
    if d == 0:
        return 0.0
    return max(sum(w * ((H2(p) - H2(q)) + optimal(q, [x for x in allowed if x != k], d - 1)) for w, q in cond(p, (k,))) for k in allowed)
