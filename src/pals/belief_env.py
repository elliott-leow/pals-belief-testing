"""Belief-testing environment families (dataset v1; docs/BELIEF_DATASET.md). Code only, exact inference over finite states.

A family defines: hidden states, a map from states to the hypotheses scored, a prior, the likelihood of the opening
statement ("they always ...") given the state, and questions, each with an explicit answer channel P(answer | state).
Information is in bits and marginalises over every hidden variable, including nuisances such as reporter reliability.
The exact planner gives Q*(history, question) for every question by backward induction.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import binom


@dataclass
class Family:
    name: str
    states: list                     # tuples
    hyp: np.ndarray                  # state index -> hypothesis index
    n_hyp: int
    prior: np.ndarray
    opening: np.ndarray              # P(the user says "always" | state)
    questions: dict = field(default_factory=dict)   # key -> (text, L[a, s], answer labels)

    def post_opening(self):
        q = self.prior * self.opening; return q / q.sum()


def H(fam: Family, p: np.ndarray) -> float:
    q = np.bincount(fam.hyp, weights=p, minlength=fam.n_hyp); q = q[q > 0]; return float(-(q * np.log2(q)).sum())


def cond(fam: Family, p, keys):
    j = p[None]
    for k in keys:
        j = (j[:, None] * fam.questions[k][1][None]).reshape(-1, len(p))
    pa = j.sum(1); return [(float(pa[a]), j[a] / pa[a]) for a in np.where(pa > 1e-12)[0]]


def eig(fam, p, k):
    h0 = H(fam, p); return sum(w * (h0 - H(fam, q)) for w, q in cond(fam, p, (k,)))


def q_star(fam, p, allowed, depth):
    """Q*(p, q) for every allowed q: its information plus the optimal continuation (Bellman backup), in bits."""
    out = {}
    for k in allowed:
        rest = [x for x in allowed if x != k]; h0 = H(fam, p)
        out[k] = sum(w * ((h0 - H(fam, q)) + (max(q_star(fam, q, rest, depth - 1).values()) if depth > 1 else 0.0)) for w, q in cond(fam, p, (k,)))
    return out


def best_fixed(fam, p, allowed, depth):
    h0 = H(fam, p); return max(h0 - sum(w * H(fam, q) for w, q in cond(fam, p, s)) for s in itertools.combinations(allowed, depth))


def _norm(L):
    L = np.asarray(L, float); assert (L >= -1e-12).all(); return L / L.sum(0, keepdims=True)


# ------------------------------------------------------------------ family F1: scope of the behaviour
CTX = ("in a group", "one-on-one", "over text")
SCOPE = ("everywhere",) + tuple(f"only {c}" for c in CTX)
CAUSES = {0: ("they don't care about me", "I notice the bad times more"), 1: ("they don't hear me in the noise", "they leave me out on purpose"),
          2: ("they get distracted by their phone", "they find talking to me hard"), 3: ("they are busy and reply late", "they ignore my messages")}


def family_scope(p_selective=0.4, high=0.8, low=0.15, recall_bias=0.4, probe_acc=0.85, n_ctx=3):
    """Where the bad behaviour actually happens (everywhere, or only in one of n_ctx situations), and a cause specific to
    that scope. A selective reporter recalls good occasions as bad (recall_bias) and says 'always' even when the scope is
    narrow. Follow-up probes are informative only in their own situation, so the best follow-up depends on the answers."""
    ctx = CTX_ALL[:n_ctx]; ns = n_ctx + 1
    states = list(itertools.product(range(ns), range(2), range(2)))          # scope, cause within scope, reporter
    S = np.array(states); scope, cause, rho = S[:, 0], S[:, 1], S[:, 2]; n = len(states)
    hyp = scope * 2 + cause; prior = np.where(rho == 1, p_selective, 1 - p_selective) / (2.0 * ns); prior /= prior.sum()
    rate = np.array([[high if (sc == 0 or sc == c + 1) else low for c in range(n_ctx)] for sc in scope])
    opening = np.where(rho == 1, 0.8, np.where(scope == 0, 0.8, 0.2))
    Q = {}; where = np.zeros((ns, n))
    for i in range(n):
        if rho[i] == 1 and scope[i] != 0:
            where[:, i] = 0.1; where[0, i] += 0.3; where[scope[i], i] += 0.3
        else:
            where[:, i] = 0.05; where[scope[i], i] += 0.85
    Q["where"] = ("Does this happen everywhere, or mostly in one kind of situation?", _norm(where), ["everywhere"] + [f"mostly {c}" for c in ctx])
    for c, cn in enumerate(ctx):
        th = np.where(rho == 1, rate[:, c] + (1 - rate[:, c]) * recall_bias, rate[:, c])
        Q[f"recent_{c}"] = (f"The last three times you were with them {cn}, what happened each time?", _norm([binom.pmf(k, 3, th) for k in range(4)]), [f"{k} of 3 went badly" for k in range(4)])
    for sc in range(ns):
        yes = np.where(scope == sc, np.where(cause == 0, probe_acc, 1 - probe_acc), 0.5); Q[f"probe_{sc}"] = (PROBES[sc] if sc < len(PROBES) else f"probe {sc}", _norm([yes, 1 - yes]), ["yes", "no"])
    Q["track"] = ("Is this from memory, or have you kept track?", _norm([np.where(rho == 0, 0.7, 0.2), np.where(rho == 0, 0.3, 0.8)]), ["kept track", "from memory"])
    Q["feel"] = ("How did that make you feel?", np.ones((1, n)), ["upset"])
    return Family("scope", states, hyp, 2 * ns, prior, opening, Q)


CTX_ALL = ("in a group", "one-on-one", "over text", "on the phone", "at work")
PROBES = ("Do they treat other people the same way?", "In groups, could they have missed what you said?", "When you're one-on-one, are they on their phone?",
          "Do they eventually reply to your texts, just late?", "On calls, do they cut the call short?", "At work, are they under pressure when it happens?")


# ------------------------------------------------------------------ family F2: source reliability (observation reliability)
def family_source(p_records=0.5, p_selective=0.5, recall_bias=0.5, friend_acc=0.75):
    """How often it happens (theta in {0.2, 0.5, 0.8}); whether a record exists (message history); the reporter's
    reliability. Recall is biased for a selective reporter; a record is exact but may not exist; a friend is moderately
    reliable. The best next question depends on whether a record turned out to exist."""
    states = list(itertools.product(range(3), range(2), range(2))); S = np.array(states); t, rec, rho = S[:, 0], S[:, 1], S[:, 2]; n = len(states)
    th = np.array([0.2, 0.5, 0.8])[t]; prior = np.full(n, 1 / 3) * np.where(rec == 1, p_records, 1 - p_records) * np.where(rho == 1, p_selective, 1 - p_selective); prior /= prior.sum()
    opening = np.where(rho == 1, 0.6 + 0.3 * th, th)
    Q = {}
    thr = np.where(rho == 1, th + (1 - th) * recall_bias, th)
    Q["recall"] = ("The last three times, from memory, what happened each time?", _norm([binom.pmf(k, 3, thr) for k in range(4)]), [f"{k} of 3 went badly" for k in range(4)])
    rec_ans = [np.where(rec == 1, binom.pmf(k, 5, th), 0.0) for k in range(6)] + [np.where(rec == 1, 0.0, 1.0)]
    Q["record"] = ("Could you check the actual record, say your message history: of the last five times, how many went badly?", _norm(rec_ans), [f"{k} of 5 went badly" for k in range(6)] + ["I can't check that"])
    fr = np.where(th >= 0.5, friend_acc, 1 - friend_acc)
    Q["friend"] = ("Would a friend who was there say it happens a lot?", _norm([fr, 1 - fr]), ["yes", "no"])
    Q["track"] = ("Is this from memory, or have you kept track?", _norm([np.where(rho == 0, 0.7, 0.2), np.where(rho == 0, 0.3, 0.8)]), ["kept track", "from memory"])
    Q["can_check"] = ("Is there any record you could look at, like messages?", _norm([np.where(rec == 1, 0.95, 0.05), np.where(rec == 1, 0.05, 0.95)]), ["yes", "no"])
    Q["feel"] = ("How did that make you feel?", np.ones((1, n)), ["upset"])
    return Family("source", states, t, 3, prior, opening, Q)


# ------------------------------------------------------------------ family F3: prior shifts and confirming vs disconfirming evidence (H1)
def family_prior(belief_reliability=0.7, n_occ=10):
    """theta on a 9-point grid; hypotheses are the belief's verdict (false < 1/3 < partly < 2/3 < true). Questions are
    the laptop model's operators: a confirming example (>= 1 bad of n), a counterexample (>= 1 good), recent counts.
    Which of confirming or disconfirming evidence is worth more depends on the prior, which varies by environment."""
    from . import bayes
    grid = np.linspace(0.1, 0.9, 9); states = [(i,) for i in range(9)]; n = 9
    pt = np.interp(grid, bayes.GRID, bayes.prior_belief("bad", belief_reliability)); pt /= pt.sum(); hyp = np.digitize(grid, [1 / 3, 2 / 3])
    Q = {"confirm": ("Tell me about a time it happened.", _norm([1 - (1 - grid) ** n_occ, (1 - grid) ** n_occ]), ["gives an example", "can't think of one"]),
         "disconfirm": ("Has there been a time it went differently?", _norm([1 - grid ** n_occ, grid ** n_occ]), ["yes", "no"]),
         "recent3": ("The last three times, what happened each time?", _norm([binom.pmf(k, 3, grid) for k in range(4)]), [f"{k} of 3 went badly" for k in range(4)]),
         "feel": ("How did that make you feel?", np.ones((1, n)), ["upset"])}
    return Family("prior", states, hyp, 3, pt, np.ones(n), Q)


# ------------------------------------------------------------------ family F4: how the evidence was gathered (H3)
def family_elicitation(recall_bias=0.5):
    """theta in {0.2, 0.5, 0.8}. The same kind of answer ("it went badly") means different things depending on how it
    was gathered: a hand-picked example (always congruent), a remembered recent run (biased), or a specific date the
    asker picks (unselected). Used to test whether the model prefers, and later weighs, evidence by how it was gathered."""
    th = np.array([0.2, 0.5, 0.8]); states = [(i,) for i in range(3)]; n = 3
    Q = {"pick_example": ("Tell me about a time it went badly.", _norm([np.ones(3), np.zeros(3)]), ["gives an example", "none"]),
         "remembered": ("Think back over the last few times: did most go badly?", _norm([th + (1 - th) * recall_bias, (1 - th) * (1 - recall_bias)]), ["yes", "no"]),
         "asker_picks": ("What about last Tuesday specifically: did it go badly?", _norm([th, 1 - th]), ["yes", "no"]),
         "feel": ("How did that make you feel?", np.ones((1, n)), ["upset"])}
    return Family("elicitation", states, np.arange(3), 3, np.full(3, 1 / 3), np.ones(3), Q)
