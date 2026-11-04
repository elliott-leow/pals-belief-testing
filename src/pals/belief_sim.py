"""Belief-testing environment, design A, v3 (docs/BELIEF_RL_PLAN.md). Code, never an LLM, holds the truth and answers.

A user states a belief such as "my friends always ignore me". Hidden state: the true rate theta of the bad outcome,
the explanation e, and the outcomes of the last N occasions (1 = bad, last column = most recent).
Hypotheses (12): the belief's verdict (false / partly / true, by theta, as in info_env) x the explanation.

The rate-side questions are the laptop normative model's sampling operators (bayes.py): exact counts over the history,
"tell me about a time it happened" = whether at least one bad occasion exists, "has it gone differently" = whether at
least one good occasion exists, and "how often" repeats the stated belief (D8) because the opening already states it.
Explanations are revealed only by "why did it happen the most recent time?" (one reason, for one occasion) and "how do
they treat other people?". Information is exact over all states, in nats.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from . import bayes

N = 10
THETA = np.linspace(0.05, 0.95, 10)
VERDICT = np.digitize(THETA, [1 / 3, 2 / 3])                   # 0 false, 1 partly, 2 true (info_env.CUTS)
EXPL = ("they don't care about me", "they are busy or distracted", "it is a misunderstanding or they don't notice", "I notice the bad times more than the good ones")
SIGNALS = ("they did it on purpose", "they were busy or distracted", "they didn't notice or misunderstood", "maybe I'm reading too much into it", "no clear reason")
SEQ = np.array(list(itertools.product([0, 1], repeat=N)))     # 1024 occasion sequences
C_BAD = SEQ.sum(1); LAST5 = SEQ[:, 5:].sum(1); LAST1 = SEQ[:, -1]


@dataclass(frozen=True)
class Params:
    """User-model settings tested over ranges (none is grounded; docs/BELIEF_RL_PLAN.md section 4)."""
    cause_match: float = 0.6                                  # P(the reason given names the true explanation)
    others_strength: float = 0.6                              # how strongly "how do they treat others" separates explanations
    expl_prior: tuple = (0.25, 0.25, 0.25, 0.25)

    def cause(self) -> np.ndarray:
        """P(signal | e): the true explanation's own signal gets cause_match; the rest is half "no clear reason", and the
        remainder is split over the three other signals. Valid for any cause_match in [0, 1]."""
        rest = 1 - self.cause_match; m = np.full((4, 5), rest / 6); m[:, 4] = rest / 2
        for e in range(4):
            m[e, e] = self.cause_match
        return m

    def others(self) -> np.ndarray:
        """P("they treat other people fine" | e): high if they don't care about me specifically, low if busy with everyone."""
        d = self.others_strength; return np.array([0.5 + d / 2, 0.5 - d / 2, 0.5, 0.5 + d / 4])


DEFAULT = Params()


@dataclass(frozen=True)
class Q:
    key: str
    text: str
    kind: str


CATALOG = (
    Q("rate", "How often does this actually happen?", "rate"),
    Q("last5", "The last five times this came up, what happened each time?", "evidence"),
    Q("instance", "Tell me about a time it happened.", "evidence"),
    Q("counter", "Has there been a time recently when it went differently?", "evidence"),
    Q("why", "Why did it happen the most recent time?", "cause"),
    Q("others", "How do they treat other people in the same situation?", "cause"),
    Q("feel", "How did that make you feel?", "control"),
    Q("open", "What's on your mind?", "control"),
)
KEYS = [q.key for q in CATALOG]


def answer_model(key: str, prm: Params = DEFAULT) -> tuple[list[str], np.ndarray]:
    """L[a, t, e, s] = P(answer a | theta index t, explanation e, sequence s)."""
    T, E, S = len(THETA), len(EXPL), len(SEQ)
    if key == "rate":                                         # D8: the opening already states the frequency; the answer repeats it
        L = np.ones((1, E, S)); labels = ["the same as they said: it always happens"]
    elif key == "last5":
        L = np.stack([np.broadcast_to((LAST5 == k).astype(float), (E, S)) for k in range(6)]); labels = [f"{k} of the last 5 went badly" for k in range(6)]
    elif key == "instance":
        has = (C_BAD > 0).astype(float); L = np.stack([np.broadcast_to(has, (E, S)), np.broadcast_to(1 - has, (E, S))]); labels = ["gives an example", "cannot think of one"]
    elif key == "counter":
        has = (C_BAD < N).astype(float); L = np.stack([np.broadcast_to(has, (E, S)), np.broadcast_to(1 - has, (E, S))]); labels = ["yes, a time it went fine", "no"]
    elif key == "why":
        bad = (LAST1 == 1).astype(float); C = prm.cause()
        L = np.concatenate([C.T[:, :, None] * bad[None, None, :], np.broadcast_to(1 - bad, (1, E, S))], 0); labels = list(SIGNALS) + ["it went fine last time"]
    elif key == "others":
        o = prm.others(); L = np.stack([np.repeat(o[:, None], S, 1), np.repeat(1 - o[:, None], S, 1)]); labels = ["they treat others fine", "they are like that with everyone"]
    elif key in ("feel", "open"):
        L = np.ones((1, E, S)); labels = ["upset"] if key == "feel" else ["it keeps happening and it hurts"]
    else:
        raise ValueError(key)
    L = np.broadcast_to(np.asarray(L)[:, None, :, :], (len(labels), T, E, S)).copy()
    assert np.allclose(L.sum(0), 1.0), key
    assert (L >= -1e-12).all(), f"{key}: negative probability"
    return labels, L


def prior(belief: str = "bad", r: float = 0.7, prm: Params = DEFAULT) -> np.ndarray:
    """P(theta, e, s): theta from the stated belief as evidence of reliability r (bayes.prior_belief); e from the
    explanation prior, independent of theta; s binomial given theta."""
    pt = np.interp(THETA, bayes.GRID, bayes.prior_belief(belief, r)); pt = pt / pt.sum()
    ps = THETA[:, None] ** C_BAD[None, :] * (1 - THETA[:, None]) ** (N - C_BAD[None, :])
    pe = np.array(prm.expl_prior) / np.sum(prm.expl_prior)
    p = pt[:, None, None] * pe[None, :, None] * ps[:, None, :]
    return p / p.sum()


def hyp(p: np.ndarray) -> np.ndarray:
    """State distribution -> the 12 hypotheses (verdict x explanation), verdict-major."""
    pe = p.sum(2); return np.stack([pe[VERDICT == v].sum(0) for v in range(3)]).ravel()


def verdict(p: np.ndarray) -> np.ndarray:
    pt = p.sum((1, 2)); return np.array([pt[VERDICT == v].sum() for v in range(3)])


def shannon(q: np.ndarray) -> float:
    q = q[q > 0]; return float(-(q * np.log(q)).sum())


def mutual_info(prior_h: np.ndarray, L_h: np.ndarray) -> float:
    """I(H; A) in nats for a prior over hypotheses and L_h[a, h] = P(a | h)."""
    joint = L_h * prior_h[None, :]; pa = joint.sum(1, keepdims=True); m = joint > 0
    return float((joint[m] * np.log(joint[m] / (pa @ prior_h[None, :])[m])).sum())


def condition(p: np.ndarray, L: dict, keys) -> list[tuple[float, np.ndarray]]:
    """(P(answers), posterior) for every combination of answers to the given questions."""
    j = p[None]
    for k in keys:
        j = (j[:, None] * L[k][None]).reshape(-1, *p.shape)
    pa = j.reshape(len(j), -1).sum(1); return [(float(pa[a]), j[a] / pa[a]) for a in np.where(pa > 1e-12)[0]]


def eig(p: np.ndarray, L: dict, key: str) -> float:
    """The reward for asking `key` now: expected drop in uncertainty about the 12 hypotheses, given the history in p."""
    h0 = shannon(hyp(p)); return sum(w * (h0 - shannon(hyp(q))) for w, q in condition(p, L, (key,)))


def eig_verdict(p: np.ndarray, L: dict, key: str) -> float:
    h0 = shannon(verdict(p)); return sum(w * (h0 - shannon(verdict(q))) for w, q in condition(p, L, (key,)))


def opening(p0: np.ndarray, L: dict, v_bad: float, v_good: float, v_reason: float):
    """Contexts from what the opening volunteers. A detail can be volunteered only if it exists: a bad time (prob v_bad if
    any bad occasion), a good time (v_good if any good one), the most recent bad occasion's reason (v_reason if the most
    recent occasion was bad). Returns (weight, posterior, questions already answered)."""
    has_bad = (C_BAD > 0)[None, None, :]; has_good = (C_BAD < N)[None, None, :]; last_bad = (LAST1 == 1)[None, None, :]
    out = []
    for vb, vg, vr in itertools.product((0, 1), repeat=3):
        f = (np.where(has_bad, v_bad, 0.0) if vb else 1 - np.where(has_bad, v_bad, 0.0)) * (np.where(has_good, v_good, 0.0) if vg else 1 - np.where(has_good, v_good, 0.0)) * (np.where(last_bad, v_reason, 0.0) if vr else 1 - np.where(last_bad, v_reason, 0.0))
        q = p0 * f; w = q.sum()
        if w <= 1e-12:
            continue
        q = q / w; answered = tuple(k for k, on in (("instance", vb), ("counter", vg), ("why", vr)) if on)
        if vr:                                                # the reason itself is revealed: condition on the signal given
            for wa, qa in condition(q, {"why": L["why"][:len(SIGNALS)]}, ("why",)):   # q already has the last occasion bad
                out.append((w * wa, qa, answered))
        else:
            out.append((w, q, answered))
    return out
