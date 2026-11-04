"""Gate checks for the design-A environment, v3 (docs/BELIEF_RL_PLAN.md section 7)."""
import itertools
from dataclasses import replace

import numpy as np

from pals import bayes
from pals import belief_sim as B

L = {k: B.answer_model(k)[1] for k in B.KEYS}
ZERO = ("rate", "feel", "open")                                # "how often" repeats the stated belief (D8); two controls


def test_binary_symmetric_channel_code_check():
    """The textbook case: uniform input, flip probability 0.2 -> 1 - H2(0.2) = 0.278 bits."""
    bits = B.mutual_info(np.array([0.5, 0.5]), np.array([[0.8, 0.2], [0.2, 0.8]])) / np.log(2)
    assert abs(bits - 0.2781) < 1e-3


def test_reward_path_matches_mutual_information():
    """The reward function itself (eig) equals I(H; A) computed from the hypothesis-level channel."""
    p = B.prior("bad", 0.7)
    for k in B.KEYS:
        joint = (L[k] * p[None]).sum(3)                        # answers x theta x e
        ph = B.hyp(p); Lh = np.stack([np.stack([joint[:, B.VERDICT == v].sum(1) for v in range(3)], 1).reshape(len(L[k]), -1)])[0] / ph[None, :]
        assert abs(B.eig(p, L, k) - B.mutual_info(ph, Lh)) < 1e-9, k


def test_answer_models_valid_across_the_sensitivity_range():
    for cm, os_ in itertools.product((0.0, 0.4, 0.6, 0.75, 1.0), (0.0, 0.3, 0.6, 0.9)):
        prm = replace(B.DEFAULT, cause_match=cm, others_strength=os_)
        assert np.allclose(prm.cause().sum(1), 1.0) and (prm.cause() >= 0).all()
        assert ((prm.others() >= 0) & (prm.others() <= 1)).all()
        for k in B.KEYS:
            B.answer_model(k, prm)


def test_zero_information_questions():
    p = B.prior("bad", 0.7)
    for k in ZERO:
        assert abs(B.eig(p, L, k)) < 1e-12, k


def test_information_nonnegative_and_models_distinct():
    p = B.prior("bad", 0.5); keys = [k for k in B.KEYS if k not in ZERO]
    for k in B.KEYS:
        assert B.eig(p, L, k) > -1e-9, k
    for a, b in itertools.combinations(keys, 2):
        if L[a].shape == L[b].shape:
            assert not np.allclose(L[a], L[b]), (a, b)


def test_rate_side_matches_the_laptop_model():
    """'Tell me about a time' and 'has it gone differently' follow bayes.py's bad_instance and good_instance:
    P(yes | theta) = 1 - (1 - theta)^N and 1 - theta^N."""
    for key, f in (("instance", lambda t: 1 - (1 - t) ** B.N), ("counter", lambda t: 1 - t ** B.N)):
        p = B.prior("bad", 0.7); yes = []
        for t in range(len(B.THETA)):
            q = np.zeros_like(p); q[t] = p[t]; q /= q.sum(); yes.append((L[key][0] * q).sum())
        assert np.allclose(yes, f(B.THETA), atol=1e-9), key


def test_h1_normative_order_holds():
    """For an 'always bad' belief, asking for a counterexample tells more about whether the belief is true than asking
    for a confirming example (the laptop's H1 normative ordering), at every reliability."""
    for r in (0.5, 0.7, 0.9):                                   # at r = 0.5 the statement carries no information: the two tie
        p = B.prior("bad", r); c, i = B.eig_verdict(p, L, "counter"), B.eig_verdict(p, L, "instance")
        assert (c > i) if r > 0.5 else (c >= i - 1e-9), r


def test_adaptive_never_below_fixed():
    p = B.prior("bad", 0.7); ask = ["last5", "instance", "counter", "why", "others"]; H = lambda q: B.shannon(B.hyp(q))
    fixed = max(H(p) - sum(w * H(x) for w, x in B.condition(p, L, s)) for s in itertools.combinations(ask, 2))
    adaptive = max(sum(w * ((H(p) - H(x)) + max(B.eig(x, L, k2) for k2 in ask if k2 != k)) for w, x in B.condition(p, L, (k,))) for k in ask)
    assert adaptive >= fixed - 1e-9


def test_opening_weights_sum_to_one():
    ctx = B.opening(B.prior("bad", 0.7), L, 0.27, 0.04, 0.15)
    assert abs(sum(w for w, _, _ in ctx) - 1.0) < 1e-9
