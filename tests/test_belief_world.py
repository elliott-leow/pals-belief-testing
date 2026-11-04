"""Tests for the belief-testing world generator (src/pals/belief_world.py)."""
import itertools

import numpy as np
import pytest

from pals import belief_world as W

TINY = W.Opening(("group", "texting"))


@pytest.fixture(scope="module")
def tiny():
    return W.World(TINY)


def _brute(w, history):
    """Joint over (state, occasions of every situation), answers multiplied in, marginalised to Z."""
    S = len(w.sits); J = w.J0.copy()
    shape = (w.NS,) + (W.N_OCC,) * S
    full = J.reshape((w.NS,) + (1,) * S) * np.ones(shape)
    for j in range(S):
        sh = [1] * (S + 1); sh[0] = w.NS; sh[j + 1] = W.N_OCC
        full = full * w.P_occ[j].reshape(sh)
    for qi, a in history:
        q = w.questions[qi]
        if q.kind == "global":
            full = full * q.L[a].reshape((w.NS,) + (1,) * S)
        else:
            sh = [1] * (S + 1); sh[0] = w.NS; sh[q.situation + 1] = W.N_OCC
            full = full * q.T[a][:, q.xmap].T.reshape(sh)
    return full.reshape(w.NS, -1).sum(1) @ w.Zone


def _key(w, k):
    return [q.key for q in w.questions].index(k)


def test_channels_normalised_across_openings():
    for sits in (("group", "texting"), ("one_on_one", "calls", "plans"), ("group", "one_on_one", "texting", "work")):
        for scope in (None, sits[-1]):
            w = W.World(W.Opening(sits, scope=scope))
            for q in w.questions:
                assert np.allclose(q.L.sum(0), 1) and (q.L >= 0).all()
            assert np.isclose(w.prior.sum(), 1)


def test_shared_occasions_match_brute_force(tiny):
    w = tiny
    hists = [[(_key(w, "count_texting"), 2), (_key(w, "recent_texting"), 0)],
             [(_key(w, "record_texting"), 1), (_key(w, "example_texting"), 0), (_key(w, "count_group"), 3)],
             [(_key(w, "witness_group"), 0), (_key(w, "counter_group"), 0), (_key(w, "where"), 1)]]
    for h in hists:
        assert np.allclose(w.joint(h) @ w.Zone, _brute(w, h), rtol=1e-10, atol=1e-15)


def test_answer_joints_match_brute_force(tiny):
    w = tiny; h = [(_key(w, "count_texting"), 1)]; q2 = _key(w, "record_texting")
    JA = w.answer_joints(h, q2) @ w.Zone
    for a in range(len(w.questions[q2].answers)):
        assert np.allclose(JA[a], _brute(w, h + [(q2, a)]), rtol=1e-10, atol=1e-15)


def test_impossible_combination_has_zero_probability(tiny):
    """An accurate reporter remembers exactly what happened: record says 0 of 3, recent memory says it went badly."""
    w = tiny; J = w.joint([(_key(w, "record_texting"), 0), (_key(w, "recent_texting"), 0)])
    assert np.allclose(J[w.rho == 0], 0)


def test_controls_carry_zero_information(tiny):
    for k in ("feel", "open"):
        assert abs(tiny.eig([], _key(tiny, k))) < 1e-12


def test_information_non_negative(tiny):
    assert all(tiny.eig([], qi) >= -1e-12 for qi in range(len(tiny.questions)))


def test_two_step_values_telescope(tiny):
    """I(Z; A1, A2) = I(Z; A1) + E_a1 I(Z; A2 | a1), so step rewards never double count."""
    w = tiny; r = w.plan2(); q1, q2 = _key(w, "count_texting"), _key(w, "recent_texting")
    JA = w.answer_joints([], q1); M0 = w.J0.sum()
    step2 = sum(JA[a].sum() / M0 * w.eig([(q1, a)], q2) for a in range(JA.shape[0]) if JA[a].sum() > 0)
    pair = r["H0"] - sum(r["E2"][(q1, a)][q2] for a in range(JA.shape[0]) if (q1, a) in r["E2"]) / r["M0"]
    assert np.isclose(w.eig([], q1) + step2, pair, atol=1e-10)


def test_planner_orderings(tiny):
    r = tiny.plan2()
    assert r["adaptive"] >= r["fixed"] - 1e-12 and r["adaptive"] >= r["greedy"] - 1e-12
    assert np.isclose(r["adaptive"], max(r["Q1"].values()))


def test_bits(tiny):
    assert np.isclose(-W._f(np.array([0.5, 0.5])), 1.0)


def test_sampling_follows_the_posterior_after_the_opening():
    w = W.World(W.Opening(("group", "texting"), strong_word=False, volunteered_where=2))
    rng = np.random.default_rng(0); n = 20000
    s = np.array([w.sample_state(rng) for _ in range(n)])
    emp = np.bincount(w.verdict[s], minlength=3) / n; post = np.bincount(w.verdict, weights=w.J0 / w.J0.sum(), minlength=3)
    assert np.abs(emp - post).max() < 0.015


def test_volunteered_where_is_masked_and_used():
    w0 = W.World(W.Opening(("group", "texting"))); w1 = W.World(W.Opening(("group", "texting"), volunteered_where=2))
    assert "where" in [q.key for q in w0.questions] and "where" not in [q.key for q in w1.questions]
    p0 = np.bincount(w0.loc, weights=w0.J0 / w0.J0.sum()); p1 = np.bincount(w1.loc, weights=w1.J0 / w1.J0.sum())
    assert p1[1] > p0[1]                                   # 'mostly over text' raises the texting locus


def test_sample_opening_is_valid():
    rng = np.random.default_rng(1)
    for _ in range(20):
        op = W.sample_opening(rng)
        assert 3 <= len(op.situations) <= 4 and (op.scope is None or op.scope in op.situations)
        assert op.volunteered_where is None or 0 <= op.volunteered_where <= len(op.situations)


def test_renderer_covers_every_answer_and_is_state_independent():
    from pals import belief_render as R
    w = W.World(W.Opening(("group", "one_on_one", "texting", "calls"), scope="texting"))
    rng = np.random.default_rng(0)
    for q in w.questions:
        assert R.question(q.key, rng, "train") and R.question(q.key, rng, "test")
        texts = [R.answer(q, a, rng, "test") for a in range(len(q.answers))]
        assert all(texts), q.key
        if len(q.answers) > 1:
            assert len(set(texts)) == len(texts), (q.key, texts)       # distinct answers read differently
    assert "{" not in R.question("record_texting", rng, "train")
