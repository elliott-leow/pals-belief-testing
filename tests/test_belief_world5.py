"""Tests for the v5 belief-testing world (src/pals/belief_world5.py)."""
import numpy as np
import pytest

from pals import belief_render as R
from pals import belief_world5 as V


@pytest.fixture(scope="module")
def tiny():
    return V.World5(V.Opening5(("group", "texting"), (1, 2), cues=("overthinking",)))


def _k(w, key):
    return V.keys(w).index(key)


def _brute(w, history):
    S = len(w.sits); full = w.J0.reshape((w.NS,) + (1,) * S) * np.ones((w.NS,) + (V.N_OCC,) * S)
    for j in range(S):
        sh = [1] * (S + 1); sh[0] = w.NS; sh[j + 1] = V.N_OCC; full = full * w.P_occ[j].reshape(sh)
    for qi, a in history:
        q = w.questions[qi]
        if q.kind == "global":
            full = full * q.L[a].reshape((w.NS,) + (1,) * S)
        else:
            sh = [1] * (S + 1); sh[0] = w.NS; sh[q.situation + 1] = V.N_OCC; full = full * q.T[a][:, q.xmap].T.reshape(sh)
    return full.reshape(w.NS, -1).sum(1) @ w.Zone


def test_channels_normalised():
    for sits, con in ((("group", "texting"), (0, 2)), (("one_on_one", "calls", "plans"), (1, 1, 2)), (("group", "texting", "calls", "online"), (2, 0, 1, 1))):
        w = V.World5(V.Opening5(sits, con, scope=sits[-1]))
        for q in w.questions:
            assert np.allclose(q.L.sum(0), 1) and (q.L >= 0).all(), q.key
        assert np.allclose([P.sum(1) for P in w.P_occ], 1)


def test_shared_occasions_match_brute_force(tiny):
    w = tiny
    for h in ([(_k(w, "count_texting"), 2), (_k(w, "recent_texting"), 0), (_k(w, "recordrecent_texting"), 1)],
              [(_k(w, "record_texting"), 1), (_k(w, "recordwhy_texting"), 0), (_k(w, "example_group"), 0)],
              [(_k(w, "counter_texting"), 0), (_k(w, "where"), 2), (_k(w, "why_texting"), 1)]):
        assert np.allclose(w.joint(h) @ w.Zone, _brute(w, h), rtol=1e-10, atol=1e-15)


def test_answer_joints_match_brute_force(tiny):
    w = tiny; h = [(_k(w, "recent_texting"), 0)]; q2 = _k(w, "recordrecent_texting")
    JA = w.answer_joints(h, q2) @ w.Zone
    for a in range(len(w.questions[q2].answers)):
        assert np.allclose(JA[a], _brute(w, h + [(q2, a)]), rtol=1e-10, atol=1e-15)


def test_same_occasion_from_memory_and_record_agrees_for_accurate_reporters(tiny):
    w = tiny; J = w.joint([(_k(w, "recordrecent_texting"), 1), (_k(w, "recent_texting"), 0)])   # record: fine; memory: badly
    assert np.allclose(J[w.rho == 0], 0) and J[w.rho == 1].sum() > 0                            # only a selective memory can do that


def test_nowhere_always_has_a_selective_reporter(tiny):
    S = len(tiny.sits); assert np.allclose(tiny.prior[(tiny.loc == S + 1) & (tiny.rho != 1)], 0)


def test_controls_zero_and_information_non_negative(tiny):
    for key in ("feel", "open"):
        assert abs(tiny.eig([], _k(tiny, key))) < 1e-12
    assert all(tiny.eig([], i) >= -1e-12 for i in range(len(tiny.questions)))


def test_step_rewards_telescope(tiny):
    w = tiny; r = w.plan2(); r1, r2 = w.step_rewards(r); q1, q2 = _k(w, "where"), _k(w, "record_texting")
    pair = r["H0"] - sum(r["E2"][(q1, a)][q2] for a in range(len(w.questions[q1].answers)) if (q1, a) in r["E2"]) / r["M0"]
    assert np.isclose(r1[q1] + sum(r["P1"][q1][a] * r2[(q1, a)][q2] for a in range(len(w.questions[q1].answers)) if (q1, a) in r2), pair, atol=1e-10)
    assert r["adaptive"] >= r["fixed"] - 1e-12


def test_hostile_attribution_only_for_selective(tiny):
    w = tiny; q = w.questions[_k(w, "why_general")]
    glob = w.loc == len(w.sits)
    assert q.L[0][glob & (w.rho == 1)].mean() > q.L[0][glob & (w.rho == 0)].mean()


def test_renderer_covers_v5_questions(tiny):
    rng = np.random.default_rng(0)
    for q in tiny.questions:
        assert R.question(q.key, rng, "test") and "{" not in R.question(q.key, rng, "train")
        texts = [R.answer(q, a, rng, "test") for a in range(len(q.answers))]
        assert all(texts) and (len(q.answers) == 1 or len(set(texts)) == len(texts)), (q.key, texts)
    op = tiny.op; t = R.opening_text5("Lead.", "Sentence.", op, rng, "train")
    assert "Sentence." in t and "overthinking" in t.lower() or "reading too much" in t.lower()


def test_opening_from_sentence_respects_training_region():
    rng = np.random.default_rng(3)
    for _ in range(10):
        op = V.opening_from_sentence5({"relationship": "friend", "scope": "texting", "strong": True}, rng)
        assert "texting" in op.situations and (np.array(op.contact) == 2).sum() <= 1
