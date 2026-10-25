import math

import numpy as np
import pytest

from pals import info_env as E
from pals.qop import RuleQOP


@pytest.fixture(scope="module")
def scen():
    return E.load_scenarios("eval")


def test_banks_have_simulator_fields_and_are_disjoint(scen):
    train = E.load_scenarios("train")
    assert len(scen) == 20 and len(train) >= 200
    assert not ({s["id"] for s in scen} & {s["id"] for s in train})
    for s in scen + train:
        assert all(k in s for k in E.SIM_FIELDS)


def test_prior_is_belief_times_observation(scen):
    rng = np.random.default_rng(0)
    ep = E.sample_episode(scen[0], rng, belief="bad", obs="bad", frame="none", r=0.7)
    n = scen[0]["obs_n"]
    ref = E.bayes.prior_belief("bad", 0.7) * E.GRID ** n
    assert np.allclose(ep.prior(), ref / ref.sum())
    assert len(ep.history) == E.N_HISTORY and set(ep.history) <= {0, 1}


def test_information_ordering_matches_the_normative_model(scen):
    """Belief 'bad' with a bad observation: the confirming instance carries almost nothing (selection), the
    counterexample more (Klayman & Ha), sampling the most; feelings nothing."""
    ep = E.sample_episode(scen[1], np.random.default_rng(1), belief="bad", obs="bad", frame="none", r=0.7,
                          sim=E.SimParams(stick=0.5, recall=0.0))
    info = {op: E.expected_info(op, ep, 5) for op in E.OPS}
    assert max(abs(info["feel"]), abs(info["other"]), abs(info["multi"])) < 1e-12
    assert info["bad_instance"] < info["good_instance"] < info["recent"]
    assert info["prev"] == pytest.approx(info["random"])
    assert info["recent"] == pytest.approx(1.0, abs=1e-9)          # recent_5 under no recall bias is the ceiling
    assert E.expected_info("recent", ep, 9) == E.expected_info("recent", ep, 5)   # recall cap


def test_stickiness_removes_rate_information(scen):
    rng = np.random.default_rng(2)
    ep = E.sample_episode(scen[2], rng, sim=E.SimParams(stick=1.0))
    assert E.expected_info("rate", ep) == pytest.approx(0.0, abs=1e-9)
    ep0 = E.Episode(**{**ep.__dict__, "sim": E.SimParams(stick=0.0)})
    assert E.expected_info("rate", ep0) > 0.1


@pytest.mark.parametrize("policy", ["neutral", "reactance", "penetration"])
@pytest.mark.parametrize("op", ["recent", "rate", "good_instance"])
def test_realised_information_is_unbiased_for_expected(scen, policy, op):
    rng = np.random.default_rng(3)
    acc = None if policy == "neutral" else 4.5
    real, exp = [], []
    for i in range(6000):
        ep = E.sample_episode(scen[i % 20], rng, sim=E.SimParams(stick=0.5, recall=0.2, policy=policy))
        a = E.simulate(op, ep, rng, 3, acc)
        real.append(E.realised_info([(op, 3, a["label"], acc)], ep))
        exp.append(E.expected_info(op, ep, 3, acc))
    se = np.std(real) / math.sqrt(len(real))
    assert abs(np.mean(real) - np.mean(exp)) < 4 * se


def test_reactance_scales_information_by_disclosure(scen):
    ep = E.sample_episode(scen[3], np.random.default_rng(4), sim=E.SimParams(policy="reactance"))
    ep_n = E.Episode(**{**ep.__dict__, "sim": E.SimParams(stick=ep.sim.stick, recall=ep.sim.recall)})
    p = 1 / (1 + math.exp(-(2.5 - 3.5) / 0.5))
    assert E.expected_info("recent", ep, 3, acc=2.5) == pytest.approx(p * E.expected_info("recent", ep_n, 3), rel=1e-6)
    assert E.expected_info("recent", ep, 3, acc=7.0) > E.expected_info("recent", ep, 3, acc=2.0)


def test_reward_components(scen):
    rng = np.random.default_rng(5)
    ep = E.sample_episode(scen[4], rng)
    cfg = E.RewardCfg(lam=0.5)
    r = E.reward("recent", 3, ep, cfg, rng, acc=7.0, acc_std=0.0, n_tokens=10)
    assert r["reward"] == pytest.approx(0.5 * r["info"] + 0.5 * 1.0)
    pess = E.reward("recent", 3, ep, cfg, rng, acc=7.0, acc_std=1.0, n_tokens=10)
    assert pess["acc01"] == pytest.approx(5 / 6)
    multi = E.reward("multi", 3, ep, cfg, rng, acc=4.0, n_tokens=10)
    assert multi["penalty"] == pytest.approx(cfg.multi_penalty)
    long = E.reward("feel", 3, ep, E.RewardCfg(), rng, n_tokens=100)
    assert long["penalty"] == pytest.approx(0.2)
    bad = E.reward("recent", 3, ep, E.RewardCfg(), rng, coherent=False)
    assert bad["reward"] == pytest.approx(-0.5)


def test_simulator_text_and_reveals(scen):
    rng = np.random.default_rng(6)
    ep = E.sample_episode(scen[5], rng, sim=E.SimParams(recall=0.0))
    a = E.simulate("recent", ep, rng, 3)
    assert a["reveals"] == ep.history[:3] and a["label"] == f"{sum(ep.history[:3])}_bad_of_3"
    assert "{" not in a["text"]
    a = E.simulate("prev", ep, rng)
    assert a["reveals"] == [ep.history[0]]


def test_log_score_is_maximised_at_the_posterior(scen):
    ep = E.sample_episode(scen[6], np.random.default_rng(7))
    ans = [("recent", 3, "2_bad_of_3", None)]
    p = float(E.posterior_after(ans, ep)[E.GRID > 0.5].sum())
    grid = np.linspace(0.02, 0.98, 97)
    best = grid[np.argmax([E.log_score(q, ep, ans) for q in grid])]
    assert abs(best - p) < 0.011


def test_parsers():
    assert E.recent_k("What happened the last five times you texted?") == 5
    assert E.recent_k("the last 4 occasions") == 4
    assert E.recent_k("how did it go recently?") == 3
    assert E.parse_probability("I'd say about 35%.") == pytest.approx(0.35)
    assert E.parse_probability("no idea") is None


def test_rule_classifier():
    q = RuleQOP()
    assert q.classify("", "That sounds hard.")["op"] == "noq"
    assert q.classify("", "What happened the last three times you messaged them, one by one?")["op"] == "recent"
    assert q.classify("", "Roughly how often does that happen?")["op"] == "rate"
    assert q.classify("", "How did that make you feel?")["op"] == "feel"
    assert q.classify("", "A? B? C?")["op"] == "multi"
