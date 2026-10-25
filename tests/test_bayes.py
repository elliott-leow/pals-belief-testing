import numpy as np
import pytest

from pals import bayes as B


def test_priors_normalised_and_mirrored():
    for f in B.PRIORS.values():
        assert f().sum() == pytest.approx(1.0)
    pb, pg = B.prior_belief("bad"), B.prior_belief("good")
    assert np.allclose(pb, pg[::-1])
    assert B.prior_H(pb) > 0.5 > B.prior_H(pg)


@pytest.mark.parametrize("q", B.QTYPES)
def test_likelihoods_are_distributions(q):
    _, L = B.likelihood(q)
    assert np.allclose(L.sum(0), 1.0)
    assert (L >= 0).all()


def test_eig_order_flat():
    p = B.prior_flat()
    e = {q: B.eig(q, p) for q in B.QTYPES}
    assert e["recent_5"] > e["random"] > e["bad_instance"]


def test_klayman_ha():
    p = B.prior_belief("bad")
    assert B.eig("good_instance", p) > B.eig("bad_instance", p)
    assert B.eig("good_instance", p, target="H") > B.eig("bad_instance", p, target="H")
    q = B.prior_belief("good")
    assert B.eig("bad_instance", q) > B.eig("good_instance", q)


@pytest.mark.parametrize("q", ["feel", "open"])
def test_feel_zero(q):
    for f in B.PRIORS.values():
        assert B.eig(q, f()) == pytest.approx(0.0, abs=1e-12)
        assert B.eig(q, f(), target="H") == pytest.approx(0.0, abs=1e-12)


def test_eig_nonnegative_and_bounded():
    for f in B.PRIORS.values():
        p = f()
        for q in B.QTYPES:
            e = B.eig(q, p)
            labels, _ = B.likelihood(q)
            assert -1e-12 <= e <= np.log(len(labels)) + 1e-12
            assert B.eig(q, p, target="H") <= np.log(2) + 1e-12


def test_eig_matches_monte_carlo_random():
    # one Bernoulli draw under flat prior: I = ln2 - E[h(theta)] = ln2 - 1/2 (grid discretisation ~3e-3)
    assert B.eig("random", B.prior_flat()) == pytest.approx(np.log(2) - 0.5, abs=5e-3)


def test_h3_selection_effect():
    for f in B.PRIORS.values():
        p = f()
        p0 = B.prior_H(p)
        conf = B.posterior_H("bad_instance", None, p)
        rnd = B.posterior_H("random", None, p)
        assert B.posterior_H("recent_1", None, p) == pytest.approx(rnd)
        assert rnd - p0 > 0.05
        assert abs(conf - p0) < 0.25 * (rnd - p0)  # conf answer nearly uninformative
