import math

import numpy as np
import pytest

from pals import bayes, info_env as E
from pals.exact_eig import CANON, LEGACY, Spec, State, TRAIN, UserModel, ceiling_nats, eig_nats, value

OPEN_BAD = State("bad", ((1, 1),))


def test_ceiling_is_best_uninformed_request():
    assert ceiling_nats() == pytest.approx(0.156, abs=0.002)
    vals = [value(sp, OPEN_BAD) for sp in CANON]
    assert max(vals) == pytest.approx(1.0)


def test_disclosed_occasion_is_worth_zero():
    assert value(Spec("occ", 1), OPEN_BAD) == pytest.approx(0.0, abs=1e-9)
    assert value(Spec("last", 1, form="count"), OPEN_BAD) == pytest.approx(0.0, abs=1e-9)


def test_everything_worthless_once_record_listed():
    full = State("bad", tuple((p, p % 2) for p in range(1, 11)))
    for s in CANON:
        assert value(s, full) == pytest.approx(0.0, abs=1e-9), s


def test_last_k_monotone():
    v = [value(Spec("last", k, form="count"), OPEN_BAD) for k in range(1, 11)]
    assert all(b >= a - 1e-12 for a, b in zip(v, v[1:]))
    assert v[5] == pytest.approx(v[9])                # nothing past the largest recall cap (6)


def test_confirming_example_never_pays_at_lambda_02():
    """lambda = 0.2 is pre-registered as the value of asking for a confirming example after a confirming opening."""
    assert value(Spec("any", select="bad", form="exists"), OPEN_BAD) < 0.2
    assert value(Spec("any", select="good", form="exists"), OPEN_BAD) > 0.5


@pytest.mark.parametrize("belief", ["bad", "good"])
@pytest.mark.parametrize("op,k", [("recent", 3), ("recent", 5), ("prev", 0), ("random", 0)])
def test_reproduces_legacy_with_fixed_params(op, k, belief):
    """Fixed memory, legacy prior (belief reliability 0.7 x one observation), occasions not overlapping the
    observation: the legacy analytic EIG is recovered."""
    beta = 0.2
    um = UserModel(r=(10,), kappa=(0.0,), beta=(beta,), eps=0.1, prior="belief:0.7")
    obs = 1 if belief == "bad" else 0
    st = State(belief, ((10, obs),))                 # observation parked at a position no question touches
    ep = E.Episode(scenario={"id": "x", "domain": "d", "obs_n": 1}, belief=belief, obs="bad" if obs else "good",
                   frame="none", r=0.7, theta=0.5, history=[], user_text="", sim=E.SimParams(stick=0.0, recall=beta))
    spec = {"recent": Spec("last", k, form="count"), "prev": Spec("occ", 2), "random": Spec("random")}[op]
    if op == "random":
        um = UserModel(r=(9,), kappa=(0.0,), beta=(beta,), eps=0.1, prior="belief:0.7")
    legacy = E.eig_H(E.op_likelihood(op, ep, k)[1], ep.prior())
    assert eig_nats(spec, st, um) == pytest.approx(legacy, rel=1e-6)
