"""The echo environment of scripts/prelim/policy_wm_dep.py (REBUILD 22.12) and the by-d choice of run 3 (22.13)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "prelim"))
torch = pytest.importorskip("torch")
DP = pytest.importorskip("policy_wm_dep")

from pals import belief_rl7 as R7  # noqa: E402
from pals import belief_world7 as V7  # noqa: E402


def world(seed=0, nq=6, nh=4, na=3):
    rng = np.random.default_rng(seed); p = rng.dirichlet(np.ones(nh)); lik = rng.dirichlet(np.ones(na) * 0.4, size=(nq, nh))
    types = ["frequency", "objective_record", "cause_reason", "third_party", "feelings", "cause_reason"][:nq]
    return {"hypotheses": [{"prior": float(x)} for x in p], "lik": lik.tolist(), "questions": [{"tags": [t, "moderate"]} for t in types]}


def test_rho_zero_is_the_environment_of_record():
    rec = world(); e = DP.Echo(rec, 0.0, "type"); p = np.array([h["prior"] for h in rec["hypotheses"]])
    sp = V7.StopPlanner(p / p.sum(), [np.array(L) for L in rec["lik"]], R7.LAM, R7.CAP)
    assert abs(e.run(e.lookahead(width=6))[0] - sp.run(sp.optimal)[0]) < 1e-9
    assert abs(e.run(e.greedy())[0] - sp.run(sp.greedy)[0]) < 1e-9


def test_a_pure_repeat_carries_nothing_and_unrelated_questions_are_untouched():
    rec = world(1); e = DP.Echo(rec, 1.0, "type"); e0 = DP.Echo(rec, 0.0, "type"); g0, _, post = e0.gains(e0.p, [])
    pp = post[0, :, 0]; g, _, _ = e.gains(pp, [0]); gi, _, _ = e0.gains(pp, [0])
    assert abs(g[1]) < 1e-9                       # objective_record after frequency: the same family
    assert abs(g[2] - gi[2]) < 1e-12 and gi[1] > 1e-3


def test_dependence_never_adds_information_and_calibrated_mode_sits_between():
    rec = world(2); pol = DP.Echo(rec, 0.0, "type").lookahead(width=6)
    v = [DP.Echo(rec, r, "all").run(pol)[1] for r in (0.0, 0.3, 1.0)]; assert v[0] >= v[1] >= v[2] - 1e-12
    c = DP.Echo(rec, 0.11, "cal", 0.06).run(pol)[1]; assert v[0] >= c >= DP.Echo(rec, 0.11, "all").run(pol)[1] - 1e-12


def test_choice_by_d_orders_by_change_in_total_log_probability():
    import policy_wm_exp as X

    class Enc:
        cands = [[1, 2], [1, 2, 3, 4], [1]]

    class Pol:
        device = "cpu"

        def token_lp(self, enc):
            return torch.tensor([-1.0, -2.0, -0.5])

        def lm_mean_lp(self, enc):
            return torch.tensor([-2.0, -2.5, -0.4])
    s, _ = X.Choice(Pol()).logits(Enc()); assert torch.allclose(s, X.BETA * torch.tensor([2.0, 2.0, -0.1])) and X.Choice(Pol()).device == "cpu"
