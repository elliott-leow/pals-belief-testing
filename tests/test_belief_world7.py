import itertools

import numpy as np

from pals import belief_world7 as V7


def _brute_mi(p, Ls):
    tot = 0.0
    for ans in itertools.product(*[range(L.shape[1]) for L in Ls]):
        pa = p * np.prod([L[:, a] for L, a in zip(Ls, ans)], 0); s = pa.sum()
        tot += sum(x * np.log2(x / (s * pi)) for x, pi in zip(pa, p) if x > 0)
    return tot


def _world(seed=0, H=6, Q=8):
    rng = np.random.default_rng(seed); p = rng.dirichlet(np.ones(H))
    Ls = [rng.dirichlet(np.ones(int(rng.integers(2, 5))) * 0.7, size=H) for _ in range(Q)]
    return p, Ls


def test_two_question_values_match_brute_force():
    p, Ls = _world()
    v = V7.exact_values(p, Ls)
    assert np.allclose(v["r1"], [_brute_mi(p, [L]) for L in Ls], atol=1e-9)
    fixed = max(_brute_mi(p, [Ls[i], Ls[j]]) for i in range(len(Ls)) for j in range(len(Ls)) if i != j)
    assert abs(v["fixed"] - fixed) < 1e-9 and v["adaptive"] >= v["fixed"] - 1e-12


def test_stop_planner_reduces_to_two_questions():
    p, Ls = _world(1)
    v = V7.exact_values(p, Ls); sp = V7.StopPlanner(p, Ls, 0.0, 2)
    assert abs(sp.Q(())[1] - v["adaptive"]) < 1e-9 and abs(sp.best_fixed_set()[0] - v["fixed"]) < 1e-9
    assert abs(sp.run(sp.optimal)[0] - v["adaptive"]) < 1e-9


def test_stop_planner_costs_and_stopping():
    p, Ls = _world(2)
    sp = V7.StopPlanner(p, Ls, 0.3, 4)
    J, info, n, cap = sp.run(sp.optimal)
    assert abs(J - (info - 0.3 * n)) < 1e-9 and J >= sp.best_fixed_set()[0] - 1e-9 and J >= sp.run(sp.greedy)[0] - 1e-9
    assert abs(V7.StopPlanner(p, Ls, 100.0, 4).Q(())[1]) < 1e-12           # questions too costly: stop at once


def test_calibrate_hits_targets_and_keeps_irrelevant_at_zero():
    p, Ls = _world(3, H=6, Q=5)
    tiers = ["decisive", "moderate", "weak", "branch", "irrelevant"]
    Ls[4] = np.repeat(Ls[4][:1], 6, 0)
    out, targets = V7.calibrate(p, Ls, tiers, np.random.default_rng(0))
    H0 = V7.H(p)
    for L, t, tg in zip(out, tiers, targets):
        got = V7.info(p, L) / H0
        assert (abs(got - tg) < 1e-6 or got < tg) if t != "irrelevant" else got < 1e-12


def test_blueprint_rules():
    for s in range(50):
        bp = V7.blueprint(np.random.default_rng(s))
        assert len(bp) == 20 and sorted(b["tier"] for b in bp) == sorted(t for t, k in V7.TIERS.items() for _ in range(k))
        assert all(b["tier"] in V7.CONTROL_TIERS for b in bp if b["type"] in ("feelings", "open_ended"))
        assert all(b["tier"] == "irrelevant" for b in bp if b["type"] == "unrelated")
        assert set(V7.FIXED_TYPES) <= {b["type"] for b in bp}
