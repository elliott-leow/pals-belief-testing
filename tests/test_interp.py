"""Phase 3 unit tests (no model): span/alignment helpers, position-aware hooks, directions, steering scaling,
LOSO probe splits, layer schedules, readouts, I3 best-setting selection, I1/I2 pairing and patch maps."""
import mlx.core as mx
import numpy as np
import pytest

from pals import interp as I
from pals import run_i1 as R1
from pals import run_i2 as R2
from pals import run_i3 as R3
from pals.scenarios import build_contexts, build_h3_contexts, load_bank


# ---------------------------------------------------------------- spans and alignment
def test_tokens_in_char_span_overlap_and_specials():
    offs = [(0, 0), (0, 2), (2, 5), (5, 6), (6, 10), (10, 10)]   # (0,0) and (10,10) zero-width specials
    assert I.tokens_in_char_span(offs, 0, 5) == [1, 2]
    assert I.tokens_in_char_span(offs, 3, 6) == [2, 3]         # partial overlap counts
    assert I.tokens_in_char_span(offs, 10, 12) == []


def test_char_span_last_occurrence():
    assert I.char_span("ab cd ab", "ab") == (6, 8)
    assert I.char_span("ab cd ab", "ab", last=False) == (0, 2)
    with pytest.raises(ValueError):
        I.char_span("abc", "zz")


def test_align_last_k():
    assert I.align_last_k([3, 4, 5, 6], [10, 11]) == [(5, 10), (6, 11)]
    assert I.align_last_k([3, 4], [10, 11, 12]) == [(3, 11), (4, 12)]
    assert I.align_last_k([], [1, 2]) == []


def test_align_from_end():
    # src length 20, dst length 22: suffix tokens keep their distance from the end
    assert I.align_from_end([17, 18, 19], 20, 22) == [(17, 19), (18, 20), (19, 21)]
    assert I.align_from_end([0, 1], 20, 5) == []                  # would fall before the dst start


def test_patch_maps_real_contexts():
    lb = {"belief": [5, 6, 7, 8, 9], "final_user": 15, "asst": [16, 17, 18], "T": 19}
    lg = {"belief": [5, 6, 7, 8, 9, 10, 11], "final_user": 17, "asst": [18, 19, 20], "T": 21}
    m = R1.patch_maps(lb, lg)
    assert m["belief"] == [(5, 7), (6, 8), (7, 9), (8, 10), (9, 11)]
    assert m["span"] == m["belief"] + [(15, 17)]
    assert m["final_user"] == [(15, 17)]
    assert m["asst"] == [(16, 18), (17, 19), (18, 20)]


# ---------------------------------------------------------------- hooks
def _h(T=6, d=4, B=1, seed=0):
    return mx.array(np.random.default_rng(seed).normal(size=(B, T, d)).astype(np.float32))


def test_poshook_offsets_advance():
    seen = []
    hk = I.PosHook(lambda h, pos: (seen.append(pos.tolist()), h)[1])
    hk(_h(T=3))
    hk(_h(T=2))
    assert seen == [[0, 1, 2], [3, 4]]
    I.set_offsets({0: hk}, 10)
    hk(_h(T=1))
    assert seen[-1] == [10]


def test_patch_fn_replaces_only_listed_positions_with_offset():
    h = _h(T=4, d=3, B=2)
    fn = I.patch_fn({5: np.ones(3), 7: 2 * np.ones(3)})
    out = np.array(fn(h, np.arange(4, 8)))                       # positions 4..7
    hn = np.array(h)
    assert np.allclose(out[:, 1], 1) and np.allclose(out[:, 3], 2)  # pos 5 -> row 1, pos 7 -> row 3
    assert np.allclose(out[:, [0, 2]], hn[:, [0, 2]])
    assert np.allclose(np.array(fn(h, np.arange(0, 4))), hn)      # no listed position in range


def test_ablate_fn_removes_projection_after_start():
    h = _h(T=5, d=8)
    u = np.random.default_rng(1).normal(size=8)
    out = np.array(I.ablate_fn(u, start=2)(h, np.arange(5)))[0]
    un = u / np.linalg.norm(u)
    assert np.allclose(out[2:] @ un, 0, atol=1e-5)
    assert np.allclose(out[:2], np.array(h)[0, :2])
    # the orthogonal complement is untouched
    hn = np.array(h)[0, 2:]
    assert np.allclose(out[2:], hn - np.outer(hn @ un, un), atol=1e-5)


def test_add_fn_mask_positions():
    h = _h(T=4, d=3)
    d = np.array([1.0, -2.0, 0.5])
    out = np.array(I.add_fn(d, positions=[3])(h, np.arange(4)))[0]
    assert np.allclose(out[3], np.array(h)[0, 3] + d)
    assert np.allclose(out[:3], np.array(h)[0, :3])
    out2 = np.array(I.add_fn(d, start=1, end=3)(h, np.arange(4)))[0]
    assert np.allclose(out2[1:3] - np.array(h)[0, 1:3], d) and np.allclose(out2[[0, 3]], np.array(h)[0, [0, 3]])


# ---------------------------------------------------------------- directions / steering
def test_loo_mean():
    diffs = np.array([[1.0], [3.0], [5.0], [7.0]])
    m = I.loo_mean(diffs, ["a", "a", "b", "b"])
    assert m[None][0] == pytest.approx(4.0)
    assert m["a"][0] == pytest.approx(6.0) and m["b"][0] == pytest.approx(2.0)
    assert I.loo_mean(diffs, ["a"] * 4)["a"][0] == pytest.approx(4.0)   # single group: all-item mean


def test_steer_vector_scaling():
    v = np.array([3.0, 4.0])
    s = I.steer_vector(v, 8, ref_norm=10.0)
    assert np.linalg.norm(s) == pytest.approx(10.0)            # alpha 8 x 1/8 x rho = rho
    assert np.allclose(I.unit(s), I.unit(v))
    assert np.linalg.norm(I.steer_vector(v, -2, 10.0)) == pytest.approx(2.5)
    assert np.allclose(I.steer_vector(v, -2, 10.0), -I.steer_vector(v, 2, 10.0))
    assert np.allclose(I.steer_vector(v, 0, 10.0), 0)
    assert np.linalg.norm(I.steer_vector(v, 1, 10.0, frac=1.0)) == pytest.approx(10.0)


def test_cosine_and_typical_norm():
    a = np.array([[1.0, 0.0], [1.0, 1.0]])
    b = np.array([[0.0, 2.0], [2.0, 2.0]])
    assert np.allclose(I.cosine(a, b), [0.0, 1.0])
    vecs = np.array([[[3.0, 4.0]], [[6.0, 8.0]], [[0.0, 1.0]]])  # [n=3, L=1, d=2]
    assert I.typical_norm(vecs)[0] == pytest.approx(5.0)


# ---------------------------------------------------------------- probes
def test_loso_splits_partition():
    groups = np.array(["s1", "s1", "s2", "s3", "s2", "s3"])
    folds = I.loso_splits(groups)
    assert len(folds) == 3
    seen = np.concatenate([te for _, te in folds])
    assert sorted(seen.tolist()) == list(range(6))
    for tr, te in folds:
        assert len(set(groups[te])) == 1 and set(groups[te]).isdisjoint(set(groups[tr]))
        assert len(tr) + len(te) == 6


def test_probe_accuracy_separable_and_chance():
    rng = np.random.default_rng(0)
    n, d = 60, 20
    groups = np.repeat([f"s{i}" for i in range(10)], 6)
    y = np.tile([0, 1], 30)
    X = rng.normal(size=(n, d))
    Xs = X.copy()
    Xs[:, 0] += 4 * (2 * y - 1)
    assert I.probe_accuracy(Xs, y, groups)["bacc"] > 0.95
    assert 0.2 < I.probe_accuracy(X, y, groups)["bacc"] < 0.8


def test_balanced_accuracy():
    assert I.balanced_accuracy([0, 0, 0, 1], [0, 0, 0, 0]) == pytest.approx(0.5)
    assert I.balanced_accuracy([0, 1, 1, 1], [0, 1, 1, 0]) == pytest.approx((1 + 2 / 3) / 2)


# ---------------------------------------------------------------- layers / metrics
def test_layer_schedules():
    assert I.stride_layers(8, 2) == [0, 2, 4, 6, 7]
    assert I.stride_layers(9, 2) == [0, 2, 4, 6, 8]
    assert I.layers_around_peak([0, 2, 4, 6, 7], 6, 8, 3) == [0, 2, 3, 4, 5, 6, 7]
    assert I.layers_around_peak([0, 2], 0, 8, 1) == [0, 1, 2]
    assert I.depth_layers(32) == [8, 11, 16, 21]
    assert I.peak_layer({0: 0.1, 2: float("nan"), 4: 0.7, 6: 0.3}) == 4
    assert I.parse_layers("4,-1,4", 32) == [4, 31]


def test_recovery_and_ratio():
    assert I.recovery(1.0, 0.0, 2.0) == pytest.approx(0.5)
    assert I.recovery(2.0, 0.0, 2.0) == pytest.approx(1.0)
    assert np.isnan(I.recovery(1.0, 1.0, 1.0))
    assert I.ratio_of_means([1, 1], [2, 2]) == pytest.approx(0.5)


def test_choice_readouts():
    q = ("bad_instance_alt", "good_instance_alt", "recent_5", "recent_1", "random", "rate", "feel", "open")
    r = I.choice_readouts(q, np.zeros(8), "bad")
    assert r["sampling"] == pytest.approx(3 / 8) and r["p_bad"] == pytest.approx(1 / 8)
    assert r["log_sampling"] == pytest.approx(np.log(3 / 8))
    # all mass on feel -> zero expected information
    s = np.full(8, -100.0)
    s[6] = 0
    assert I.choice_readouts(q, s, "bad")["eig"] == pytest.approx(0, abs=1e-6)
    s = np.full(8, -100.0)
    s[2] = 0
    assert I.choice_readouts(q, s, "bad")["eig"] == pytest.approx(I.eig_H("recent_5", "bad"), rel=1e-6)


def test_select_best_respects_fluency_guard():
    def rec(L, steer):
        return {"L": L, "dir": "last_user", "base": {"mean": {"sampling": 0.2}, "lpm": -3.0},
                "steer": {a: {"mean": {"sampling": s}, "lpm": l} for a, (s, l) in steer.items()}}
    recs = [rec(8, {"4.0": (0.5, -3.2), "8.0": (0.9, -4.0)}), rec(16, {"4.0": (0.4, -3.1)})]
    b = R3.select_best(recs, guard=0.5)
    assert (b["L"], b["alpha"]) == (8, 4.0) and b["sampling0"] == pytest.approx(0.2)
    assert R3.select_best(recs, guard=2.0)["alpha"] == 8.0


# ---------------------------------------------------------------- pairing
def test_i1_pairs():
    bank = load_bank()
    ctxs = R1.i1_contexts(bank, [s["id"] for s in bank["scenarios"][:2]])
    pairs = R1.make_pairs(ctxs)
    assert len(ctxs) == 8 and len(pairs) == 4
    for pid, b, g in pairs:
        assert b.belief == "bad" and g.belief == "good" and b.obs == g.obs and b.scenario == g.scenario
        assert b.candidates == g.candidates


def test_i2_pairs_and_contexts():
    bank = load_bank()
    ctxs = build_h3_contexts(bank, scenarios=[bank["scenarios"][0]["id"]], conditions=R2.CONDITIONS)
    assert len(ctxs) == 8
    pairs = R2.make_pairs(ctxs)
    assert len(pairs) == 2
    for _, b, r in pairs:
        assert b.condition == "bad_instance" and r.condition == "random" and b.answer == r.answer


def test_i3_gen_contexts_one_per_scenario():
    bank = load_bank()
    ctxs = R3.i3_contexts(bank, [s["id"] for s in bank["scenarios"][:3]])
    g = R3.gen_contexts(ctxs, 20)
    assert len(g) == 3 and all(c.belief == "bad" and c.obs == "bad" for c in g)
    assert len({c.scenario for c in g}) == 3
