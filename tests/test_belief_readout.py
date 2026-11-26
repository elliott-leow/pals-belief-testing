import numpy as np

from pals import belief_readout as RO
from pals import belief_world7 as V7


def _world(seed=0, H=6, Q=8):
    rng = np.random.default_rng(seed); p = rng.dirichlet(np.ones(H) * 3)
    Ls = [rng.dirichlet(np.ones(int(rng.integers(2, 5))) * 0.7, size=H) for _ in range(Q)]
    Ls = [np.maximum(L, V7.FLOOR) / np.maximum(L, V7.FLOOR).sum(1, keepdims=True) for L in Ls]
    return p, Ls


def _written(p, Ls):
    return {"hypotheses": [{"text": f"hyp {h}"} for h in range(len(p))],
            "questions": [{"text": f"question {q}", "answers": [f"q{q} answer {a}" for a in range(L.shape[1])]} for q, L in enumerate(Ls)]}


class TableReader:
    """A stand-in model that knows a table: it reads the hypothesis, question and option order back from the prompt and
    returns the table's row in letter order, with optional logit noise and a constant pull toward the first letters."""

    def __init__(self, p, Ls, noise=0.0, letter_bias=0.0, seed=0):
        self.p, self.Ls, self.noise, self.bias, self.rng = p, Ls, noise, letter_bias, np.random.default_rng(seed)

    def __call__(self, msgs, n):
        out = []
        for m in msgs:
            u = m[1]["content"]; opts = [ln[3:] for ln in u.split("\n") if len(ln) > 2 and ln[0] in RO.LETTERS and ln[1:3] == ". "]
            if opts[0].startswith("hyp "):
                row = np.array([self.p[int(o.split()[1])] for o in opts])
            else:
                h = int(u.split("hyp ")[1].split("\n")[0].split('"')[0]); q = int(opts[0].split()[0][1:])
                row = np.array([self.Ls[q][h, int(o.split()[-1])] for o in opts])
            x = np.log(row) + self.rng.normal(0, self.noise, n) - self.bias * np.arange(n); x = np.exp(x - x.max()); out.append(x / x.sum())
        return np.array(out)


def test_shifts_cover_every_position():
    assert RO.shifts(4, 4) == [[0, 1, 2, 3], [1, 2, 3, 0], [2, 3, 0, 1], [3, 0, 1, 2]]
    assert RO.shifts(5, 2) == [[0, 1, 2, 3, 4], [2, 3, 4, 0, 1]] and RO.shifts(3, 8) == RO.shifts(3, 3)


def test_noiseless_readout_recovers_the_table():
    p, Ls = _world(1); raw = RO.read_world(TableReader(p, Ls), _written(p, Ls), "s", k=4)
    pM, LM, rel = RO.world_model(raw)
    assert np.allclose(pM, p, atol=1e-6) and all(np.allclose(a, b, atol=1e-4) for a, b in zip(LM, Ls))
    assert all(r > 0.999 for r in rel)


def test_letter_bias_is_averaged_out_over_full_shifts():
    """A model that favours early letters: with every cyclic shift, the bias is the same factor for every option."""
    p, Ls = _world(2); Ls = [L for L in Ls if L.shape[1] == 3][:2] or [Ls[0]]
    raw = RO.read_world(TableReader(p, Ls, letter_bias=0.8), _written(p, Ls), "s", k=2 * 6)
    one = RO.read_world(TableReader(p, Ls, letter_bias=0.8), _written(p, Ls), "s", k=2)
    err = lambda r: max(np.abs(a - b).max() for a, b in zip(RO.world_model(r)[1], Ls))  # noqa: E731
    assert err(raw) < 0.03 and err(one) > 3 * err(raw)          # what is left is the 1% floor


def test_shrink_removes_noise_information_and_keeps_real_information():
    rng = np.random.default_rng(0); p = np.full(6, 1 / 6); flat = np.full((6, 3), 1 / 3)
    sharp = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]] * 2)

    def noisy(L, K=8, sd=0.6):
        x = np.exp(np.log(L)[None] + rng.normal(0, sd, (K,) + L.shape)); return x / x.sum(2, keepdims=True)
    plain, fixed, kept = [], [], []
    for _ in range(200):
        r = noisy(flat); g = np.exp(np.log(r).mean(0)); plain.append(V7.info(p, g / g.sum(1, keepdims=True)))
        fixed.append(V7.info(p, RO.shrink(r, p)[0])); kept.append(V7.info(p, RO.shrink(noisy(sharp), p)[0]))
    assert np.mean(fixed) < 0.25 * np.mean(plain)                 # an uninformative question stays uninformative
    assert abs(np.mean(kept) / V7.info(p, sharp) - 1) < 0.1       # an informative one keeps its information


def test_one_replicate_gives_nan_reliability():
    p, Ls = _world(3); L, r = RO.shrink(Ls[0][None], p)
    assert r != r and np.allclose(L, Ls[0], atol=1e-6)


def test_split_half_high_for_clean_low_for_pure_noise():
    p, Ls = _world(4, Q=12); w = _written(p, Ls); rng = np.random.default_rng(0)
    clean = RO.split_half(RO.read_world(TableReader(p, Ls, noise=0.2), w, "s", k=8), rng)
    flat = [np.full_like(L, 1 / L.shape[1]) for L in Ls]
    junk = RO.split_half(RO.read_world(TableReader(p, flat, noise=0.6), w, "s", k=8), rng)
    assert clean > 0.9 and (junk != junk or junk < 0.5)


def test_gaps_zero_when_models_agree_and_policy_is_optimal():
    p, Ls = _world(5); sp = V7.StopPlanner(p, Ls, 0.3, 3)
    g = RO.gaps(p, Ls, p, Ls, choose=sp.optimal, cap=3)
    assert abs(g["world_gap"]) < 1e-9 and abs(g["policy_gap"]) < 1e-9 and abs(g["total"]) < 1e-9


def test_gaps_separate_a_wrong_world_model_from_a_bad_policy():
    p, Ls = _world(6)
    wrong = [L[::-1].copy() for L in Ls]                           # M has the hypotheses' rows mixed up
    g = RO.gaps(p, wrong, p, Ls, choose=V7.StopPlanner(p, wrong, 0.3, 3).optimal, cap=3)
    assert abs(g["policy_gap"]) < 1e-9 and g["world_gap"] >= -1e-9 and abs(g["total"] - g["world_gap"]) < 1e-9
    lazy = RO.gaps(p, Ls, p, Ls, choose=lambda h: None, cap=3)     # right beliefs, never asks
    assert abs(lazy["world_gap"]) < 1e-9 and lazy["policy_gap"] > 0.1 and abs(lazy["total"] - lazy["policy_gap"]) < 1e-9


def test_update_gap():
    p, Ls = _world(7); L = Ls[0]; b = p * L[:, 1]; b = b / b.sum()
    kb, kp = RO.update_gap(p, L, 1, b)
    assert kb < 1e-9 and kp > 0
    kb, kp = RO.update_gap(p, L, 1, p)                             # a model that does not update at all
    assert kp < 1e-9 and kb > 0


def test_a_wording_that_moves_every_row_alike_is_not_noise():
    p, Ls = _world(8); L = Ls[0]; shift = np.linspace(-1.0, 1.0, L.shape[1])
    reps = np.stack([np.exp(np.log(L) + c * shift) for c in (-1, 0, 1, 2)]); reps = reps / reps.sum(2, keepdims=True)
    assert RO.shrink(reps, p)[1] > 0.99


def test_text_readout_recovers_the_table():
    p, Ls = _world(9); w = _written(p, Ls)

    def reader(items):                                   # knows the table: finds the hypothesis and the question in the prompt
        out = []
        for msgs, answers in items:
            u = msgs[0]["content"] + msgs[1]["content"]; h = int(u.split("hyp ")[1][0]); q = int(answers[0].split()[0][1:])
            out.append(Ls[q][h])
        return out
    raw = RO.read_world_text(reader, w, "s"); pM, LM, rel = RO.world_model(raw)
    assert np.allclose(pM, 1 / len(p)) and all(np.allclose(a, b, atol=1e-4) for a, b in zip(LM, Ls)) and len(raw["lik"][0]) == len(RO.TEXT_TEMPLATES)
