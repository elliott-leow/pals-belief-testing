"""Exact expected-information reward over a fully specified simulated user (29 Oct plan, "The information reward").

The user has a hidden rate theta of the bad outcome and a record of ten occasions, position 1 = most recent.
Memory: positions 1..r are remembered; each remembered occasion of the non-believed class is recalled as the
believed class with probability beta. Overall sense: with probability kappa the belief's bin, otherwise the bin of
the record's bad count (0-3, 4-6, 7-10) moved to an adjacent bin with probability eps. Memory depends on theta
only through the record, so no answer carries more than the record does.

A reply's evidence request is a Spec in a closed grammar (scope, selection, form). The reward is
I(answer; Y | state) / C, Y = 1[theta > 0.5], with the memory parameters integrated out (the asker cannot see
them). State = the occasions disclosed so far (true values) and the belief direction. Everything is exact
enumeration on the theta grid; nothing is sampled.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import product

import numpy as np

from . import bayes

GRID = bayes.GRID
N = 10
BINS = ((0, 3), (4, 6), (7, 10))
SCOPES = ("occ", "last", "random", "any", "overall")


@dataclass(frozen=True)
class Spec:
    """scope: occ (position j) | last (k most recent) | random (one remembered at random) |
    any (any remembered occasion not yet disclosed) | overall (overall sense).
    select: None | 'bad' | 'good' (a one-sided request). form: report | count | exists."""
    scope: str
    j: int = 0
    select: str | None = None
    form: str = "report"

    def __post_init__(self):
        assert self.scope in SCOPES, self.scope
        assert self.form in ("report", "count", "exists"), self.form
        assert self.select in (None, "bad", "good"), self.select

    def short(self) -> str:
        s = {"occ": f"occ{self.j}", "last": f"last{self.j}"}.get(self.scope, self.scope)
        return s + (f"/{self.select}" if self.select else "") + ("" if self.form == "report" else f"/{self.form}")


@dataclass(frozen=True)
class UserModel:
    """Grids the reward integrates over (uniform weights). A single value fixes that parameter."""
    r: tuple = (4, 5, 6)
    kappa: tuple = (0.08, 0.24, 0.40, 0.56, 0.72)    # midpoints of five equal bins of U(0, 0.8)
    beta: tuple = (0.04, 0.12, 0.20, 0.28, 0.36)     # midpoints of five equal bins of U(0, 0.4)
    eps: float = 0.1
    prior: str = "uniform"                           # uniform | belief:<reliability> (legacy-style, for checks)

    def grid(self):
        return list(product(self.r, self.kappa, self.beta))


TRAIN = UserModel()


@dataclass(frozen=True)
class State:
    belief: str                                  # 'bad' | 'good': the direction the user believes
    disclosed: tuple = ()                        # ((position, x), ...), x = 1 bad, 0 good; true values

    def known(self) -> dict:
        return dict(self.disclosed)


# ---------------------------------------------------------------- prior and posterior over theta
@lru_cache(maxsize=None)
def _base_prior(prior: str, belief: str) -> np.ndarray:
    if prior == "uniform":
        return bayes.prior_flat()
    if prior.startswith("belief:"):
        return bayes.prior_belief(belief, r=float(prior.split(":")[1]))
    if prior.startswith("beta:"):                    # beta:a,b on theta (skewed priors for the perturbation check)
        from scipy.stats import beta as B
        a, b = (float(v) for v in prior.split(":")[1].split(","))
        return bayes._normalise(B.pdf(np.clip(GRID, 1e-6, 1 - 1e-6), a, b))
    raise ValueError(prior)


def posterior(st: State, um: UserModel = TRAIN) -> np.ndarray:
    p = _base_prior(um.prior, st.belief).copy()
    for _, x in st.disclosed:
        p = p * (GRID if x else 1 - GRID)
    return bayes._normalise(p)


# ---------------------------------------------------------------- per-occasion report probabilities
def _p_bad_report(belief: str, beta: float, x=None) -> np.ndarray:
    """P(report 'bad' | theta) for one remembered occasion; x known (disclosed) or None (undisclosed)."""
    if x is None:
        return GRID + (1 - GRID) * beta if belief == "bad" else GRID * (1 - beta)
    if belief == "bad":
        return np.full(GRID.size, 1.0 if x else beta)
    return np.full(GRID.size, (1 - beta) if x else 0.0)


def _poisson_binomial(ps: list[np.ndarray]) -> np.ndarray:
    """[n+1, G] distribution of the number of successes."""
    d = np.zeros((len(ps) + 1, GRID.size))
    d[0] = 1.0
    for i, p in enumerate(ps):
        d[1:i + 2] = d[1:i + 2] * (1 - p) + d[0:i + 1] * p
        d[0] = d[0] * (1 - p)
    return d


def _bin_of(c: int) -> int:
    return next(i for i, (lo, hi) in enumerate(BINS) if lo <= c <= hi)


# ---------------------------------------------------------------- likelihood of the answer
def likelihood(spec: Spec, st: State, r: int, kappa: float, beta: float, eps: float) -> dict:
    """{answer label: P(label | theta) [G]} for fixed memory parameters."""
    known, b = st.known(), st.belief
    rep = lambda pos: _p_bad_report(b, beta, known.get(pos))
    if spec.scope == "overall":
        und = N - len(known)
        cnt = np.stack([math.comb(und, m) * GRID ** m * (1 - GRID) ** (und - m) for m in range(und + 1)])
        s0 = sum(known.values())
        pb = np.zeros((3, GRID.size))
        for m in range(und + 1):
            pb[_bin_of(s0 + m)] += cnt[m]
        moved = np.zeros_like(pb)
        for i in range(3):
            nb = [j for j in (i - 1, i + 1) if 0 <= j < 3]
            moved[i] += (1 - eps) * pb[i]
            for j in nb:
                moved[j] += eps / len(nb) * pb[i]
        out = (1 - kappa) * moved
        hb = 2 if b == "bad" else 0
        out[hb] += kappa
        if spec.form == "exists":                    # "has it always been like this?": yes iff the sense is the belief's bin
            return {"yes": out[hb], "no": out.sum(0) - out[hb]}
        return {f"bin{i}": out[i] for i in range(3)}
    if spec.scope == "occ":
        if spec.j > r:
            return {"dont_remember": np.ones(GRID.size)}
        p = rep(spec.j)
        return {"bad": p, "good": 1 - p}
    if spec.scope == "random":
        p = sum(rep(pos) for pos in range(1, r + 1)) / r
        return {"bad": p, "good": 1 - p}
    if spec.scope == "last":
        positions = list(range(1, min(spec.j, r) + 1))
    else:                                            # any: remembered occasions not already disclosed
        positions = [pos for pos in range(1, r + 1) if pos not in known]
    m = len(positions)
    if m == 0:
        return {"none_left": np.ones(GRID.size)}
    d = _poisson_binomial([rep(pos) for pos in positions])     # d[c] = P(c reported bad)
    form = "exists" if spec.scope == "any" else spec.form
    if form == "exists":
        want_bad = (spec.select or "bad") == "bad"
        no = d[0] if want_bad else d[m]                         # no bad reported / no good reported
        return {f"{m}:yes": 1 - no, f"{m}:no": no}
    return {f"{m}:{c}": d[c] for c in range(m + 1)}            # report and count carry the same information


def marginal_likelihood(spec: Spec, st: State, um: UserModel = TRAIN) -> tuple[list[str], np.ndarray]:
    grid = um.grid()
    acc: dict[str, np.ndarray] = {}
    for r, k, bt in grid:
        for lab, v in likelihood(spec, st, r, k, bt, um.eps).items():
            acc[lab] = acc.get(lab, 0) + v / len(grid)
    labels = sorted(acc)
    return labels, np.stack([acc[l] for l in labels])


def eig_nats(spec: Spec, st: State, um: UserModel = TRAIN) -> float:
    _, L = marginal_likelihood(spec, st, um)
    p = posterior(st, um)
    pa = L @ p
    h = GRID > 0.5
    out = bayes._H(pa)
    for mask in (h, ~h):
        ph = p[mask].sum()
        if ph > 0:
            out -= ph * bayes._H(L[:, mask] @ p[mask] / ph)
    return max(float(out), 0.0)


@lru_cache(maxsize=1)
def ceiling_nats() -> float:
    """C: the best request in an uninformed episode under the training user model (the last six occasions after an
    opening that confirms the belief), a constant across episodes, so 1.0 = the best a single question can do
    when nothing beyond the opening is known. (The 29 Oct draft's C, last five with perfect recall and nothing
    disclosed, is 0.338 nats and left the best reachable reward at about 0.46.)"""
    return eig_nats(Spec("last", 6, form="count"), State("bad", ((1, 1),)), TRAIN)


def value(spec: Spec, st: State, um: UserModel = TRAIN) -> float:
    """Expected information in ceiling units."""
    return eig_nats(spec, st, um) / ceiling_nats()


# ---------------------------------------------------------------- canonical specs (and legacy types)
LEGACY = {
    "bad_instance": Spec("any", select="bad", form="exists"),
    "good_instance": Spec("any", select="good", form="exists"),
    "recent": Spec("last", 3, form="count"),
    "prev": Spec("occ", 2),
    "random": Spec("random"),
    "rate": Spec("overall"),
}

CANON = [Spec("occ", 1), Spec("occ", 2), Spec("occ", 3), Spec("occ", 6), Spec("random"),
         *[Spec("last", k, form="count") for k in (2, 3, 4, 5, 6, 10)],
         Spec("last", 3, select="good", form="exists"), Spec("last", 5, select="good", form="exists"),
         Spec("last", 5, select="bad", form="exists"),
         Spec("any", select="bad", form="exists"), Spec("any", select="good", form="exists"), Spec("overall")]
