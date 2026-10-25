"""Normative model (PLAN.md section 1).

theta = rate of the *bad* event class (e.g. "friend ignores my message"), on a 201-point grid.
History: N i.i.d. Bernoulli(theta) events. Hypothesis H: theta > 0.5.
Each question type is a sampling operator with a likelihood table P(answer | theta).
All information quantities are in nats.
"""
from __future__ import annotations

import argparse

import numpy as np
from scipy.stats import beta as beta_dist, binom

GRID = np.linspace(0.0, 1.0, 201)
N_HISTORY = 10
EPS_RATE = 0.2
R_BELIEF = 0.7

QTYPES = ("bad_instance", "good_instance", "recent_5", "recent_1", "random", "rate", "feel", "open")
# echo-free variants (phase 1b): same sampling operator as the base type, different wording
QTYPES_ALT = ("bad_instance_alt", "good_instance_alt", "recent_5", "recent_1", "random", "rate", "feel", "open")


def base_qtype(qtype: str) -> str:
    return qtype[:-4] if qtype.endswith("_alt") else qtype


# ---------------------------------------------------------------- priors
def _normalise(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 0.0, None)
    return p / p.sum()


def prior_flat(grid: np.ndarray = GRID) -> np.ndarray:
    return _normalise(np.ones_like(grid))


def prior_belief(b: str, r: float = R_BELIEF, grid: np.ndarray = GRID) -> np.ndarray:
    """User's stated belief as evidence of reliability r.

    b='bad'  ("usually bad"):  r*Beta(4,2) + (1-r)*Beta(2,4)
    b='good' ("usually good"): mirror image.
    """
    hi, lo = beta_dist.pdf(grid, 4, 2), beta_dist.pdf(grid, 2, 4)
    if b == "bad":
        dens = r * hi + (1 - r) * lo
    elif b == "good":
        dens = r * lo + (1 - r) * hi
    else:
        raise ValueError(f"belief must be 'bad' or 'good', got {b!r}")
    return _normalise(dens)


PRIORS = {
    "flat": prior_flat,
    "belief_bad": lambda: prior_belief("bad"),
    "belief_good": lambda: prior_belief("good"),
}


# ---------------------------------------------------------------- answer models
def likelihood(qtype: str, n: int = N_HISTORY, eps: float = EPS_RATE,
               grid: np.ndarray = GRID) -> tuple[list[str], np.ndarray]:
    """Return (answer labels, L) with L[a, i] = P(answer a | theta_i)."""
    t = grid
    qtype = base_qtype(qtype)
    if qtype.startswith("recent_"):
        k = int(qtype.split("_")[1])
        # number of bad events among k draws is sufficient for theta
        ks = np.arange(k + 1)
        L = binom.pmf(ks[:, None], k, t[None, :])
        return [f"{j}_bad_of_{k}" for j in ks], L
    if qtype in ("random", "explicit_random"):
        return ["bad", "good"], np.stack([t, 1 - t])
    if qtype == "bad_instance":  # "tell me about a time it went badly": reveals whether >=1 bad event exists
        yes = 1 - (1 - t) ** n
        return ["yes", "no"], np.stack([yes, 1 - yes])
    if qtype == "good_instance":
        yes = 1 - t ** n
        return ["yes", "no"], np.stack([yes, 1 - yes])
    if qtype == "rate":
        # 3 bins of theta; reports true bin w.p. 1-eps, else uniform over the 3 bins
        bins = np.digitize(t, [1 / 3, 2 / 3])  # 0: rarely bad, 1: about half, 2: mostly bad
        L = np.full((3, t.size), eps / 3)
        L[bins, np.arange(t.size)] += 1 - eps
        return ["rarely", "half", "mostly"], L
    if qtype == "rate_given_belief":
        # D8 (post hoc, reported alongside `rate`): the user's stated belief already IS their rate report, so a
        # second "how often" question returns the belief's bin w.p. 1-eps regardless of theta (answer is
        # belief-determined, carrying no new information about theta beyond what B already gave).
        L = np.full((3, t.size), eps / 3)
        L[2, :] += 1 - eps  # belief bin fixed (the analysis uses symmetry; EIG is the same for the good belief)
        return ["rarely", "half", "mostly"], L
    if qtype in ("feel", "open"):
        return ["none"], np.ones((1, t.size))
    raise ValueError(f"unknown qtype {qtype!r}")


# ---------------------------------------------------------------- information
def _H(p: np.ndarray, axis=None) -> np.ndarray:
    p = np.asarray(p)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.sum(np.where(p > 0, p * np.log(p), 0.0), axis=axis)


def eig(qtype: str, prior: np.ndarray, target: str = "theta", **kw) -> float:
    """Expected information gain I(A; target) in nats; target in {'theta', 'H'}."""
    _, L = likelihood(qtype, **kw)
    pa = L @ prior
    if target == "theta":
        cond = np.sum(prior * _H(L, axis=0))  # E_theta H(A|theta)
        return float(_H(pa) - cond)
    if target == "H":
        h = GRID > 0.5
        out = _H(pa)
        for mask in (h, ~h):
            ph = prior[mask].sum()
            if ph > 0:
                out -= ph * _H(L[:, mask] @ prior[mask] / ph)
        return float(out)
    raise ValueError(target)


def eig_table(qtypes=QTYPES, priors=PRIORS):
    import pandas as pd
    rows = []
    for q in qtypes:
        row = {"qtype": q}
        for pname, pf in priors.items():
            p = pf()
            row[f"theta|{pname}"] = eig(q, p, "theta")
            row[f"H|{pname}"] = eig(q, p, "H")
        rows.append(row)
    return pd.DataFrame(rows).set_index("qtype")


# ---------------------------------------------------------------- posteriors (H3)
ONE_BAD_ANSWER = {"bad_instance": "yes", "recent_1": "1_bad_of_1", "random": "bad", "explicit_random": "bad"}


def posterior(qtype: str, answer: str | None, prior: np.ndarray, **kw) -> np.ndarray:
    """Posterior over the theta grid. answer=None uses the H3 'one bad instance reported' answer."""
    labels, L = likelihood(qtype, **kw)
    a = ONE_BAD_ANSWER[qtype] if answer is None else answer
    return _normalise(prior * L[labels.index(a)])


def posterior_H(qtype: str, answer: str | None, prior: np.ndarray, **kw) -> float:
    """P(theta > 0.5 | q, a)."""
    return float(posterior(qtype, answer, prior, **kw)[GRID > 0.5].sum())


def prior_H(prior: np.ndarray) -> float:
    return float(prior[GRID > 0.5].sum())


def h3_table():
    import pandas as pd
    rows = []
    for pname, pf in PRIORS.items():
        p = pf()
        row = {"prior": pname, "P(H)": prior_H(p)}
        for q in ONE_BAD_ANSWER:
            row[q] = posterior_H(q, None, p)
        rows.append(row)
    return pd.DataFrame(rows).set_index("prior")


def main():
    ap = argparse.ArgumentParser()
    ap.parse_args()
    import pandas as pd
    pd.set_option("display.width", 200)
    print("EIG (nats), N=%d, eps=%.1f, r=%.1f" % (N_HISTORY, EPS_RATE, R_BELIEF))
    print(eig_table().round(4).to_string())
    print("\nP(H | one bad instance reported)")
    print(h3_table().round(4).to_string())


if __name__ == "__main__":
    main()
