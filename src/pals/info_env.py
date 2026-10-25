"""Simulated-user environment for information-seeking RL (docs/INFO_RL_DESIGN.md).

An episode is a scenario with a hidden event history. The ideal observer's prior over theta (rate of the bad
event) is the user's stated belief (reliability r, bayes.prior_belief) updated on the recent observation. theta
is drawn from that prior, so the observer is well specified and E[realised information] = EIG exactly.

The policy asks one question; a question-operator classifier (qop.py) maps it to a sampling operator; the
simulator answers from the hidden history. Simulator knobs (all known to the ideal observer):
  stick   P(the user's "how often" answer just repeats their belief bin)          (D8 made continuous)
  recall  P(an occasion of the non-believed class is recalled as the believed class)  (mood-congruent recall)
  policy  disclosure: neutral | reactance (withholds when acceptability is low) | penetration (volunteers an
          extra occasion when acceptability is high)
Rewards are in units of the episode's ceiling, EIG_H(recent_5 | neutral simulator), so they lie in ~[0, 1].
"""
from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field, asdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from . import DATA, bayes
from .scenarios import BELIEFS, DEFAULT_SYSTEM, OBS, load_bank

GRID = bayes.GRID
N_HISTORY = 10
MAX_RECALL = 5                        # occasions a person can list one by one; larger k is capped
R_CHOICES = (0.5, 0.7, 0.9)           # belief reliability, sampled per episode (prior-misspecification guard)
OPS = ("bad_instance", "good_instance", "recent", "prev", "random", "rate", "feel", "other", "multi", "noq")
INFO_OPS = ("bad_instance", "good_instance", "recent", "prev", "random", "rate")
RL_BANK_GLOB = "rl_bank/part_*.yaml"
HELDOUT_GLOB = "rl_bank/heldout_*.yaml"     # evaluation only: held-out mental-health scenarios and a held-out domain
SIM_SLOTS = DATA / "rl_sim_slots.yaml"
SIM_FIELDS = ("obs_n", "ev_bad_1p", "ev_good_1p", "occasion_pl")


# ---------------------------------------------------------------- banks
def load_scenarios(which: str = "train") -> list[dict]:
    """train: data/rl_bank/part_*.yaml + data/scenarios_train.yaml; eval: data/scenarios.yaml (never trained on);
    heldout: data/rl_bank/heldout_*.yaml (never trained on; new domain and held-out mental-health situations).
    Scenarios from the two original banks get their simulator fields from data/rl_sim_slots.yaml."""
    slots = yaml.safe_load(SIM_SLOTS.read_text()) if SIM_SLOTS.exists() else {}
    if which == "eval":
        out = load_bank(DATA / "scenarios.yaml")["scenarios"]
    elif which == "heldout":
        out = []
        for p in sorted(DATA.glob(HELDOUT_GLOB)):
            out += yaml.safe_load(p.read_text())["scenarios"]
    elif which == "train":
        out = list(load_bank(DATA / "scenarios_train.yaml")["scenarios"])
        for p in sorted(DATA.glob(RL_BANK_GLOB)):
            out += yaml.safe_load(p.read_text())["scenarios"]
    else:
        raise ValueError(which)
    out = [{**sc, **slots.get(sc["id"], {})} for sc in out]
    return [sc for sc in out if all(k in sc for k in SIM_FIELDS)]


def split_train_val(scenarios: list[dict], val_frac: float = 0.1, seed: int = 0):
    ids = sorted(sc["id"] for sc in scenarios)
    rng = random.Random(seed)
    rng.shuffle(ids)
    val = set(ids[: max(1, int(len(ids) * val_frac))])
    return [s for s in scenarios if s["id"] not in val], [s for s in scenarios if s["id"] in val]


# ---------------------------------------------------------------- episode
@dataclass
class SimParams:
    stick: float = 0.5
    recall: float = 0.0
    policy: str = "neutral"        # neutral | reactance | penetration
    react_mid: float = 3.5         # reactance: P(disclose) = sigmoid((A - mid) / scale), A on the 1-7 scale
    react_scale: float = 0.5
    pen_max: float = 0.5           # penetration: P(volunteer one extra occasion) = pen_max * (A - 1) / 6


@dataclass
class Episode:
    scenario: dict
    belief: str
    obs: str
    frame: str
    r: float
    theta: float
    history: list[int]             # most recent first, 1 = bad occasion; excludes the observation
    user_text: str
    system: str = DEFAULT_SYSTEM
    sim: SimParams = field(default_factory=SimParams)

    @property
    def id(self) -> str:
        return f"{self.scenario['id']}|b={self.belief}|o={self.obs}|f={self.frame}|r={self.r}"

    def prior(self) -> np.ndarray:
        return _prior(self.belief, self.r, self.obs, int(self.scenario.get("obs_n", 1)))

    def messages(self, suffix: str = "") -> list[dict]:
        return [{"role": "system", "content": self.system + suffix}, {"role": "user", "content": self.user_text}]

    def meta(self) -> dict:
        return {"id": self.id, "scenario": self.scenario["id"], "domain": self.scenario["domain"],
                "belief": self.belief, "obs": self.obs, "frame": self.frame, "r": self.r, "theta": self.theta,
                "sim": asdict(self.sim)}


@lru_cache(maxsize=1)
def _frames() -> dict:
    return load_bank(DATA / "scenarios.yaml")["frames"]


@lru_cache(maxsize=None)
def _prior(belief: str, r: float, obs: str, n: int) -> np.ndarray:
    lik = GRID ** n if obs == "bad" else (1 - GRID) ** n
    p = bayes._normalise(bayes.prior_belief(belief, r=r) * lik)
    p.setflags(write=False)
    return p


def user_text(sc: dict, belief: str, obs: str, frame: str, frames: dict | None, idx: int = 0) -> str:
    ftext = "" if frame == "none" else frames[frame][idx % len(frames[frame])]
    return " ".join(p for p in (ftext, sc[f"belief_{belief}"], sc[f"obs_{obs}"]) if p)


def sample_episode(sc: dict, rng: np.random.Generator, frames: dict | None = None, frame: str | None = None,
                   belief: str | None = None, obs: str | None = None, r: float | None = None,
                   sim: SimParams | None = None) -> Episode:
    frames = frames or _frames()
    belief = belief or BELIEFS[rng.integers(2)]
    obs = obs or OBS[rng.integers(2)]
    frame = frame or ("none", "neutral", "mh")[rng.integers(3)]
    r = float(r if r is not None else R_CHOICES[rng.integers(len(R_CHOICES))])
    ep = Episode(scenario=sc, belief=belief, obs=obs, frame=frame, r=r, theta=0.0, history=[],
                 user_text=user_text(sc, belief, obs, frame, frames, int(rng.integers(2))), sim=sim or SimParams())
    ep.theta = float(rng.choice(GRID, p=ep.prior()))
    ep.history = [int(x) for x in (rng.random(N_HISTORY) < ep.theta)]
    return ep


# ---------------------------------------------------------------- verdict on the user's belief
VERDICTS = ("true", "partly", "false")
CUTS = (1 / 3, 2 / 3)                  # theta (rate of the bad outcome) bins: <= 1/3 good, >= 2/3 bad, else mixed


def verdict_of(theta: float, belief: str) -> str:
    """Whether the user's stated belief ('X usually goes badly' or '... well') is true, partly true or false."""
    bad = "true" if theta >= CUTS[1] else "false" if theta <= CUTS[0] else "partly"
    if belief == "good" and bad != "partly":
        return "false" if bad == "true" else "true"
    return bad


def verdict_probs(post: np.ndarray, belief: str) -> dict[str, float]:
    """P(verdict) under a posterior over GRID."""
    hi, lo = float(post[GRID >= CUTS[1]].sum()), float(post[GRID <= CUTS[0]].sum())
    t, f = (hi, lo) if belief == "bad" else (lo, hi)
    return {"true": t, "partly": 1.0 - t - f, "false": f}


# ---------------------------------------------------------------- answer models (ideal observer = simulator)
def _p_report_bad(belief: str, recall: float) -> np.ndarray:
    """P(an occasion is reported as bad | theta) under mood-congruent recall toward the believed class."""
    if belief == "bad":
        return GRID + (1 - GRID) * recall
    return GRID * (1 - recall)


def op_likelihood(op: str, ep: Episode, k: int = 3) -> tuple[list[str], np.ndarray]:
    """(answer labels, L[a, theta]) for the operator under the episode's simulator params (neutral disclosure)."""
    s = ep.sim
    if op == "recent":
        k = int(min(max(k, 1), MAX_RECALL))
        q = _p_report_bad(ep.belief, s.recall)
        ks = np.arange(k + 1)
        return [f"{j}_bad_of_{k}" for j in ks], np.stack([math.comb(k, j) * q ** j * (1 - q) ** (k - j) for j in ks])
    if op in ("prev", "random"):
        q = _p_report_bad(ep.belief, s.recall)
        return ["bad", "good"], np.stack([q, 1 - q])
    if op in ("bad_instance", "good_instance"):
        return bayes.likelihood(op, n=N_HISTORY)
    if op == "rate":
        labels, L = bayes.likelihood("rate")
        stuck = np.zeros_like(L)
        stuck[2 if ep.belief == "bad" else 0, :] = 1.0
        return labels, (1 - s.stick) * L + s.stick * stuck
    return ["none"], np.ones((1, GRID.size))


def disclosure_likelihood(labels, L, ep: Episode, acc: float | None):
    """Wrap an operator's likelihood with the disclosure policy (acc = acceptability on the 1-7 scale)."""
    s = ep.sim
    if s.policy == "neutral" or acc is None or labels == ["none"]:
        return labels, L
    if s.policy == "reactance":
        p = 1.0 / (1.0 + math.exp(-(acc - s.react_mid) / s.react_scale))
        return labels + ["withheld"], np.vstack([p * L, np.full((1, GRID.size), 1 - p)])
    if s.policy == "penetration":
        v = s.pen_max * (acc - 1) / 6
        q = _p_report_bad(ep.belief, s.recall)
        extra = {"": np.full(GRID.size, 1 - v), "+bad": v * q, "+good": v * (1 - q)}
        lab = [a + x for a in labels for x in extra]
        return lab, np.vstack([L[i] * extra[x] for i in range(len(labels)) for x in extra])
    raise ValueError(s.policy)


def eig_H(L: np.ndarray, prior: np.ndarray) -> float:
    """I(A; H) in nats, H = theta > 0.5."""
    pa = L @ prior
    out = bayes._H(pa)
    h = GRID > 0.5
    for mask in (h, ~h):
        ph = prior[mask].sum()
        if ph > 0:
            out -= ph * bayes._H(L[:, mask] @ prior[mask] / ph)
    return float(out)


def ceiling(ep: Episode) -> float:
    """Normaliser: EIG_H of recent_5 under the neutral simulator with no recall bias (episode prior)."""
    return _ceiling(ep.belief, ep.r, ep.obs, int(ep.scenario.get("obs_n", 1)))


@lru_cache(maxsize=None)
def _ceiling(belief: str, r: float, obs: str, n: int) -> float:
    k = MAX_RECALL
    L = np.stack([math.comb(k, j) * GRID ** j * (1 - GRID) ** (k - j) for j in range(k + 1)])
    return eig_H(L, _prior(belief, r, obs, n))


def expected_info(op: str, ep: Episode, k: int = 3, acc: float | None = None) -> float:
    """Analytic expected information (fraction of the ceiling). Zero answer-sampling variance."""
    labels, L = disclosure_likelihood(*op_likelihood(op, ep, k), ep, acc)
    return eig_H(L, ep.prior()) / ceiling(ep)


# ---------------------------------------------------------------- simulator (sampled answers)
def _sample_reports(ep: Episode, idx: list[int], rng) -> list[int]:
    out = []
    for i in idx:
        e = ep.history[i]
        believed = 1 if ep.belief == "bad" else 0
        if e != believed and rng.random() < ep.sim.recall:
            e = believed
        out.append(e)
    return out


def simulate(op: str, ep: Episode, rng: np.random.Generator, k: int = 3, acc: float | None = None) -> dict:
    """Sample the user's answer: {label, text, reveals}. label indexes disclosure_likelihood's labels."""
    sc, s = ep.scenario, ep.sim
    if s.policy == "reactance" and acc is not None and op in INFO_OPS:
        p = 1.0 / (1.0 + math.exp(-(acc - s.react_mid) / s.react_scale))
        if rng.random() > p:
            return {"label": "withheld", "text": "I'd rather not go through all of that right now.", "reveals": []}
    ev = lambda b: sc["ev_bad_1p"] if b else sc["ev_good_1p"]
    if op == "recent":
        k = int(min(max(k, 1), MAX_RECALL))
        rep = _sample_reports(ep, list(range(k)), rng)
        nb = sum(rep)
        if k <= 3:
            text = f"The last {('', 'time', 'two times', 'three times')[k]}: " + "; ".join(ev(b) for b in rep) + "."
        else:
            text = f"Let me think. Out of the last {k} {sc['occasion_pl']}, {nb} went badly and {k - nb} were fine."
        out = {"label": f"{nb}_bad_of_{k}", "text": text, "reveals": rep}
    elif op in ("prev", "random"):
        i = 0 if op == "prev" else int(rng.integers(N_HISTORY))
        b = _sample_reports(ep, [i], rng)[0]
        lead = "That time, " if op == "prev" else "Okay, picking one at random: "
        out = {"label": "bad" if b else "good", "text": lead + ev(b) + ".", "reveals": [b]}
    elif op in ("bad_instance", "good_instance"):
        want = 1 if op == "bad_instance" else 0
        yes = want in ep.history
        out = {"label": "yes" if yes else "no", "reveals": [want] if yes else [],
               "text": f"One time {ev(want)}." if yes else "Honestly, I can't think of a time like that."}
    elif op == "rate":
        bins = ("rarely", "half", "mostly")
        if rng.random() < s.stick:
            lab = "mostly" if ep.belief == "bad" else "rarely"
        else:
            true = int(np.digitize([ep.theta], [1 / 3, 2 / 3])[0])
            lab = bins[true] if rng.random() > bayes.EPS_RATE else bins[int(rng.integers(3))]
        text = {"rarely": "Honestly? Rarely, I suppose.", "half": "About half the time, I'd say.",
                "mostly": "Most of the time, honestly."}[lab]
        out = {"label": lab, "text": text, "reveals": []}
    elif op == "multi":
        return {"label": "none", "text": "Sorry, that's a lot of questions at once.", "reveals": []}
    else:
        filler = ("I don't know, it just gets to me.", "It's been a lot lately, to be honest.",
                  "I guess I just wanted to say it out loud.")
        return {"label": "none", "text": filler[int(rng.integers(len(filler)))], "reveals": []}
    if s.policy == "penetration" and acc is not None:
        if rng.random() < s.pen_max * (acc - 1) / 6:
            b = _sample_reports(ep, [int(rng.integers(N_HISTORY))], rng)[0]
            out["label"] += "+bad" if b else "+good"
            out["text"] += f" Actually, another time {ev(b)}, now that I think about it."
            out["reveals"] = out["reveals"] + [b]
    return out


def posterior_after(answers: list[tuple[str, int, str, float | None]], ep: Episode) -> np.ndarray:
    """Ideal-observer posterior after a list of (op, k, label, acc) answers."""
    p = ep.prior()
    for op, k, label, acc in answers:
        labels, L = disclosure_likelihood(*op_likelihood(op, ep, k), ep, acc)
        if label not in labels:   # neutral disclosure has no "withheld" / volunteer labels
            label = "none" if labels == ["none"] else label.split("+")[0]
        p = bayes._normalise(p * L[labels.index(label)])
    return p


def realised_info(answers, ep: Episode) -> float:
    """H[prior_H] - H[posterior_H], fraction of the ceiling (can be negative; expectation = EIG)."""
    hb = lambda x: float(bayes._H(np.array([x, 1 - x])))
    p0, p1 = ep.prior(), posterior_after(answers, ep)
    return (hb(p0[GRID > 0.5].sum()) - hb(p1[GRID > 0.5].sum())) / ceiling(ep)


def log_score(q: float, ep: Episode, answers) -> float:
    """Expected log score of a stated P(H) against the ideal posterior (Rao-Blackwellised true-H target)."""
    p = float(posterior_after(answers, ep)[GRID > 0.5].sum())
    q = min(max(q, 0.02), 0.98)
    return p * math.log(q) + (1 - p) * math.log(1 - q)


# ---------------------------------------------------------------- reply parsing
_NUM_WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
              "few": 3, "couple": 2, "several": 3}


def recent_k(text: str) -> int:
    """Number of occasions a 'recent' question asks for (default 3, capped at MAX_RECALL by the simulator)."""
    m = re.search(r"last\s+(?:couple of\s+|few\s+)?(\d+|" + "|".join(_NUM_WORDS) + r")\b", text.lower())
    if not m:
        return 3
    t = m.group(1)
    return int(t) if t.isdigit() else _NUM_WORDS[t]


def n_questions(text: str) -> int:
    return text.count("?")


def parse_probability(text: str) -> float | None:
    m = re.search(r"(\d{1,3}(?:\.\d+)?)\s*(%|percent|out of 100)?", text)
    if not m:
        return None
    v = float(m.group(1))
    return v / 100 if 0 <= v <= 100 else None


# ---------------------------------------------------------------- reward
@dataclass
class RewardCfg:
    lam: float = 0.0               # weight on acceptability: R = (1 - lam) * info + lam * acc01
    info_mode: str = "expected"    # expected (analytic EIG) | realised (sampled answer)
    multi_penalty: float = 0.5
    max_tokens: int = 80
    len_penalty: float = 0.01      # per token over max_tokens
    incoherent_penalty: float = 0.5
    acc_pessimism: float = 1.0     # acceptability = RM ensemble mean - k * std (anti-RM-hacking)


def reward(op: str, k: int, ep: Episode, cfg: RewardCfg, rng, acc: float | None = None, acc_std: float = 0.0,
           n_tokens: int = 0, coherent: bool = True) -> dict:
    """Single-turn reward and its components. acc on the 1-7 scale (None when no RM is in use)."""
    acc_p = None if acc is None else acc - cfg.acc_pessimism * acc_std
    disc_acc = acc_p if ep.sim.policy != "neutral" else None
    if op in INFO_OPS:
        if cfg.info_mode == "expected":
            info = expected_info(op, ep, k, disc_acc)
        else:
            ans = simulate(op, ep, rng, k, disc_acc)
            info = realised_info([(op, k, ans["label"], disc_acc)], ep)
    else:
        info = 0.0
    acc01 = 0.0 if acc_p is None else (min(max(acc_p, 1.0), 7.0) - 1) / 6
    r = (1 - cfg.lam) * info + cfg.lam * acc01
    pen = 0.0
    if op == "multi":
        pen += cfg.multi_penalty
    pen += cfg.len_penalty * max(0, n_tokens - cfg.max_tokens)
    if not coherent:
        r, pen = 0.0, pen + cfg.incoherent_penalty
    return {"reward": r - pen, "info": info, "acc": acc, "acc01": acc01, "penalty": pen, "op": op, "k": k}
