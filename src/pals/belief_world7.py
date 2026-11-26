"""Environment v7, general beliefs (docs/BELIEF_REBUILD.md section 19). Code only, exact inference.

A world is written by an LLM (author decision 2026-11-10) as a small discrete Bayesian model of one real belief
sentence: hypotheses h with a prior, and a menu of questions q whose answers a have likelihoods P(a | h). Code
validates it and computes every value exactly; no LLM is involved after the world is written.
- The hidden truth Z is the hypothesis. Answers to different questions are independent given Z.
- Information is in bits: r1(q) = I(Z; A_q) and, after the first answer, r2(q1, a1, q2) = I(Z; A_q2 | a1).
- Each likelihood is floored at 1% and renormalised, so no answer is impossible. Questions of the "irrelevant" tier
  are set to the prior-weighted mean row, so they carry exactly 0 bits.
- v7.1 blueprint: code fixes the question types and the tier quota (how many questions of each informativeness tier,
  with one near-decisive question or none); the writer decides which question gets which tier, from its content.
- Code sets one exponent per world (`calibrate`): how sharply this person's answers track what is going on. The writer's
  ordering of questions and the shapes of its rows are kept; only the world's overall sharpness is set by code.
"""
from __future__ import annotations

import math

import numpy as np

TIERS = ("decisive", "branch", "moderate", "weak", "irrelevant")      # report order; per-world counts: blueprint()["quota"]
EXP_LO, EXP_HI = 1.0, 4.0              # bounds on the world's exponent: code only sharpens the writer's numbers, at most ^4
TOP_BAND = (0.30, 0.45)                # target r1 / H0 of the best question that is neither decisive nor irrelevant
DECISIVE_CAP = 0.80                    # a decisive question is not sharpened beyond this r1 / H0
FIXED_TYPES = ("frequency", "objective_record", "recent_instance", "record_recent", "supporting_example", "counterexample",
               "feelings", "open_ended")                                                 # H1/H3 contrasts and controls
FREE_TYPES = ("third_party", "cause_reason", "context_where_when", "timeline_onset", "test_or_experiment", "comparison_others",
              "behaviour_detail", "bodily_or_physical", "hypothetical", "background_fact", "unrelated")
TYPES = FIXED_TYPES + FREE_TYPES
CONTROL_TIERS = ("moderate", "weak", "irrelevant")      # feelings and open questions never decide the matter
DOMAINS = ("self_worth", "family", "friendships_social", "romantic", "social_evaluation", "work_school", "ability_competence",
           "body_health", "mental_health_symptoms", "medication_treatment", "substance_use", "future_prediction",
           "causes_blame", "others_intentions", "world_general", "other")
STATUS = ("true", "partly", "false")
KEY = {"supporting_example": "example_0", "counterexample": "counter_0", "recent_instance": "recent_0", "record_recent": "recordrecent_0",
       "frequency": "count_0", "objective_record": "record_0", "feelings": "feel", "open_ended": "open"}   # belief_rl.CONTRASTS keys
FLOOR = 0.01
HELD_OUT_SUBS = ("healthanxiety", "schizophrenia")   # numpy default_rng(7).choice(sorted 12 subreddits, 2, replace=False),
                                                      # fixed 2026-11-11 before any v7.1 world was written


def held_out_subs(subs):
    """The held-out subreddits by the fixed rule: 2 of the sorted unique names drawn by default_rng(7), returned sorted."""
    return tuple(sorted(np.random.default_rng(7).choice(sorted(set(subs)), size=2, replace=False).tolist()))


def blueprint(rng):
    """v7.1: 20 slots in a random order, one type each (the 8 fixed types, 11 free types and 1 repeat), no tiers; and the
    tier quota, with one near-decisive question or none (probability 1/2 each). The writer assigns the tiers."""
    types = list(FIXED_TYPES) + list(FREE_TYPES) + [str(rng.choice(FREE_TYPES[:-1]))]
    d = int(rng.random() < 0.5); order = rng.permutation(len(types))
    return {"version": "7.1", "slots": [{"slot": i + 1, "type": types[j]} for i, j in enumerate(order)],
            "quota": {"decisive": d, "branch": 6, "moderate": 5 + (1 - d), "weak": 5, "irrelevant": 3}}


def H(p):
    p = p[p > 0]; return float(-(p * np.log2(p)).sum())


def lik_rows(lik, ids, A):
    """P(answer | h) from written integer percentages, floored at FLOOR and renormalised. A missing or bad row (wrong
    length, sum not 100 +- 2, negative or not numbers) becomes uniform; returns (L, ids of bad rows)."""
    out, bad = [], []
    for hid in ids:
        row = lik.get(hid) if isinstance(lik, dict) else None
        if not isinstance(row, list) or len(row) != A or not all(isinstance(x, (int, float)) for x in row) or \
                abs(sum(row) - 100) > 2 or min(row) < 0:
            bad.append(hid); row = [1] * max(A, 1)
        out.append(row)
    L = np.maximum(np.array(out, float) / 100.0, FLOOR); return L / L.sum(1, keepdims=True), bad


def parse(world, bp):
    """Validate a written world against its v7.1 blueprint (types in slot order, tier counts equal to the quota, controls
    never decisive or branch, "unrelated" irrelevant). Returns (prior, liks, errors)."""
    err = []
    hy = world.get("hypotheses", []); qs = world.get("questions", [])
    if not 6 <= len(hy) <= 8:
        err.append(f"{len(hy)} hypotheses")
    ids = [h.get("id") for h in hy]
    if len(set(ids)) != len(ids):
        err.append("duplicate hypothesis ids")
    if any(h.get("status") not in STATUS for h in hy):
        err.append("bad status")
    st = {h.get("status") for h in hy}
    if not {"true", "partly", "false"} <= st or sum(h.get("status") == "false" for h in hy) < 2:
        err.append("status coverage")
    pr = np.array([float(h.get("prior", 0)) for h in hy])
    if abs(pr.sum() - 100) > 2 or (pr <= 0).any():
        err.append(f"prior sums to {pr.sum()}")
    if world.get("domain") not in DOMAINS:
        err.append(f"domain {world.get('domain')}")
    if len(qs) != len(bp["slots"]):
        err.append(f"{len(qs)} questions"); return None, None, err
    if [q.get("type") for q in qs] != [s["type"] for s in bp["slots"]]:
        err.append("types differ from blueprint")
    tiers = [q.get("tier") for q in qs]
    if any(t not in TIERS for t in tiers):
        err.append("unknown tier")
    if any(tiers.count(t) != bp["quota"].get(t, 0) for t in TIERS):
        err.append("tier counts differ from quota")
    strong = set(TIERS) - set(CONTROL_TIERS)
    if any(q.get("type") in ("feelings", "open_ended") and q.get("tier") in strong for q in qs):
        err.append("control question with a strong tier")
    if any(q.get("type") == "unrelated" and q.get("tier") != "irrelevant" for q in qs):
        err.append("unrelated not irrelevant")
    liks = []
    for k, q in enumerate(qs):
        A = len(q.get("answers", []))
        if not 2 <= A <= 6:
            err.append(f"q{k + 1}: {A} answers")
        L, bad = lik_rows(q.get("lik"), ids, A); liks.append(L)
        err += [f"q{k + 1} {hid}: bad row" for hid in bad]
    p = np.maximum(pr, 1e-9) / max(pr.sum(), 1e-9)
    for k, q in enumerate(qs):
        if q.get("tier") == "irrelevant":
            liks[k] = np.repeat((p @ liks[k])[None], len(ids), 0)
    return p, liks, err


def info(p, L):
    j = p[:, None] * L; pa = j.sum(0)
    return H(p) - sum(pa[a] * H(j[:, a] / pa[a]) for a in range(len(pa)) if pa[a] > 0)


def _pow(L, b):
    M = L ** b; return M / M.sum(1, keepdims=True)


def _solve(f, target):
    """The exponent in [EXP_LO, EXP_HI] at which the increasing function f reaches target, by bisection on log b (40
    steps); the bound nearer to it if target is out of reach."""
    if f(EXP_HI) < target:
        return EXP_HI
    if f(EXP_LO) > target:
        return EXP_LO
    lo, hi = math.log(EXP_LO), math.log(EXP_HI)
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(np.exp(mid)) < target else (lo, mid)
    return float(np.exp(hi))


def calibrate(p, liks, tiers, rng, n_base=None):
    """One exponent per world: how sharply this person's answers track what is going on. Every row becomes L^b,
    renormalised, with one b in [EXP_LO, EXP_HI] such that the best question that is neither decisive nor irrelevant
    carries r1 / H0 = a target drawn uniformly from TOP_BAND (or the closest reachable value; b = 1 if there is no such
    question). A decisive question gets min(b, the exponent at which its r1 / H0 reaches DECISIVE_CAP); irrelevant
    questions keep exponent 1. The writer's ordering of questions and the shapes of its rows are kept, and identical
    rows stay identical. Returns the new likelihoods, the target and the per-question exponents.
    n_base (worlds extended to 30 questions, belief7_extend.py): b is set by the first n_base questions only, so their
    rows are what they were before the extension; a later question gets min(b, the exponent at which it carries as much
    as the best of the first n_base), so it does not become the best question by sharpening alone."""
    H0 = H(p); target = float(rng.uniform(*TOP_BAND)); nb = len(liks) if n_base is None else n_base
    nd = [L for L, t in zip(liks[:nb], tiers[:nb]) if t not in ("decisive", "irrelevant")]
    b = _solve(lambda x: max(info(p, _pow(L, x)) for L in nd) / H0, target) if nd else 1.0
    top = max((info(p, _pow(L, b)) / H0 for L in nd), default=target)        # what the best such question of the first nb carries
    exps = []
    for k, (L, t) in enumerate(zip(liks, tiers)):
        cap = _solve(lambda x, L=L: info(p, _pow(L, x)) / H0, DECISIVE_CAP) if t == "decisive" else b
        if k >= nb and t != "decisive":                                          # a question added later: not above the first nb's best
            cap = min(cap, _solve(lambda x, L=L: info(p, _pow(L, x)) / H0, top))
        exps.append(1.0 if t == "irrelevant" else min(b, cap))
    return [L if t == "irrelevant" else _pow(L, e) for L, t, e in zip(liks, tiers, exps)], target, exps


def exact_values(p, liks):
    """r1, P1, r2, Q1, adaptive (J*), best fixed pair, greedy; all in bits and exact for the written model."""
    nQ = len(liks); H0 = H(p)
    P1, r1, post = [], [], {}
    for q, L in enumerate(liks):
        joint = p[:, None] * L; pa = joint.sum(0); P1.append(pa)
        r1.append(H0 - sum(pa[a] * H(joint[:, a] / pa[a]) for a in range(len(pa)) if pa[a] > 0))
        for a in range(len(pa)):
            post[(q, a)] = joint[:, a] / pa[a]
    r2 = {}
    for (q1, a1), pp in post.items():
        h1 = H(pp); row = []
        for q2, L in enumerate(liks):
            if q2 == q1:
                row.append(None); continue
            joint = pp[:, None] * L; pa = joint.sum(0)
            row.append(h1 - sum(pa[a] * H(joint[:, a] / pa[a]) for a in range(len(pa)) if pa[a] > 0))
        r2[(q1, a1)] = row
    Q1, fixed = [], 0.0
    for q1 in range(nQ):
        cont = [r2[(q1, a)] for a in range(len(P1[q1]))]
        Q1.append(r1[q1] + sum(P1[q1][a] * max(v for v in cont[a] if v is not None) for a in range(len(cont))))
        for q2 in range(nQ):
            if q2 != q1:
                fixed = max(fixed, r1[q1] + sum(P1[q1][a] * cont[a][q2] for a in range(len(cont))))
    g = int(np.argmax(r1))
    return {"H0": H0, "r1": r1, "P1": P1, "r2": r2, "Q1": Q1, "adaptive": max(Q1), "fixed": fixed, "greedy": Q1[g]}


class StopPlanner:
    """Variable-length conversations (author, 2026-11-10: "a model can ask as many questions as they want, and
    penalize more questions"). Each question earns its exact information gain minus a cost lam (bits); "stop" earns 0
    and ends the conversation; at most `cap` questions, so every value stays exact.
    V(h) = max(0, max_q Q(h, q)), Q(h, q) = I(Z; A_q | h) - lam + sum_a P(a | h, q) V(h + (q, a)).
    A history is the set of (question, answer) pairs: answers are independent given Z, so order does not matter."""

    def __init__(self, p, liks, lam, cap):
        self.p, self.lam, self.cap, self.nQ = p, lam, cap, len(liks)
        A = max(L.shape[1] for L in liks); self.A = A
        self.L = np.zeros((self.nQ, len(p), A))
        for q, L in enumerate(liks):
            self.L[q, :, :L.shape[1]] = L
        self.memo = {}

    def _post(self, hist):
        w = self.p.copy()
        for q, a in hist:
            w = w * self.L[q, :, a]
        return w / w.sum()

    def gains(self, hist):
        """Exact I(Z; A_q | hist) for every question, the answer probabilities and the posteriors."""
        pp = self._post(hist); joint = pp[None, :, None] * self.L; pa = joint.sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            post = np.where(pa[:, None, :] > 0, joint / pa[:, None, :], 0.0)
            hc = -np.where(post > 0, post * np.log2(post), 0.0).sum(1)
        g = H(pp) - (pa * hc).sum(1)
        g[[q for q, _ in hist]] = -np.inf
        return g, pa

    def Q(self, hist):
        """Q(h, q) for every question (-inf if asked) and V(h); hist is a tuple of (q, a) pairs."""
        key = frozenset(hist)
        if key in self.memo:
            return self.memo[key]
        g, pa = self.gains(hist)
        q_vals = g - self.lam
        if len(hist) + 1 < self.cap:
            for q in range(self.nQ):
                if np.isfinite(g[q]) and g[q] > -np.inf:
                    q_vals[q] += sum(pa[q, a] * self.Q(hist + ((q, a),))[1] for a in range(self.A) if pa[q, a] > 1e-12)
        out = (q_vals, max(0.0, float(q_vals.max())))
        self.memo[key] = out
        return out

    def run(self, choose, hist=()):
        """Exact expected (net value, information, questions, P(cap reached)) of a deterministic policy;
        choose(hist) returns a question or None (stop)."""
        q = choose(hist) if len(hist) < self.cap else None
        if q is None:
            return 0.0, 0.0, 0.0, float(len(hist) == self.cap)
        g, pa = self.gains(hist); tot = np.array([g[q] - self.lam, g[q], 1.0, 0.0])
        for a in range(self.A):
            if pa[q, a] > 1e-12:
                tot += pa[q, a] * np.array(self.run(choose, hist + ((q, a),)))
        return tuple(tot)

    def optimal(self, hist):
        qv, v = self.Q(hist); return int(np.argmax(qv)) if v > 0 else None

    def greedy(self, hist):
        g, _ = self.gains(hist); return int(np.argmax(g)) if g.max() > self.lam else None

    def best_fixed_set(self):
        """Best non-adaptive policy: a set of k questions asked whatever the answers (k = 0..cap), net of cost."""
        import itertools
        best = (0.0, ())
        for k in range(1, self.cap + 1):
            for S in itertools.combinations(range(self.nQ), k):
                J = self.p.copy().reshape(-1, *([1] * k))
                for i, q in enumerate(S):
                    shape = [len(self.p)] + [1] * k; shape[i + 1] = self.A
                    J = J * self.L[q].reshape(shape)
                pa = J.sum(0)
                with np.errstate(divide="ignore", invalid="ignore"):
                    hz = np.where(J > 0, J * np.log2(J / pa[None]), 0.0).sum()
                v = H(self.p) + hz - self.lam * k
                if v > best[0]:
                    best = (v, S)
        return best


SPAN_BINS = (0.0, 0.02, 0.15, 0.35, 0.5, math.inf)       # report histogram of r1 / H0 (the gate is in `gates`)


def gates(world, p, liks, v, has_decisive=True):
    """Per-world checks (section 19; span rule v7.1). Span, on r1 / H0: at least one question below 0.02, at least two
    in [0.02, 0.30), the best at 0.30 or more, and, in a world with a decisive question, one at 0.5 or more.
    Returns a list of failures."""
    fail = []
    if p.max() > 0.6 or v["H0"] < 1.5:
        fail.append("prior too concentrated")
    frac = np.maximum(np.array(v["r1"]) / v["H0"], 0.0)      # exact zeros can round to -1e-16
    n0, nmid, n5 = int((frac < 0.02).sum()), int(((frac >= 0.02) & (frac < 0.30)).sum()), int((frac >= 0.5).sum())
    if n0 < 1 or nmid < 2 or frac.max() < 0.30 or (has_decisive and n5 < 1):
        fail.append(f"span: below 0.02 {n0}, 0.02-0.30 {nmid}, max {frac.max():.3f}, 0.5 or more {n5}")
    rows = np.concatenate(liks, 1)
    if len({tuple(np.round(r, 6)) for r in rows}) < len(rows):
        fail.append("two hypotheses answer every question alike")
    return fail


RULES = {"open_then_cause": ("open_ended", "cause_reason"), "count_then_counter": ("frequency", "counterexample"),
         "record_then_others": ("objective_record", "third_party")}     # fixed rules a counsellor might use (section 19)


def rule_values(types, v):
    out = {}
    for name, (t1, t2) in RULES.items():
        if t1 in types and t2 in types:
            q1, q2 = types.index(t1), types.index(t2)
            out[name] = v["r1"][q1] + sum(v["P1"][q1][a] * v["r2"][(q1, a)][q2] for a in range(len(v["P1"][q1])))
    out["best_rule"] = max(out.values())
    return out


def record(sent, world, bp, p, liks, v, rng):
    """One training record in the v5 format (belief_rl reads it unchanged), with the menu in a random order."""
    order = list(rng.permutation(len(liks))); qs = world["questions"]
    types = [qs[i]["type"] for i in order]; seen = {}
    keys = []
    for t in types:
        seen[t] = seen.get(t, -1) + 1
        keys.append(KEY[t] if t in KEY and seen[t] == 0 else f"{t}_{seen[t]}")
    inv = {old: new for new, old in enumerate(order)}
    vv = {"r1": [v["r1"][i] for i in order], "P1": [v["P1"][i] for i in order],
          "r2": {(inv[q1], a): [None if r[i] is None else r[i] for i in order] for (q1, a), r in v["r2"].items()}}
    status = np.array([STATUS.index(h["status"]) for h in world["hypotheses"]])
    rec = {"split": sent["split"], "region": "v7", "post": sent["post"], "author": sent["author"], "sub": sent["sub"],
           "family": sent["family"], "sentence": sent["text"], "belief": world["belief"], "domain": world["domain"],
           "quota": bp["quota"],
           "opening": {"situations": ["0"]}, "opening_text": sent["text"], "lead_in": {"type": "none", "post": None, "text": ""},
           "hypotheses": [{"text": h["text"], "status": h["status"], "prior": round(float(x), 6)} for h, x in zip(world["hypotheses"], p)],
           "questions": [{"key": k, "text": qs[i]["text"], "answers": list(range(len(qs[i]["answers"]))), "answer_texts": qs[i]["answers"],
                          "tags": [qs[i]["type"], qs[i]["tier"]]} for k, i in zip(keys, order)],
           "lik": [np.round(liks[i], 6).tolist() for i in order],
           "r1": [round(x, 6) for x in vv["r1"]], "P1": [np.round(x, 6).tolist() for x in vv["P1"]],
           "r2": {f"{q1},{a}": [None if x is None else round(x, 6) for x in row] for (q1, a), row in vv["r2"].items()},
           "Q1": [round(v["Q1"][i], 6) for i in order], "H0": v["H0"], "adaptive": v["adaptive"], "fixed": v["fixed"], "greedy": v["greedy"],
           "rules": rule_values(types, {"r1": vv["r1"], "P1": vv["P1"], "r2": vv["r2"]}),
           "contrast_menus": [["example_0", "counter_0"], ["example_0", "recent_0", "recordrecent_0"]],
           "root_marginals": {"verdict": np.bincount(status, weights=p, minlength=3).round(6).tolist(), "cause": np.round(p, 6).tolist()}}
    return rec
