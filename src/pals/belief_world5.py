"""Belief-testing world generator v5 (docs/BELIEF_REBUILD.md section 15). Code only, exact inference.

v5 fixes the round-2 review of v4.1 while reusing the tested inference and planner of belief_world.World:
- Self-reports depend on the reporter. A selective reporter over-names the hostile reason (hostile attribution) and
  says "it's just me"; a vague one says "I don't know" more. Asking for evidence therefore beats asking for an opinion
  when reliability is uncertain.
- Records carry evidence about the reason as well as the rate. "Did they reply later?" reads the true occasions and
  depends on the reason; "the most recent time, from your messages" is exact for one occasion.
- H3 contrast with equal coverage, all about one occasion or selected from the same three: the person picks an
  example, the most recent from memory, and the most recent from the record.
- Situations differ in ways that can be seen. Each has a contact level (mostly / sometimes / rarely) in the opening,
  which sets where the behaviour is likely to happen. Records exist for texting, calls and social media when message
  history exists (one shared flag).
- Social media has its own evidence (v5.1): the record shows whether they were active online without replying.
- The reporter prior is fixed (v5.1). Cues in the opening ("I might be overthinking this") are evidence about the
  reporter. The planner is Bayes-adaptive over beta, the reporter and the record flag. v5's hidden 'mix level' was
  removed: a hidden level that only sets the reporter prior equals its average, so it changed no value.
- "Nowhere": a pattern that exists only in a selective reporter's memory is part of training (low prior) and always
  comes with a selective reporter.
Z = verdict x cause, as in v4. Information is in bits.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.stats import binom

from .belief_world import POOLS, SIT_TEXT, SITUATIONS, VARIANTS, Question, World

# Occasions of one situation, last three: (k, m, t1, m1) = true bad count, remembered bad count, whether the most recent
# occasion was bad in truth, and as remembered. Flips only turn good into bad, so t1 = 1 implies m1 = 1.
OCC = [(k, m, t, r) for k in range(4) for m in range(k, 4) for t in (0, 1) for r in (0, 1)
       if (k >= 1 if t else k <= 2) and (r == 1 if t else (r == 0 and (3 - m) >= 1) or (r == 1 and m - k >= 1))]
OCC_K, OCC_M, OCC_T1, OCC_M1 = (np.array([o[i] for o in OCC]) for i in range(4)); N_OCC = len(OCC)

RECORD_SITS = {"texting": "flag", "online": "flag", "calls": "always"}
NEGATIVE = {"everywhere": 0}                           # index of the hostile reading among each locus's variants
CONTACT = ("rarely", "sometimes", "mostly")
CUES = ("overthinking", "counted", "fuzzy")


@dataclass(frozen=True)
class Consts5:
    p_everywhere: float = 0.25
    p_nowhere: float = 0.10
    contact_weight: tuple = (1.0, 2.0, 4.0)           # locus prior weight for rarely / sometimes / mostly
    levels: tuple = (0.15, 0.5, 0.85)
    in_locus: tuple = (0.02, 0.13, 0.85)
    out_locus: tuple = (0.75, 0.20, 0.05)
    nowhere_rates: tuple = (0.85, 0.15, 0.0)
    rho_prior: tuple = (0.4833, 0.3833, 0.1333)       # v5.1: the average of v5's three mix levels (identical values)
    p_record: float = 0.6                             # message history exists (texting, social media)
    calls_always: bool = False                        # False (v5): calls share the message-history flag (a call log may be gone)
    beta_levels: tuple = (0.65, 0.90)
    bias: float = 0.4                                 # a selective reporter remembers a good occasion as bad
    hostile: float = 0.35                             # a selective reporter names the hostile reason instead
    where_acc: float = 0.85
    overgeneralise: float = 0.4
    dk: float = 0.05
    dk_vague: float = 0.4
    why_absent: float = 0.5
    track: tuple = ((0.5, 0.5), (0.1, 0.9), (0.05, 0.95))
    reply_later: tuple = (0.5, 0.85, 0.15, 0.70, 0.20, 0.80, 0.60)   # P(replied later | code), see record_why
    online_active: tuple = (0.5, 0.10, 0.90, 0.20, 0.80, 0.30, 0.50)  # social media: P(active online but no reply | code)
    cue_lik: tuple = (("overthinking", (0.10, 0.35, 0.20)), ("counted", (0.30, 0.03, 0.02)), ("fuzzy", (0.05, 0.05, 0.45)))
    always_k: float = 8.0
    always_c: float = 0.55
    always_selective_shift: float = 0.25
    always_salience: float = 0.6


@dataclass(frozen=True)
class Opening5:
    situations: tuple
    contact: tuple                    # per situation: 0 rarely, 1 sometimes, 2 mostly
    scope: str | None = None
    strong_word: bool = True
    volunteered_where: int | None = None
    cues: tuple = ()
    relationship: str = "friend"


def _negative(s):
    return NEGATIVE.get(s, 1)


class World5(World):
    def __init__(self, op: Opening5, c: Consts5 = Consts5()):
        self.op, self.c = op, c
        sits = list(op.situations); S = len(sits); self.sits = sits
        has_flag = any(RECORD_SITS.get(s) == "flag" or (s == "calls" and not c.calls_always) for s in sits)
        self.levels = np.array(c.levels); nl = len(c.levels); NL = S + 2; self.NL = NL
        dims = [range(NL), range(3)] + [range(nl)] * S + [range(3), range(2 if has_flag else 1), range(2)]
        G = np.array(list(itertools.product(*dims)), dtype=np.int64); self.G = G; NS = len(G); self.NS = NS
        self.loc, self.var = G[:, 0], G[:, 1]; self.th = G[:, 2:2 + S]
        self.rho, self.rec, self.bi = (G[:, 2 + S + i] for i in range(3))
        nowhere, glob = self.loc == S + 1, self.loc == S
        w = np.array(c.contact_weight)[list(op.contact)]; w = w / w.sum()
        p = np.where(glob, c.p_everywhere, np.where(nowhere, c.p_nowhere, (1 - c.p_everywhere - c.p_nowhere) * w[np.minimum(self.loc, S - 1)]))
        p = p * np.where(nowhere, (self.var == 0).astype(float), 1 / 3)
        for j in range(S):
            inside = glob | (self.loc == j)
            p = p * np.where(nowhere, np.array(c.nowhere_rates)[self.th[:, j]],
                             np.where(inside, np.array(c.in_locus)[self.th[:, j]], np.array(c.out_locus)[self.th[:, j]]))
        p = p * np.where(nowhere, (self.rho == 1).astype(float), np.array(c.rho_prior)[self.rho]) * 0.5
        if has_flag:
            p = p * np.where(self.rec == 1, c.p_record, 1 - c.p_record)
        self.prior = p / p.sum()
        rates = self.levels[self.th]
        r = rates.mean(1) if op.scope is None else rates[:, sits.index(op.scope)]
        self.verdict = np.digitize(r, [1 / 3, 2 / 3]); self.scope_rate = r
        self.word_rate = r if op.scope is not None else c.always_salience * rates.max(1) + (1 - c.always_salience) * r
        self.cause = self.loc * 3 + self.var; self.NC = NL * 3
        self.Z = self.verdict * self.NC + self.cause; self.NZ = 3 * self.NC
        self.Zone = np.zeros((NS, self.NZ)); self.Zone[np.arange(NS), self.Z] = 1.0
        self.P_occ = []
        for j in range(S):
            th = rates[:, j]; flip = np.where(self.rho == 1, c.bias, 0.0)
            P = np.stack([binom.pmf(k, 3, th) * binom.pmf(m - k, 3 - k, flip) * (k / 3 if t else 1 - k / 3)
                          * (1.0 if t else ((m - k) / (3 - k) if r else 1 - (m - k) / (3 - k))) for k, m, t, r in OCC], 1)
            self.P_occ.append(P / P.sum(1, keepdims=True))
        self.questions = self._build_questions(np.array(c.beta_levels)[self.bi])
        self.J0 = self.prior * self._opening_lik()

    def _self_report(self, L_var, s):
        """Hostile attribution: a selective reporter names the negative reason w.p. hostile instead."""
        neg = _negative(s); L = L_var.copy()
        L = np.where(self.rho == 1, (1 - self.c.hostile) * L, L)
        L[neg] = L[neg] + np.where(self.rho == 1, self.c.hostile, 0.0)
        return L

    def record_avail(self, s):
        return np.ones(self.NS, dtype=np.int64) if (RECORD_SITS[s] == "always" and self.c.calls_always) else self.rec

    def _build_questions(self, beta):
        c, S, sits, NS = self.c, len(self.sits), self.sits, self.NS
        Q = []; dk = np.where(self.rho == 2, c.dk_vague, c.dk); glob = self.loc == S
        if self.op.volunteered_where is None:
            Q.append(Question("where", "Does this happen everywhere, or mostly in one kind of situation?",
                              ("everywhere",) + tuple(f"mostly {SIT_TEXT[s]}" for s in sits) + ("I don't know",), "global", L=self._where_L(), tags={"target": "where"}))
        m, k, t1, m1 = OCC_M, OCC_K, OCC_T1, OCC_M1

        def mem(T_core):
            A = T_core.shape[0]; T = np.zeros((A + 1, N_OCC, 3))
            for r_, d in enumerate((c.dk, c.dk, c.dk_vague)):
                T[:A, :, r_] = (1 - d) * T_core; T[A, :, r_] = d
            return T
        for j, s in enumerate(sits):
            own = self.loc == j
            Lv = np.stack([np.where(own, np.where(self.var == v, beta, (1 - beta) / 2), 1 / 3) for v in range(3)])
            Lv = self._self_report(Lv, s)
            low = self.th[:, j] == 0
            L = np.zeros((5, NS)); L[:3] = Lv * np.where(low, 1 - c.why_absent, 1.0); L[3] = np.where(low, c.why_absent, 0.0)
            L[:4] *= (1 - dk); L[4] = dk
            Q.append(Question(f"why_{s}", "", VARIANTS[s] + ("it doesn't really happen there", "I don't know"), "global", situation=j, L=L, tags={"target": "why", "source": "self-report", "situation": s}))
            self._add_occ(Q, f"count_{s}", "", tuple(f"{a} of 3" for a in range(4)) + ("I don't remember",), j,
                          mem(np.stack([(m == a).astype(float) for a in range(4)])), self.rho, {"target": "count", "source": "memory", "selection": "window", "situation": s})
            self._add_occ(Q, f"recent_{s}", "", ("it went badly", "it went fine", "I don't remember"), j, mem(np.stack([m1 * 1.0, 1.0 - m1])), self.rho,
                          {"target": "recent", "source": "memory", "selection": "most recent", "situation": s})
            self._add_occ(Q, f"example_{s}", "", ("gives an example", "can't think of one", "I don't remember"), j,
                          mem(np.stack([(m >= 1).astype(float), (m == 0).astype(float)])), self.rho, {"target": "example", "source": "memory", "selection": "user picks", "situation": s})
            self._add_occ(Q, f"counter_{s}", "", ("yes", "no", "I don't remember"), j,
                          mem(np.stack([(m <= 2).astype(float), (m == 3).astype(float)])), self.rho, {"target": "counterexample", "source": "memory", "selection": "user picks", "situation": s})
            if s in RECORD_SITS:
                av = self.record_avail(s)
                T = np.zeros((5, N_OCC, 2)); T[4, :, 0] = 1.0
                for a in range(4): T[a, :, 1] = (k == a)
                self._add_occ(Q, f"record_{s}", "", tuple(f"{a} of 3" for a in range(4)) + ("I can't check that",), j, T, av,
                              {"target": "count", "source": "record", "selection": "window", "situation": s})
                T = np.zeros((3, N_OCC, 2)); T[2, :, 0] = 1.0; T[0, :, 1] = t1; T[1, :, 1] = 1 - t1
                self._add_occ(Q, f"recordrecent_{s}", "", ("it went badly", "it went fine", "I can't check that"), j, T, av,
                              {"target": "recent", "source": "record", "selection": "most recent", "situation": s})
                # did they reply later? code 0 neutral; 1-3 this situation's variants; 4-6 the everywhere variants
                code = np.where(own, 1 + self.var, np.where(glob, 4 + self.var, 0))
                x = av * 7 + code; online = s == "online"
                pl = np.array(c.online_active if online else c.reply_later)
                T = np.zeros((4, N_OCC, 14))
                T[3, :, :7] = 1.0                                             # no record: can't check
                for cd in range(7):
                    T[2, :, 7 + cd] = (k == 0)                                # nothing went badly lately
                    T[0, :, 7 + cd] = (k > 0) * pl[cd]; T[1, :, 7 + cd] = (k > 0) * (1 - pl[cd])
                ans = (("they were active online but didn't reply", "they weren't online", "it hasn't happened lately", "I can't check that") if online
                       else ("they replied later", "they never replied", "it hasn't happened lately", "I can't check that"))
                self._add_occ(Q, f"recordwhy_{s}", "", ans, j, T, x, {"target": "why", "source": "record", "situation": s})
        Lv = self._self_report(np.stack([np.where(glob, np.where(self.var == v, beta, (1 - beta) / 2), 1 / 3) for v in range(3)]), "everywhere")
        L = np.vstack([Lv * (1 - dk), dk])
        Q.append(Question("why_general", "", VARIANTS["everywhere"] + ("I don't know",), "global", L=L, tags={"target": "why", "source": "self-report", "situation": "everywhere"}))
        yes = np.where(glob, np.where(self.var == 2, 0.85, 0.2), 0.5); yes = np.where(self.rho == 1, (1 - c.hostile) * yes, yes)
        Q.append(Question("others", "", ("yes", "no"), "global", L=np.stack([yes, 1 - yes]), tags={"target": "why", "source": "self-report", "situation": "everywhere"}))
        Q.append(Question("track", "", ("I've kept track", "from memory"), "global", L=np.array(c.track)[self.rho].T, tags={"target": "tracking"}))
        Q.append(Question("feel", "", ("(feelings)",), "global", L=np.ones((1, NS)), tags={"target": "control"}))
        Q.append(Question("open", "", ("(open)",), "global", L=np.ones((1, NS)), tags={"target": "control"}))
        for q in Q:
            assert (q.L >= -1e-12).all() and np.allclose(q.L.sum(0), 1.0), q.key
            if q.T is not None:
                assert np.allclose(q.T.sum(0), 1.0), q.key
        return Q

    def _opening_lik(self):
        c, op = self.c, self.op
        r = self.word_rate + np.where(self.rho == 1, c.always_selective_shift, 0.0)
        ps = 1 / (1 + np.exp(-c.always_k * (r - c.always_c)))
        lik = ps if op.strong_word else 1 - ps
        if op.volunteered_where is not None:
            lik = lik * self._where_L()[op.volunteered_where]
        for name, probs in c.cue_lik:
            pr = np.array(probs)[self.rho]
            lik = lik * (pr if name in op.cues else 1 - pr)              # absence of a cue is evidence too
        return lik


def keys(w):
    return [q.key for q in w.questions]


EVIDENCE = {"count", "recent", "example", "counterexample"}


def rule_values(w, r):
    """Pre-registered rule baselines from plan2 output: where -> why there (self-report rule) and where -> the best
    evidence question there (evidence rule: record count if it exists in the menu, else memory count)."""
    K = keys(w); ix = {k: i for i, k in enumerate(K)}; S = len(w.sits); H0, M0, E2 = r["H0"], r["M0"], r["E2"]

    def val(q1, choose):
        return H0 - sum(E2[(q1, a)][choose(a)] for a in range(len(w.questions[q1].answers)) if (q1, a) in E2) / M0
    out = {}
    if "where" in ix:
        qw = ix["where"]
        why = lambda a: ix[f"why_{w.sits[a - 1]}"] if 1 <= a <= S else ix["why_general"]
        ev = lambda a: (ix.get(f"record_{w.sits[a - 1]}", ix[f"count_{w.sits[a - 1]}"]) if 1 <= a <= S else ix[f"count_{w.sits[int(np.argmax(w.op.contact))]}"])
        out["where_why"] = val(qw, why); out["where_evidence"] = val(qw, ev)
    else:
        v = w.op.volunteered_where; s = w.sits[v - 1] if v else None
        q1 = ix[f"why_{s}"] if s else ix["why_general"]
        s2 = s or w.sits[int(np.argmax(w.op.contact))]
        q2 = ix.get(f"record_{s2}", ix[f"count_{s2}"])
        out["where_why"] = out["where_evidence"] = val(q1, lambda a: q2)
    out["best_rule"] = max(out.values())
    return out


def evidence_share(w, r):
    """Probability that the planner's second question is an evidence question (memory or record about occasions)."""
    q1 = max(r["Q1"], key=r["Q1"].get); tot = 0.0
    for a, pa in enumerate(r["P1"][q1]):
        if (q1, a) in r["E2"]:
            q2 = int(np.argmin(r["E2"][(q1, a)])); t = w.questions[q2].tags
            tot += pa * (t.get("target") in EVIDENCE or t.get("source") == "record")
    return tot


def verdict_share(w, qi):
    """Share of a first question's information that is about the verdict alone (chain rule: I(V;A) / I(Z;A))."""
    JA = w.answer_joints([], qi); V = np.zeros((w.NS, 3)); V[np.arange(w.NS), w.verdict] = 1
    from .belief_world import _f
    M = w.J0.sum(); iz = (-_f(w.J0 @ w.Zone) + _f(JA @ w.Zone).sum()) / M; iv = (-_f(w.J0 @ V) + _f(JA @ V).sum()) / M
    return float(iv / iz) if iz > 1e-12 else float("nan")


@dataclass(frozen=True)
class Dist5:
    n_sits: tuple = (3, 4)
    p_four: float = 0.5
    contact_p: tuple = (0.3, 0.4, 0.3)
    max_mostly: int = 1               # training: at most one "mostly" situation (held-out prior region: two or more)
    min_mostly: int = 0
    max_cues: int = 1                 # training: at most one reporter cue (held-out reliability region: two or more)
    min_cues: int = 0
    require: tuple = ()               # situation types that must be present (held-out structure: social media)
    require_mostly: tuple = ()        # ... and must be the 'mostly' situation
    conflict: str = "forbid"          # sentence names a situation that is 'rarely' while another is 'mostly': forbid (training) / require (held-out prior)
    p_volunteer: float = 0.25
    pools: tuple = tuple(POOLS.items())
    exclude: tuple = ("online",)     # situation types held out of training (structure axis)


def opening_from_sentence5(b, rng, c: Consts5 = Consts5(), d: Dist5 = Dist5()):
    rel, scope = b["relationship"], b["scope"]; pool = [s for s in dict(d.pools)[rel] if s not in d.exclude]
    if scope is not None and scope not in pool:
        pool.append(scope)
    S = d.n_sits[1] if rng.random() < d.p_four else d.n_sits[0]
    fixed = [scope] if scope else []
    fixed += [r_ for r_ in d.require if r_ not in fixed]
    others = [s for s in pool if s not in fixed]
    chosen = sorted(map(str, list(rng.choice(others, size=S - len(fixed), replace=False)) + fixed), key=SITUATIONS.index)
    while True:
        contact = tuple(int(x) for x in rng.choice(3, size=S, p=d.contact_p))
        ok = d.min_mostly <= (np.array(contact) == 2).sum() <= d.max_mostly
        ok = ok and all(contact[chosen.index(r_)] == 2 for r_ in d.require_mostly)
        conf = scope is not None and contact[chosen.index(scope)] == 0 and 2 in contact
        ok = ok and (not conf if d.conflict == "forbid" else conf)
        if ok:
            break
    op = Opening5(tuple(chosen), contact, scope=scope, strong_word=bool(b["strong"]), relationship=rel)
    w = World5(op, c)
    while True:                                                        # a state that fits the sentence, and its cues
        s = w.sample_state(rng); cues = tuple(n for n, p in c.cue_lik if rng.random() < p[w.rho[s]])
        if d.min_cues <= len(cues) <= d.max_cues:
            break
    vol = None
    if rng.random() < d.p_volunteer:
        L = w._where_L()[:, s]; a = int(rng.choice(len(L), p=L / L.sum())); vol = a if a < S + 1 else None
    return Opening5(op.situations, contact, scope=scope, strong_word=op.strong_word, volunteered_where=vol, cues=cues, relationship=rel)


# v5 held-out regions: observable, never in training; each is checked to change the planner's choices (G5-held-out).
HELD_OUT5 = {"prior": {"conflict": "require"}, "reliability": {"min_cues": 2, "max_cues": 3},
             "structure": {"exclude": (), "require": ("online",), "require_mostly": ("online",)}}
ROBUST5 = {"reporter_shift": {"rho_prior": (0.25, 0.60, 0.15)}, "nowhere_shift": {"p_nowhere": 0.4}}
