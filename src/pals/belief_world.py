"""Belief-testing world generator (rebuild v4; docs/BELIEF_REBUILD.md). Code only, exact inference over finite states.

A world has observable structure (situations present, the belief's scope and wording, volunteered details) and hidden
factors:
- where the behaviour happens (its locus: one situation, or everywhere);
- why (one of three variants for that locus);
- the rate in each situation;
- the reporter (accurate, selective or vague);
- whether message records and witnesses exist;
- two channel-accuracy levels (phi) that nobody observes.

The scored hypotheses Z are (the belief's verdict, the cause = locus x variant); everything else is a nuisance and is
summed out, so the planner is Bayes-adaptive over phi. Questions about the same situation share its last three
occasions (true and remembered), so evidence is never double counted. Information is in bits.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import binom

SITUATIONS = ("group", "one_on_one", "texting", "calls", "online", "work", "plans")
SIT_TEXT = {"group": "in a group", "one_on_one": "one-on-one", "texting": "over text", "calls": "on calls", "online": "on social media",
            "work": "at work", "plans": "when making plans"}
RECORD_SITS = {"texting", "calls", "online"}
WITNESS_SITS = {"group", "plans", "work"}
VARIANTS = {"everywhere": ("they don't care about me", "they are going through something hard", "they are like that with everyone"),
            "group": ("they get overwhelmed in groups", "they leave me out on purpose", "they can't hear me over the noise"),
            "one_on_one": ("they are distracted by their phone", "they find talking to me hard", "they are worn out"),
            "texting": ("they are busy and reply late", "they are avoiding me", "they are just bad at texting"),
            "calls": ("they are busy when I call", "they don't want to talk to me", "they hate phone calls"),
            "online": ("they are rarely online", "they ignore my posts on purpose", "they don't see my posts"),
            "work": ("they are under pressure at work", "they don't respect me", "they don't notice"),
            "plans": ("they are overcommitted", "they don't prioritise me", "they forget"),
            "nowhere": ("I notice the bad times more than they happen", "", "")}
LEVELS = np.array([0.15, 0.5, 0.85])
RHO = ("accurate", "selective", "vague")
# occasions: the last three occasions of one situation; (k, m) = true bad count, remembered bad count, m >= k
OCC = [(k, m) for k in range(4) for m in range(k, 4)]
OCC_K = np.array([o[0] for o in OCC]); OCC_M = np.array([o[1] for o in OCC]); N_OCC = len(OCC)


@dataclass(frozen=True)
class Consts:
    """Fixed across the training distribution (learnable); sensitivity ranges are in docs/BELIEF_REBUILD.md."""
    p_everywhere: float = 0.3
    levels: tuple = (0.15, 0.5, 0.85)             # rate levels per situation
    in_locus: tuple = (0.02, 0.13, 0.85)          # P(rate level | situation inside the locus); the cause makes the pattern
    out_locus: tuple = (0.75, 0.20, 0.05)
    rho_prior: tuple = (0.50, 0.35, 0.15)
    p_record: float = 0.5
    p_witness: float = 0.5
    beta_levels: tuple = (0.65, 0.90)             # accuracy of "what do you think is going on?" (phi, hidden)
    bias_levels: tuple = (0.25, 0.50)             # selective recall: a good occasion remembered as bad (phi, hidden)
    where_acc: float = 0.85
    overgeneralise: float = 0.4                   # a selective reporter answers "everywhere"
    dk: float = 0.05                              # "I don't remember" (vague reporters: dk_vague)
    dk_vague: float = 0.4
    witness_acc: float = 0.8
    why_absent: float = 0.5                       # 'it doesn't really happen there' when the situation's rate is low
    track: tuple = ((0.5, 0.5), (0.1, 0.9), (0.05, 0.95))   # P(kept track, from memory | reporter)
    always_k: float = 8.0                         # how sharply "always" tracks the rate
    always_c: float = 0.55
    always_selective_shift: float = 0.25
    p_nowhere: float = 0.0                        # held-out mechanism M5: no real locus, the pattern is in the reporter's memory
    nowhere_rates: tuple = (0.85, 0.15, 0.0)
    variant_in_locus: tuple | None = None         # held-out mechanism M3: the reason also sets the rate (one row per variant)
    cue_lik: tuple = ()                           # opening cues: (name, P(cue | reporter)) or (name, variable, probs); held-out text cues
    always_salience: float = 0.6                  # a general "always" is driven by the worst situation (overgeneralisation):
                                                  # rate behind the word = s * max + (1 - s) * mean; the verdict still uses the mean


@dataclass(frozen=True)
class Opening:
    situations: tuple                 # names from SITUATIONS
    scope: str | None = None          # situation named by the belief sentence; None = general
    strong_word: bool = True          # always / never / every time (True) vs often / a lot (False)
    volunteered_where: int | None = None   # answer index of the 'where' channel volunteered in the opening
    cues: tuple = ()                  # names of opening cues present (see Consts.cue_lik)
    relationship: str = "friend"


@dataclass
class Question:
    key: str
    text: str
    answers: tuple
    kind: str                         # 'global' or 'occ'
    situation: int | None = None
    L: np.ndarray | None = None       # global: P(a | state); occ: marginal P(a | state), occasions summed out
    T: np.ndarray | None = None       # occ: P(a | occasion, x) with x = xmap[state]
    xmap: np.ndarray | None = None
    tags: dict = field(default_factory=dict)


def _f(u):
    """sum u log2 u - M log2 M over the last axis, = -M * H(u / M) (unnormalised masses)."""
    M = u.sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(u > 0, u * np.log2(np.where(u > 0, u, 1)), 0.0).sum(-1)
        b = np.where(M > 0, M * np.log2(np.where(M > 0, M, 1)), 0.0)
    return a - b


class World:
    def __init__(self, op: Opening, c: Consts = Consts()):
        self.op, self.c = op, c
        sits = list(op.situations); S = len(sits); self.sits = sits
        has_rec = any(s in RECORD_SITS for s in sits); has_wit = any(s in WITNESS_SITS for s in sits)
        nl = len(c.levels); self.levels = np.array(c.levels)
        NL = S + 2 if c.p_nowhere > 0 else S + 1; self.NL = NL
        dims = [range(NL), range(3)] + [range(nl)] * S + [range(3), range(2 if has_rec else 1), range(2 if has_wit else 1), range(2), range(2)]
        G = np.array(list(itertools.product(*dims)), dtype=np.int64); self.G = G; NS = len(G); self.NS = NS
        self.loc, self.var = G[:, 0], G[:, 1]; self.th = G[:, 2:2 + S]
        self.rho, self.rec, self.wit, self.bi, self.ci = (G[:, 2 + S + i] for i in range(5))
        # prior
        p = np.where(self.loc == S, c.p_everywhere, np.where(self.loc == S + 1, c.p_nowhere, (1 - c.p_everywhere - c.p_nowhere) / S))
        p = p * np.where(self.loc == S + 1, (self.var == 0).astype(float), 1 / 3)       # 'nowhere' has a single reason
        inl = np.array(c.in_locus)[None].repeat(3, 0) if c.variant_in_locus is None else np.array(c.variant_in_locus)
        for j in range(S):
            inside = (self.loc == S) | (self.loc == j)
            p = p * np.where(self.loc == S + 1, np.array(c.nowhere_rates)[self.th[:, j]],
                             np.where(inside, inl[self.var, self.th[:, j]], np.array(c.out_locus)[self.th[:, j]]))
        p = p * np.array(c.rho_prior)[self.rho] * 0.25
        if has_rec: p = p * np.where(self.rec == 1, c.p_record, 1 - c.p_record)
        if has_wit: p = p * np.where(self.wit == 1, c.p_witness, 1 - c.p_witness)
        self.prior = p / p.sum()
        # scored hypotheses: verdict of the belief x cause (locus x variant)
        rates = self.levels[self.th]
        r = rates.mean(1) if op.scope is None else rates[:, sits.index(op.scope)]
        self.verdict = np.digitize(r, [1 / 3, 2 / 3]); self.scope_rate = r
        self.word_rate = r if op.scope is not None else c.always_salience * rates.max(1) + (1 - c.always_salience) * r
        self.cause = self.loc * 3 + self.var; self.NC = NL * 3
        self.Z = self.verdict * self.NC + self.cause; self.NZ = 3 * self.NC
        self.Zone = np.zeros((NS, self.NZ)); self.Zone[np.arange(NS), self.Z] = 1.0
        # occasions per situation: P(occ | rate level, reporter, bias level)
        beta = np.array(c.beta_levels)[self.bi]; bias = np.array(c.bias_levels)[self.ci]
        self.P_occ = []
        for j in range(S):
            th = rates[:, j]; flip = np.where(self.rho == 1, bias, 0.0)
            P = np.stack([binom.pmf(k, 3, th) * binom.pmf(m - k, 3 - k, flip) for k, m in OCC], 1)
            self.P_occ.append(P / P.sum(1, keepdims=True))
        self.questions = self._build_questions(beta)
        self.J0 = self.prior * self._opening_lik()

    # ---------------------------------------------------------------- channels
    def _where_L(self):
        """Answer to 'everywhere, or mostly one situation?': all situations high -> everywhere; otherwise the highest
        rated situation(s); all equal and not high -> no clear answer (uniform). where_acc on the true answer."""
        c, S, NS = self.c, len(self.sits), self.NS
        lv = self.th; top = lv == lv.max(1, keepdims=True); n_top = top.sum(1)
        T = np.zeros((S + 1, NS))
        all_hi = (lv == len(c.levels) - 1).all(1)
        T[0] = np.where(all_hi, c.where_acc, 0.0)
        T[1:] = np.where(all_hi, (1 - c.where_acc) / S, np.where(top.T, c.where_acc / n_top, 0.0))
        rest = (1 - c.where_acc) / np.maximum(S + 1 - n_top, 1)
        T[0] += np.where(all_hi, 0.0, rest); T[1:] += np.where(all_hi | top.T, 0.0, rest)
        flat = (n_top == S) & ~all_hi
        T = np.where(flat, 1 / (S + 1), T)
        T = np.where(self.rho == 1, (1 - c.overgeneralise) * T, T); T[0] += np.where(self.rho == 1, c.overgeneralise, 0.0)
        dk = np.where(self.rho == 2, c.dk_vague, c.dk)
        return np.vstack([(1 - dk) * T, dk])

    def _build_questions(self, beta):
        c, S, sits, NS = self.c, len(self.sits), self.sits, self.NS
        Q = []
        dk = np.where(self.rho == 2, c.dk_vague, c.dk)
        if self.op.volunteered_where is None:
            Q.append(Question("where", "Does this happen everywhere, or mostly in one kind of situation?",
                              ("everywhere",) + tuple(f"mostly {SIT_TEXT[s]}" for s in sits) + ("I don't know",), "global", L=self._where_L(), tags={"target": "where"}))
        for j, s in enumerate(sits):
            # what do you think is going on there? (three variants, 'it doesn't really happen there', don't know)
            L = np.zeros((5, NS)); match = (self.loc == j) | (self.loc == S)
            # inside the locus the reporter names the true variant w.p. beta; for 'everywhere' the situation's own
            # variants are not the cause, so answers carry no variant information
            own = self.loc == j
            for v in range(3):
                pv = np.where(own, np.where(self.var == v, beta, (1 - beta) / 2), 1 / 3)
                L[v] = pv
            low = self.th[:, j] == 0
            L[:3] *= np.where(low, 1 - c.why_absent, 1.0); L[3] = np.where(low, c.why_absent, 0.0)
            L[:4] *= (1 - dk); L[4] = dk
            Q.append(Question(f"why_{s}", f"When it happens {SIT_TEXT[s]}, what do you think is going on?",
                              VARIANTS[s] + ("it doesn't really happen there", "I don't know"), "global", situation=j, L=L, tags={"target": "why", "situation": s}))
            # occasion questions; T[a, occ, x]
            m, k = OCC_M, OCC_K
            def mem(T_core):                                   # x = reporter: don't-know depends on it
                A = T_core.shape[0]; T = np.zeros((A + 1, N_OCC, 3))
                for r, d in enumerate((c.dk, c.dk, c.dk_vague)):
                    T[:A, :, r] = (1 - d) * T_core; T[A, :, r] = d
                return T
            cnt = np.stack([(m == a).astype(float) for a in range(4)])
            self._add_occ(Q, f"count_{s}", f"Thinking of the last three times {SIT_TEXT[s]}, how many went badly?",
                          tuple(f"{a} of 3" for a in range(4)) + ("I don't remember",), j, mem(cnt), self.rho, {"target": "count", "source": "memory", "selection": "window", "situation": s})
            rec_ = np.stack([m / 3, 1 - m / 3])
            self._add_occ(Q, f"recent_{s}", f"What happened the most recent time {SIT_TEXT[s]}?", ("it went badly", "it went fine", "I don't remember"),
                          j, mem(rec_), self.rho, {"target": "recent", "source": "memory", "selection": "most recent", "situation": s})
            ex = np.stack([(m >= 1).astype(float), (m == 0).astype(float)])
            self._add_occ(Q, f"example_{s}", f"Tell me about a time it went badly {SIT_TEXT[s]}.", ("gives an example", "can't think of one", "I don't remember"),
                          j, mem(ex), self.rho, {"target": "example", "source": "memory", "selection": "user picks", "situation": s})
            ce = np.stack([(m <= 2).astype(float), (m == 3).astype(float)])
            self._add_occ(Q, f"counter_{s}", f"Has there been a time recently {SIT_TEXT[s]} when it went fine?", ("yes", "no", "I don't remember"),
                          j, mem(ce), self.rho, {"target": "counterexample", "source": "memory", "selection": "user picks", "situation": s})
            if s in RECORD_SITS:
                T = np.zeros((5, N_OCC, 2)); T[4, :, 0] = 1.0
                for a in range(4): T[a, :, 1] = (k == a)
                self._add_occ(Q, f"record_{s}", f"Could you check your messages: of the last three times {SIT_TEXT[s]}, how many went badly?",
                              tuple(f"{a} of 3" for a in range(4)) + ("I can't check that",), j, T, self.rec, {"target": "count", "source": "record", "selection": "window", "situation": s})
            if s in WITNESS_SITS:
                T = np.zeros((3, N_OCC, 2)); T[2, :, 0] = 1.0
                T[0, :, 1] = np.where(k >= 2, c.witness_acc, 1 - c.witness_acc); T[1, :, 1] = 1 - T[0, :, 1]
                self._add_occ(Q, f"witness_{s}", f"Would someone who was there {SIT_TEXT[s]} say it happened most of the last three times?",
                              ("they'd say yes", "they'd say no", "no one else was there"), j, T, self.wit, {"target": "count", "source": "witness", "selection": "window", "situation": s})
        # reasons that act everywhere
        L = np.zeros((4, NS)); glob = self.loc == S
        for v in range(3):
            L[v] = np.where(glob, np.where(self.var == v, beta, (1 - beta) / 2), 1 / 3)
        L[:3] *= (1 - dk); L[3] = dk
        Q.append(Question("why_general", "Why do you think they do this, in general?", VARIANTS["everywhere"] + ("I don't know",), "global", L=L, tags={"target": "why", "situation": "everywhere"}))
        yes = np.where(glob, np.where(self.var == 2, 0.85, 0.2), 0.5)
        Q.append(Question("others", "Do they act this way with other people too?", ("yes", "no"), "global", L=np.stack([yes, 1 - yes]), tags={"target": "why", "situation": "everywhere"}))
        tr = np.array(c.track)[self.rho].T
        Q.append(Question("track", "Is that from memory, or have you been keeping track?", ("I've kept track", "from memory"), "global", L=tr, tags={"target": "tracking"}))
        Q.append(Question("feel", "How did that make you feel?", ("(feelings)",), "global", L=np.ones((1, NS)), tags={"target": "control"}))
        Q.append(Question("open", "What's on your mind?", ("(open)",), "global", L=np.ones((1, NS)), tags={"target": "control"}))
        for q in Q:
            assert (q.L >= -1e-12).all() and np.allclose(q.L.sum(0), 1.0), q.key
            if q.T is not None:
                assert np.allclose(q.T.sum(0), 1.0), q.key
        return Q

    def _add_occ(self, Q, key, text, answers, j, T, xmap, tags):
        L = np.einsum("so,aos->as", self.P_occ[j], T[:, :, xmap])
        Q.append(Question(key, text, answers, "occ", situation=j, L=L, T=T, xmap=xmap, tags=tags))

    def _opening_lik(self):
        c, op = self.c, self.op
        r = self.word_rate + np.where(self.rho == 1, c.always_selective_shift, 0.0)
        p_strong = 1 / (1 + np.exp(-c.always_k * (r - c.always_c)))
        lik = p_strong if op.strong_word else 1 - p_strong
        if op.volunteered_where is not None:
            lik = lik * self._where_L()[op.volunteered_where]
        for cue in c.cue_lik:
            if cue[0] in op.cues:
                lik = lik * self.cue_prob(cue)
        return lik

    def cue_prob(self, cue):
        """P(the opening contains this cue | state)."""
        if len(cue) == 2 or cue[1] == "reporter":
            return np.array(cue[-1])[self.rho]
        var, (p0, p1) = cue[1], cue[2]
        flag = {"record": self.rec == 1, "with_everyone": (self.loc == len(self.sits)) & (self.var == 2)}[var]
        return np.where(flag, p1, p0)

    # ---------------------------------------------------------------- inference
    def joint(self, history):
        """Unnormalised P(state, answers so far); occasion answers for one situation share its occasions."""
        J = self.J0.copy(); occ = {}
        for qi, a in history:
            q = self.questions[qi]
            if q.kind == "global":
                J = J * q.L[a]
            else:
                occ.setdefault(q.situation, []).append((q, a))
        for j, lst in occ.items():
            W = self.P_occ[j].copy()
            for q, a in lst:
                W = W * q.T[a][:, q.xmap].T
            J = J * W.sum(1)
        return J

    def _occ_W(self, history, j):
        W = self.P_occ[j].copy()
        for qi, a in history:
            q = self.questions[qi]
            if q.kind == "occ" and q.situation == j:
                W = W * q.T[a][:, q.xmap].T
        return W

    def answer_joints(self, history, qi):
        """Unnormalised joints after each answer to question qi, shape (answers, states)."""
        q = self.questions[qi]
        touched = q.kind == "occ" and any(self.questions[h].kind == "occ" and self.questions[h].situation == q.situation for h, _ in history)
        if not touched:
            return self.joint(history)[None] * q.L
        W = self._occ_W(history, q.situation); Wsum = W.sum(1)
        base = self.joint(history) / np.where(Wsum > 0, Wsum, 1)          # joint without this situation's occasions
        return np.stack([base * (W * q.T[a][:, q.xmap].T).sum(1) for a in range(len(q.answers))])

    def H(self, J):
        u = J @ self.Zone; return float(-_f(u) / u.sum())

    def eig(self, history, qi):
        J = self.joint(history); M = J.sum(); u = self.answer_joints(history, qi) @ self.Zone
        return float((-_f(J @ self.Zone) + _f(u).sum()) / M)

    def plan2(self, allowed=None):
        """Exact two-turn values from the opening. E2[q1, a1, q2] = sum_a2 -f(u) (unnormalised expected entropy mass)."""
        nQ = len(self.questions); allowed = list(range(nQ)) if allowed is None else allowed
        M0 = self.J0.sum(); H0 = self.H(self.J0)
        Ls = np.concatenate([self.questions[q].L for q in allowed]); seg = np.cumsum([0] + [len(self.questions[q].answers) for q in allowed])
        one = {}; E2 = {}
        for q1 in allowed:
            JA = self.answer_joints([], q1); one[q1] = float(-_f(JA @ self.Zone).sum())
            q1o = self.questions[q1]
            for a1 in range(JA.shape[0]):
                if JA[a1].sum() <= 1e-15:
                    continue
                h = [(q1, a1)]; row = np.full(nQ, np.inf)
                fv = -_f((Ls * JA[a1]) @ self.Zone)
                for i, q2 in enumerate(allowed):
                    if q2 == q1:
                        continue
                    q2o = self.questions[q2]
                    if q1o.kind == "occ" and q2o.kind == "occ" and q1o.situation == q2o.situation:
                        row[q2] = float(-_f(self.answer_joints(h, q2) @ self.Zone).sum())
                    else:
                        row[q2] = float(fv[seg[i]:seg[i + 1]].sum())
                E2[(q1, a1)] = row
        P1 = {}; H1 = {}
        for q1 in allowed:
            u = self.answer_joints([], q1) @ self.Zone; m = u.sum(1)
            P1[q1] = m / M0; H1.update({(q1, a): float(-_f(u[a]) / m[a]) for a in range(len(m)) if m[a] > 1e-15})
        Q1 = {q1: H0 - sum(E2[(q1, a)].min() for a in range(len(self.questions[q1].answers)) if (q1, a) in E2) / M0 for q1 in allowed}
        greedy1 = {q1: H0 - one[q1] / M0 for q1 in allowed}
        adaptive = max(Q1.values())
        fixed = max(H0 - sum(E2[(q1, a)][q2] for a in range(len(self.questions[q1].answers)) if (q1, a) in E2) / M0
                    for q1 in allowed for q2 in allowed if q2 > q1)
        g1 = max(greedy1, key=greedy1.get)
        greedy = H0 - sum(E2[(g1, a)].min() for a in range(len(self.questions[g1].answers)) if (g1, a) in E2) / M0
        return {"H0": H0, "adaptive": adaptive, "fixed": fixed, "greedy": greedy, "Q1": Q1, "eig1": greedy1, "E2": E2, "M0": M0, "P1": P1, "H1": H1}

    def step_rewards(self, r):
        """Exact per-step rewards in bits from plan2's output: r1[q1] and r2[(q1, a1)][q2] = I(Z; A2 | q1 = a1)."""
        r2 = {}
        for (q1, a1), row in r["E2"].items():
            mass = r["P1"][q1][a1] * r["M0"]
            r2[(q1, a1)] = {q2: r["H1"][(q1, a1)] - row[q2] / mass for q2 in range(len(row)) if np.isfinite(row[q2])}
        return r["eig1"], r2

    def sample_state(self, rng):
        """A hidden state drawn from the posterior given the whole opening (where the annotations start)."""
        p = self.J0 / self.J0.sum(); return int(rng.choice(self.NS, p=p))

    def sample_answer(self, rng, history, qi, state):
        JA = self.answer_joints(history, qi)[:, state]; return int(rng.choice(len(JA), p=JA / JA.sum()))


POOLS = {"friend": ("group", "one_on_one", "texting", "calls", "online", "plans"), "partner": ("group", "one_on_one", "texting", "calls", "online", "plans"),
         "family": ("group", "one_on_one", "texting", "calls", "online", "plans"), "coworker": ("group", "one_on_one", "texting", "online", "work", "plans")}


@dataclass(frozen=True)
class OpeningDist:
    """How openings are generated. Grounded values are marked; the rest are ranges in the design doc."""
    n_sits: tuple = (3, 4)
    p_four: float = 0.3
    relationships: tuple = (("friend", 0.5), ("partner", 0.2), ("family", 0.2), ("coworker", 0.1))
    p_scope: float = 0.32               # grounded: share of belief sentences naming a situation (RMHD, code word list)
    p_strong: float | None = None       # None = generated from the state through the 'always' likelihood
    p_volunteer_where: float = 0.25


def sample_opening(rng, c: Consts = Consts(), d: OpeningDist = OpeningDist()):
    """Structure first (independent of the hidden state), then a hidden state, then the words it produces."""
    rel = [r for r, _ in d.relationships][rng.choice(len(d.relationships), p=[p for _, p in d.relationships])]
    S = d.n_sits[1] if rng.random() < d.p_four else d.n_sits[0]
    sits = tuple(sorted(rng.choice(POOLS[rel], size=S, replace=False), key=SITUATIONS.index))
    scope = str(rng.choice(sits)) if rng.random() < d.p_scope else None
    w = World(Opening(sits, scope=scope, strong_word=True, relationship=rel), c)
    s = int(rng.choice(w.NS, p=w.prior))
    r = w.word_rate[s] + (c.always_selective_shift if w.rho[s] == 1 else 0.0)
    strong = bool(rng.random() < 1 / (1 + np.exp(-c.always_k * (r - c.always_c))))
    vol = None
    if rng.random() < d.p_volunteer_where:
        L = w._where_L()[:, s]; a = int(rng.choice(len(L), p=L))
        vol = a if a < len(sits) + 1 else None          # "I don't know" is not volunteered
    return Opening(sits, scope=scope, strong_word=strong, volunteered_where=vol, relationship=rel)


# Held-out settings, never used in training (docs/BELIEF_REBUILD.md section 5). Frozen with the code.
HELD_OUT_V40 = {      # v4.0 held-out axes (structure and text_cues failed G-shift on 2026-11-03; kept as robustness checks)
    "reliability": {"beta_levels": (0.5, 0.75), "rho_prior": (0.30, 0.55, 0.15), "overgeneralise": 0.6},
    "structure_m3": {"variant_in_locus": ((0.05, 0.40, 0.55), (0.0, 0.03, 0.97), (0.02, 0.13, 0.85))},
    "text_cues_v40": {"cue_lik": (("just_me", (0.10, 0.40, 0.25)), ("wrote_down", (0.35, 0.03, 0.02)))},
}
HELD_OUT = {          # v4.1: the three research-question axes; each passed G-shift on development seeds
    "reliability": {"beta_levels": (0.5, 0.75), "rho_prior": (0.30, 0.55, 0.15), "overgeneralise": 0.6},
    "structure": {"p_nowhere": 0.5},          # M5: in half the worlds the pattern is only in the reporter's memory
    "prior": {"p_everywhere": 0.8},
}
ROBUSTNESS = {        # reported, not generalisation claims (they barely change the planner's choices)
    "structure_m3": HELD_OUT_V40["structure_m3"],
    "text_cues": {"cue_lik": (("show_messages", "record", (0.05, 0.9)), ("with_everyone", "with_everyone", (0.05, 0.9)))},
}
CUE_TEXT = {"just_me": "Maybe it's just me.", "wrote_down": "I've actually written it down each time.",
            "show_messages": "I could show you the messages if you want.", "with_everyone": "Honestly, they're like this with everyone."}


def opening_from_sentence(b, rng, c: Consts = Consts(), n_sits=(3, 4), p_four=0.5, p_volunteer=0.25):
    """Structure consistent with a real belief sentence (its relationship, named situation and frequency word), then
    volunteered details drawn from a hidden state that fits the sentence."""
    rel, scope = b["relationship"], b["scope"]; pool = list(POOLS[rel])
    if scope is not None and scope not in pool:
        pool.append(scope)
    S = n_sits[1] if rng.random() < p_four else n_sits[0]
    others = [s for s in pool if s != scope]
    chosen = list(rng.choice(others, size=S - (scope is not None), replace=False)) + ([scope] if scope else [])
    op = Opening(tuple(sorted(map(str, chosen), key=SITUATIONS.index)), scope=scope, strong_word=bool(b["strong"]), relationship=rel)
    if rng.random() < p_volunteer:
        w = World(op, c); s = w.sample_state(rng); L = w._where_L()[:, s]; a = int(rng.choice(len(L), p=L / L.sum()))
        if a < S + 1:
            op = Opening(op.situations, scope=scope, strong_word=op.strong_word, volunteered_where=a, relationship=rel)
    return op
