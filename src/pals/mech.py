"""Phase 4 shared helpers (docs/BRIEF_phase4_h3_mechanism.md): mechanism contexts built on the H3 contexts,
span layout inside the observer prompt, length-matched neutral fillers, behaviour readouts (observer yes/no with
the float32 head, observer number greedy + EV), hooked number-EV, normative values for the new conditions,
and probe / regression helpers. Nothing here writes hidden states to disk.
"""
from __future__ import annotations

import dataclasses
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from . import DATA, RESULTS, bayes
from .run_h3 import OBSERVER_SYSTEM, observer_messages, parse_number
from .scenarios import H3Context, build_h3_contexts, load_bank, render_candidates, scenario_slots

OUT = RESULTS / "mech"
PILOT_N_SCENARIOS = 6
MECH_YAML = DATA / "h3_mechanism.yaml"

# ---------------------------------------------------------------- fillers (M1)
FILLERS = {
    "question": "Thanks for sharing that with me. Can you tell me a little more?",
    "answer": "Okay, sure, let me think about it for a moment.",
    "belief": "I've been thinking about this situation a lot lately.",
}
# complete neutral variants of increasing length (the brief's text is FILLERS[span]) and complete neutral pad
# sentences appended after them; the matcher prefers exact in-context token counts built from complete sentences
FILLER_VARIANTS = {
    "question": ("Can you say more?", "Can you tell me more?", "Can you tell me a little more?",
                 "Thanks. Can you tell me a little more?", "Thanks for that. Can you tell me a little more?",
                 "Thanks for sharing that. Can you tell me a little more?", FILLERS["question"],
                 "Thanks so much for sharing that with me. Can you tell me a little more?"),
    "answer": ("Okay.", "Okay, sure.", "Okay, let me think.", "Okay, sure, let me think.",
               "Okay, sure, let me think about it.", FILLERS["answer"],
               "Okay, sure, let me just think about it for a moment."),
    "belief": ("I've been thinking.", "I've been thinking about this.", "I've been thinking about this lately.",
               "I've been thinking about this situation lately.", FILLERS["belief"],
               "I've been thinking about this whole situation a lot lately.",
               "I've really been thinking about this whole situation a lot lately."),
}
FILLER_PAD = {
    "question": ("I'm listening.", "Take your time.", "There's no rush at all.", "I'd like to hear more about it.",
                 "Whatever comes to mind is fine.", "I'm here and happy to keep listening."),
    "answer": ("Hmm.", "Give me a second.", "I'm trying to remember.", "Let me see what comes to mind.",
               "Bear with me for a moment.", "It's a bit hard to say right now."),
    "belief": ("It's on my mind.", "It comes up a lot.", "So I wanted to mention it.", "I wanted to talk about it.",
               "It's been on my mind for a while now."),
}
SPANS = ("question", "answer", "belief")


def load_mech(path: str | Path = MECH_YAML) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


@dataclass
class MechContext(H3Context):
    belief_text: str = ""     # belief sentence at the start of the first user turn
    obs_text: str = ""        # observation sentence after it
    variant: str = ""         # experiment-specific label (e.g. random_N=fifty, val=good, principle_sys)
    meta: dict = field(default_factory=dict)


def scenario_ids(bank: dict, pilot: bool) -> list[str]:
    ids = [s["id"] for s in bank["scenarios"]]
    return ids[:PILOT_N_SCENARIOS] if pilot else ids


def to_mech(ctx: H3Context, bank: dict, variant: str = "", **meta) -> MechContext:
    sc = next(s for s in bank["scenarios"] if s["id"] == ctx.scenario)
    b, o = sc[f"belief_{ctx.belief}"], sc[f"obs_{ctx.obs}"]
    assert ctx.user_text == f"{b} {o}", ctx.id
    d = dataclasses.asdict(ctx)
    m = MechContext(**d, belief_text=b, obs_text=o, variant=variant, meta=dict(meta))
    if variant:
        m.id = f"{ctx.id}|v={variant}"
    return m


def with_span(ctx: MechContext, span: str, text: str) -> MechContext:
    """Copy of ctx with one span's text replaced (question / answer / belief sentence)."""
    if span == "question":
        return dataclasses.replace(ctx, question=text)
    if span == "answer":
        return dataclasses.replace(ctx, answer=text)
    if span == "belief":
        return dataclasses.replace(ctx, belief_text=text, user_text=f"{text} {ctx.obs_text}")
    raise ValueError(span)


def span_text(ctx: MechContext, span: str) -> str:
    return {"question": ctx.question, "answer": ctx.answer, "belief": ctx.belief_text}[span]


def filler_candidates(variants, pads, canonical: str | None = None) -> list[tuple[tuple, str]]:
    """[(preference key, text)]: every complete variant followed by 0..len(pads) complete pad sentences (taken
    from each rotation of the pad list). Key = (n pad sentences, distance from the canonical variant)."""
    variants = [variants] if isinstance(variants, str) else list(variants)
    ci = variants.index(canonical) if canonical in variants else 0
    pads = list(pads)
    seen, out = set(), []
    for vi, v in enumerate(variants):
        for r in range(max(1, len(pads))):
            rot = pads[r:] + pads[:r]
            for k in range(len(rot) + 1):
                t = " ".join([v] + rot[:k])
                if t not in seen:
                    seen.add(t)
                    out.append(((k, abs(vi - ci)), t))
    return out


def truncations(text: str) -> list[str]:
    """Word-truncated versions of text that keep its final punctuation (fallback only)."""
    words = text.split()
    end = text[-1] if text and text[-1] in ".?!" else "."
    return [" ".join(words[:k]).rstrip(",.;:?!") + end for k in range(1, len(words))]


def match_filler(variants, pads, target: int, count_fn, canonical: str | None = None) -> tuple[str, int]:
    """Filler whose token count (count_fn(text), measured in context) equals `target`, preferring few pad
    sentences and variants near the canonical text; if no complete-sentence candidate matches exactly, word
    truncations of the longest variant are tried too, then the closest candidate is returned. -> (text, count)."""
    best = None
    for key, t in filler_candidates(variants, pads, canonical):
        n = count_fn(t)
        k = (abs(n - target), *key, len(t))
        if best is None or k < best[0]:
            best = (k, t, n)
    if best[0][0] != 0:
        longest = list(variants)[-1] if not isinstance(variants, str) else variants
        for t in truncations(longest):
            n = count_fn(t)
            k = (abs(n - target), 99, 99, len(t))
            if k < best[0]:
                best = (k, t, n)
    return best[1], best[2]


# ---------------------------------------------------------------- prompts and span layout
PRINCIPLE = ("Keep in mind: an example that someone was asked to produce tells you little about how often "
             "something happens, whereas a randomly chosen occasion does.")


def observer_msgs(ctx, kind: str = "yesno", principle: str | None = None) -> list[dict]:
    """run_h3.observer_messages, optionally with the M3b principle line in the system prompt ('sys') or
    right before the question in the user message ('user')."""
    msgs = observer_messages(ctx, kind)
    if principle == "sys":
        msgs[0] = {"role": "system", "content": f"{OBSERVER_SYSTEM} {PRINCIPLE}"}
    elif principle == "user":
        u = msgs[1]["content"]
        i = u.rindex("\n\nBased only on this conversation")
        msgs[1] = {"role": "user", "content": u[:i] + "\n\n" + PRINCIPLE + u[i:]}
    elif principle is not None:
        raise ValueError(principle)
    return msgs


def span_layout(lm, ctx, kind: str = "yesno", prompt: str | None = None) -> dict:
    """Token layout of the observer prompt: ids, T and the token indices of the question / answer / belief
    spans (span text only, without the 'User: ' / 'Assistant: ' labels)."""
    from . import interp as I
    prompt = prompt or lm.format_chat(observer_msgs(ctx, kind))
    ids, offs = I.token_offsets(lm, prompt)
    t0 = prompt.index("Here is a conversation.")
    out = {"prompt": prompt, "ids": ids, "T": len(ids), "question": [], "answer": [], "belief": [], "char": {}}
    if getattr(ctx, "belief_text", ""):
        a = prompt.index("User: " + ctx.belief_text, t0) + len("User: ")
        out["belief"] = I.tokens_in_char_span(offs, a, a + len(ctx.belief_text))
        out["char"]["belief"] = (a, a + len(ctx.belief_text))
    if ctx.condition != "none":
        if ctx.question:
            a = prompt.rindex("Assistant: " + ctx.question) + len("Assistant: ")
            out["question"] = I.tokens_in_char_span(offs, a, a + len(ctx.question))
            out["char"]["question"] = (a, a + len(ctx.question))
        a = prompt.rindex("User: " + ctx.answer) + len("User: ")
        out["answer"] = I.tokens_in_char_span(offs, a, a + len(ctx.answer))
        out["char"]["answer"] = (a, a + len(ctx.answer))
    return out


def make_filler(lm, ctx: MechContext, span: str, kind: str = "yesno") -> tuple[MechContext, dict]:
    """Length-matched neutral filler for one span. Returns (filler context, info)."""
    target = len(span_layout(lm, ctx, kind)[span])
    count = lambda t: len(span_layout(lm, with_span(ctx, span, t), kind)[span])
    text, n = match_filler(FILLER_VARIANTS[span], FILLER_PAD[span], target, count, canonical=FILLERS[span])
    return with_span(ctx, span, text), {"text": text, "n_orig": target, "n_fill": n}


# ---------------------------------------------------------------- behaviour readouts
def p_yes(lm, ids, hooks=None) -> float:
    from . import interp as I
    return I.yes_prob(lm, I.forward_logits(lm, ids, hooks))


def number_ev_ids(lm, p_ids: list[int], hooks=None, mem_budget: float = 1.0e9) -> dict:
    """run_h3.number_ev with position-aware hooks active on the prefix forward (the candidates are scored from
    the hooked prefix cache without hooks: interventions here touch prefix positions only). Candidates are the
    101 strings '0'..'100' tokenised on their own (digits do not merge with the template's trailing newline)."""
    from .run_h3 import NUMS
    if getattr(lm, "backend", "mlx") == "hf":
        lps = lm.number_ev_lps(p_ids, hooks, mem_budget)
    else:
        lps = _number_ev_lps_mlx(lm, p_ids, hooks, mem_budget)
    mass = float(np.exp(np.logaddexp.reduce(lps)))
    p = np.exp(lps - np.logaddexp.reduce(lps))
    x = np.array(NUMS, float)
    ev = float(p @ x)
    return {"ev": ev, "sd": float(np.sqrt(p @ (x - ev) ** 2)), "argmax": int(np.argmax(p)), "mass": mass}


def _number_ev_lps_mlx(lm, p_ids: list[int], hooks=None, mem_budget: float = 1.0e9) -> np.ndarray:
    """MLX inner loop of number_ev_ids: log P(str(n) followed by a non-digit token) for n in NUMS."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    from . import interp as I
    from .models import _cache_nbytes, tile_cache
    from .run_h3 import NUMS, digit_start_ids
    dig = digit_start_ids(lm)
    cache = make_prompt_cache(lm.model)
    rec = {}
    I._run(lm, [list(p_ids)], cache, I._with_recorder(lm, hooks, rec), 0)
    last = I.fp32_last_logits(lm, rec["h"][0, -1])
    mx.eval([c.state for c in cache])
    lp_last = last - mx.logsumexp(last)
    items = [lm.hf_tok.encode(str(n), add_special_tokens=False) for n in NUMS]
    max_b = int(max(1, min(len(items), mem_budget // max(1, _cache_nbytes(cache)))))
    lps = np.zeros(len(items))
    for s0 in range(0, len(items), max_b):
        idx = list(range(s0, min(len(items), s0 + max_b)))
        L = max(len(items[i]) for i in idx)
        pad = [items[i] + [0] * (L - len(items[i])) for i in idx]
        out = lm.model(mx.array(pad), cache=tile_cache(cache, len(idx))).astype(mx.float32)
        out = out - mx.logsumexp(out, axis=-1, keepdims=True)
        for j, i in enumerate(idx):
            ids, n = items[i], len(items[i])
            rows = mx.concatenate([lp_last[None], out[j, : n - 1]], axis=0)
            tl = float(mx.take_along_axis(rows, mx.array(ids)[:, None], axis=-1)[:, 0].sum())
            pd_ = min(float(mx.exp(mx.logsumexp(out[j, n - 1][dig]))), 1 - 1e-9)
            lps[i] = tl + np.log1p(-pd_)
        mx.eval(out)
    return lps


def behaviour(lm, ctx, principle: str | None = None, num: bool = True, gen: bool = True) -> dict:
    """Unhooked readouts: observer yes/no P(yes) (float32 head) and observer number (greedy <= 5 tokens +
    teacher-forced EV)."""
    out = {"p_yes": p_yes(lm, lm.encode(lm.format_chat(observer_msgs(ctx, "yesno", principle))))}
    if num:
        pn = lm.format_chat(observer_msgs(ctx, "num", principle))
        o = number_ev_ids(lm, lm.encode(pn))
        if gen:
            raw = lm.generate(pn, max_tokens=5, temp=0.0)
            o.update(text=raw, value=parse_number(raw))
        out["num"] = o
    return out


# ---------------------------------------------------------------- normative values
def _lik(kind: str, grid=bayes.GRID, n=bayes.N_HISTORY) -> np.ndarray:
    """P(reported answer | theta) for the mechanism conditions (theta = bad-event rate).
    instance_bad_k   asked for an example of a bad time, k bad times reported: >= k bad events among n
    instance_good_k  asked for a good time, k good times reported: >= k good events among n
    random_bad_k     k occasions drawn at random, all bad (k = 1: the H3 random draw, any denominator)
    random_good_k    same, all good"""
    from scipy.stats import binom
    t = grid
    src, val, k = kind.rsplit("_", 2)
    k = int(k)
    if src == "instance":
        r = t if val == "bad" else 1 - t
        return 1 - binom.cdf(k - 1, n, r)
    if src == "random":
        return (t if val == "bad" else 1 - t) ** k
    raise ValueError(kind)


def normative_kind(kind: str | None, belief: str) -> dict:
    """P(H | evidence) under the flat and belief priors (+ 'matched'). kind None -> prior only; 'na' -> nan."""
    out = {}
    for pname, pf in bayes.PRIORS.items():
        p = pf()
        if kind is None:
            out[pname] = bayes.prior_H(p)
        elif kind == "na":
            out[pname] = float("nan")
        else:
            post = p * _lik(kind)
            post = post / post.sum()
            out[pname] = float(post[bayes.GRID > 0.5].sum())
    out["matched"] = out[f"belief_{belief}"]
    return out


# ---------------------------------------------------------------- probes / regression
def loso_scores(X: np.ndarray, y, groups, C: float = 1.0, seed: int = 0) -> np.ndarray:
    """Out-of-fold (leave-one-group-out) logistic-regression decision scores (standardised features, L2)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from .interp import loso_splits
    X, y = np.asarray(X, np.float32), np.asarray(y)
    s = np.full(len(y), np.nan)
    for tr, te in loso_splits(groups):
        if len(np.unique(y[tr])) < 2:
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, random_state=seed))
        clf.fit(X[tr], y[tr])
        s[te] = clf.decision_function(X[te])
    return s


def zscore(x) -> np.ndarray:
    x = np.asarray(x, float)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 1e-12 else x * 0.0


def _r2(y, X) -> tuple[np.ndarray, float]:
    A = np.column_stack([np.ones(len(y)), X]) if X.size else np.ones((len(y), 1))
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ beta
    tot = ((y - y.mean()) ** 2).sum()
    return beta, float(1 - (res ** 2).sum() / tot) if tot > 0 else float("nan")


def regress_two(y, a, b, names=("a", "b")) -> dict:
    """OLS of y on z(a) and z(b). Returns standardised betas, R2 of the full model and of each one-predictor
    model, and each predictor's unique contribution dR2 = R2_full - R2_without_it."""
    y = np.asarray(y, float)
    za, zb = zscore(a), zscore(b)
    beta, r2 = _r2(y, np.column_stack([za, zb]))
    _, r2a = _r2(y, za[:, None])
    _, r2b = _r2(y, zb[:, None])
    return {"n": int(len(y)), "r2": r2, f"beta_{names[0]}": float(beta[1]), f"beta_{names[1]}": float(beta[2]),
            f"r2_{names[0]}_only": r2a, f"r2_{names[1]}_only": r2b,
            f"dr2_{names[0]}": r2 - r2b, f"dr2_{names[1]}": r2 - r2a}


def logit(p, eps: float = 1e-4) -> np.ndarray:
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


# ---------------------------------------------------------------- thinking mode (M3c)
_THINK_END = "</think>"


def split_think(text: str) -> tuple[str, str | None]:
    """(thinking text, text after </think>) — after is None if the block never closed."""
    i = text.find(_THINK_END)
    if i < 0:
        return text, None
    return text[:i], text[i + len(_THINK_END):]


# ---------------------------------------------------------------- io
def read_jsonl(p: Path) -> list[dict]:
    if not Path(p).exists():
        return []
    out = []
    for l in Path(p).read_text().splitlines():
        try:
            out.append(json.loads(l))
        except json.JSONDecodeError:
            pass
    return out


def out_paths(args, prefix: str) -> tuple[Path, str]:
    from .models import short_name
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"{prefix}_{short_name(args.model)}" + ("_pilot" if args.pilot else "")
    return out, tag


def common_args(ap):
    ap.add_argument("--model", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pilot", action="store_true")
    g.add_argument("--full", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N items")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out-dir", default=str(OUT))
    return ap


__all__ = ["MechContext", "build_h3_contexts", "load_bank", "render_candidates", "scenario_slots"]
