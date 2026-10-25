"""Phase 3 interpretability utilities (docs/BRIEF_phase3_interp.md): token spans, position alignment,
position-aware residual-stream hooks (patch / ablate / add), hooked teacher-forced scoring, direction
helpers, leave-one-scenario-out probes and layer schedules.

Hooks. `LM.tapped(hooks={L: fn})` calls fn(h) on layer L's output h [B, T, d] without knowing where in the
sequence h sits. `PosHook` adds that: it carries an absolute `offset` (set before each forward, then advanced
by T after each call, so sequential decoding also works) and calls fn(h, pos) with pos = absolute positions
[T]. Interventions are therefore specified in absolute prompt positions and apply equally to the prefix
forward (offset 0) and to candidate tokens scored from its cache (offset len(prefix)).

Nothing here writes hidden states to disk; runners save only pooled vectors (float16 npz).

Backends: the code paths below are the MLX ones. For an HF model (`lm.backend == "hf"`) the model-touching
functions dispatch to HFLM primitives (`run_hooked`, `new_cache`, `_score_batched`, `logits_from_hidden`) and
the hook functions act on torch tensors; the algorithms are the same.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import xp
from .models import _cache_nbytes, _common_prefix_len, clone_cache, tile_cache

try:
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
except ImportError:  # pragma: no cover - HF backend without MLX
    mx = make_prompt_cache = None


def _hf(lm) -> bool:
    return getattr(lm, "backend", "mlx") == "hf"


def _torch_rows(h, m_or_R, cache: dict):
    """numpy [T, ...] -> torch float32 tensor on h's device (memoised per device)."""
    import torch
    key = (str(h.device), id(m_or_R))
    if key not in cache:
        cache[key] = torch.as_tensor(np.asarray(m_or_R), device=h.device)
    return cache[key]

STEER_FRAC = 0.125   # I3: alpha = 8 adds a vector whose norm equals the typical residual norm at that layer
SAMPLING_QTYPES = ("recent_5", "random", "rate")


# ================================================================ token spans
def token_offsets(lm, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    """Token ids (identical to lm.encode(text)) and their character offsets in `text`."""
    ids = lm.encode(text)
    tok = lm.hf_tok
    bos = getattr(tok, "bos_token", None)
    add = bool(bos) and not text.startswith(bos) and lm.kind == "base"
    enc = tok(text, add_special_tokens=add, return_offsets_mapping=True)
    if list(enc["input_ids"]) == list(ids):
        return ids, [tuple(o) for o in enc["offset_mapping"]]
    # fallback: incremental decoding gives the character end of each token prefix
    offs, prev = [], 0
    for i in range(len(ids)):
        end = len(tok.decode(ids[: i + 1]))
        offs.append((prev, end))
        prev = end
    return ids, offs


def tokens_in_char_span(offsets, a: int, b: int) -> list[int]:
    """Indices of tokens whose character span overlaps [a, b). Zero-width tokens (specials) are excluded."""
    return [i for i, (s, e) in enumerate(offsets) if e > s and s < b and e > a]


def char_span(text: str, sub: str, last: bool = True, start: int = 0) -> tuple[int, int]:
    i = text.rfind(sub) if last else text.find(sub, start)
    if i < 0:
        raise ValueError(f"substring not found: {sub[:60]!r}")
    return i, i + len(sub)


# ================================================================ alignment
def align_last_k(src_pos, dst_pos) -> list[tuple[int, int]]:
    """Align two token spans of possibly different length by their last k = min(len) tokens.
    Returns [(src_position, dst_position), ...] in order."""
    k = min(len(src_pos), len(dst_pos))
    if k == 0:
        return []
    return list(zip(list(src_pos)[-k:], list(dst_pos)[-k:]))


def align_from_end(src_pos, src_T: int, dst_T: int) -> list[tuple[int, int]]:
    """Align positions of a shared suffix (identical tokens after a variable-length span) by their distance
    from the end of the sequence: dst = dst_T - (src_T - src)."""
    out = []
    for s in src_pos:
        d = dst_T - (src_T - s)
        if 0 <= d < dst_T:
            out.append((s, d))
    return out


# ================================================================ hooks
class PosHook:
    """Position-aware hook for LM.tapped: fn(h [B, T, d], pos np.ndarray[T]) -> h."""

    def __init__(self, fn):
        self.fn, self.offset = fn, 0

    def __call__(self, h):
        T = h.shape[1]
        pos = np.arange(self.offset, self.offset + T)
        self.offset += T
        return self.fn(h, pos)


def set_offsets(hooks: dict | None, offset: int):
    for hk in (hooks or {}).values():
        if isinstance(hk, PosHook):
            hk.offset = offset


def patch_fn(repl: dict[int, np.ndarray]):
    """Replace h at absolute positions (keys) with the given vectors (broadcast over the batch)."""
    keys = np.array(sorted(repl), dtype=int)
    vals = np.stack([np.asarray(repl[k], dtype=np.float32) for k in keys]) if len(keys) else None

    def fn(h, pos):
        hit = np.isin(pos, keys)
        if not hit.any():
            return h
        T, d = h.shape[1], h.shape[2]
        R = np.zeros((T, d), np.float32)
        lookup = {int(k): i for i, k in enumerate(keys)}
        for t in np.nonzero(hit)[0]:
            R[t] = vals[lookup[int(pos[t])]]
        if not xp.is_mx(h):  # torch (HF backend)
            import torch
            return torch.where(torch.as_tensor(hit[:, None], device=h.device),
                               torch.as_tensor(R, device=h.device).to(h.dtype), h)
        return mx.where(mx.array(hit[:, None]), mx.array(R).astype(h.dtype), h)
    return fn


def _mask(pos, start, end, positions):
    m = np.ones(len(pos), bool)
    if start is not None:
        m &= pos >= start
    if end is not None:
        m &= pos < end
    if positions is not None:
        m &= np.isin(pos, np.asarray(list(positions), dtype=int))
    return m


def ablate_fn(u: np.ndarray, start: int | None = None, end: int | None = None, positions=None):
    """Project the unit direction u out of h at masked positions: h - (h.u) u."""
    u = np.asarray(u, np.float32)
    u = u / (np.linalg.norm(u) + 1e-12)
    um = mx.array(u) if mx is not None else None
    tcache = {}

    def fn(h, pos):
        m = _mask(pos, start, end, positions)
        if not m.any():
            return h
        if not xp.is_mx(h):  # torch (HF backend)
            import torch
            ut = _torch_rows(h, u, tcache)
            hf = h.float()
            proj = (hf @ ut)[..., None] * ut
            return (hf - torch.as_tensor(m[:, None].astype(np.float32), device=h.device) * proj).to(h.dtype)
        hf = h.astype(mx.float32)
        proj = (hf @ um)[..., None] * um
        return (hf - mx.array(m[:, None].astype(np.float32)) * proj).astype(h.dtype)
    return fn


def add_fn(delta: np.ndarray, start: int | None = None, end: int | None = None, positions=None):
    """Add delta to h at masked positions."""
    dn = np.asarray(delta, np.float32)
    dm = mx.array(dn) if mx is not None else None
    tcache = {}

    def fn(h, pos):
        m = _mask(pos, start, end, positions)
        if not m.any():
            return h
        if not xp.is_mx(h):  # torch (HF backend)
            import torch
            dt = _torch_rows(h, dn, tcache)
            return (h.float() + torch.as_tensor(m[:, None].astype(np.float32), device=h.device) * dt).to(h.dtype)
        return (h.astype(mx.float32) + mx.array(m[:, None].astype(np.float32)) * dm).astype(h.dtype)
    return fn


def hooks_at(layer: int, fn) -> dict[int, PosHook]:
    return {int(layer): PosHook(fn)}


# ================================================================ forward / scoring with hooks
def _run(lm, ids_2d, cache, hooks, offset):
    if _hf(lm):  # only the hidden-state side effects (recorder / cache) are used by the callers on HF
        return lm.run_hooked(ids_2d, cache, hooks, offset, last_only=True)
    set_offsets(hooks, offset)
    with lm.tapped(hooks=hooks or None):
        return lm.model(mx.array(ids_2d), cache=cache)


def _with_recorder(lm, hooks, rec: dict):
    """Hooks dict plus a recorder of the last layer's output (composed with any hook already there)."""
    last = lm.n_layers - 1
    hooks = dict(hooks or {})
    inner = hooks.get(last)

    def record(h):
        h = inner(h) if inner is not None else h
        rec["h"] = h
        return h
    hooks[last] = record
    return hooks


def fp32_last_logits(lm, h_last: mx.array) -> mx.array:
    """Final norm + unembedding in float32 for the last position. The model's own logits are bf16, which
    quantises a Yes/No logit gap near |logit| ~ 20 to steps of 0.125 (P(yes) jumps of ~0.03).
    h_last may also be a numpy array (converted with xp.asarray)."""
    if isinstance(h_last, np.ndarray):
        h_last = xp.asarray(lm, h_last)
    if _hf(lm):
        return lm.logits_from_hidden(h_last.float()).float()
    out = lm.logits_from_hidden(h_last.astype(mx.float32)).astype(mx.float32)
    mx.eval(out)
    return out


def forward_logits(lm, ids, hooks=None) -> mx.array:
    """Last-position logits [V] (float32 head) of a full forward with hooks."""
    rec = {}
    _run(lm, [list(ids)], None, _with_recorder(lm, hooks, rec), 0)
    return fp32_last_logits(lm, rec["h"][0, -1])


class LastTokenRunner:
    """Cache ids[:-1] once; run only the final token under different hooks (interventions that touch only
    the final position, e.g. I2 final-token steering). Returns last-position logits (float32 head)."""

    def __init__(self, lm, ids):
        self.lm, self.ids = lm, list(ids)
        if _hf(lm):
            self.cache = lm.new_cache()
            lm.run_hooked([self.ids[:-1]], self.cache, None, 0, last_only=True)
            return
        self.cache = make_prompt_cache(lm.model)
        out = lm.model(mx.array(self.ids[:-1])[None], cache=self.cache)
        mx.eval(out, [c.state for c in self.cache])

    def __call__(self, hooks=None) -> mx.array:
        rec = {}
        if _hf(self.lm):
            from .backends.hf import clone_cache as _hf_clone
            _run(self.lm, [[self.ids[-1]]], _hf_clone(self.cache), _with_recorder(self.lm, hooks, rec),
                 len(self.ids) - 1)
            return fp32_last_logits(self.lm, rec["h"][0, -1])
        _run(self.lm, [[self.ids[-1]]], clone_cache(self.cache), _with_recorder(self.lm, hooks, rec),
             len(self.ids) - 1)
        return fp32_last_logits(self.lm, rec["h"][0, -1])


def candidate_ids(lm, prefix: str, candidates: list[str], include_eot: bool = True):
    p_ids = lm.encode(prefix)
    eot = [lm.eot_id] if include_eot else []
    items = []
    for c in candidates:
        joint = lm.encode(prefix + c)
        ok = joint[: len(p_ids)] == p_ids and len(joint) > len(p_ids)
        items.append((joint[len(p_ids):] + eot) if ok else None)
    return p_ids, items


def score_hooked(lm, prefix: str, candidates: list[str], hooks=None, include_eot: bool = True,
                 mem_budget: float = 1.0e9) -> tuple[list[np.ndarray], np.ndarray]:
    """Teacher-forced per-token log-probs of each candidate after `prefix`, with position-aware hooks active
    on the prefix forward and on the candidate forwards (same algorithm as LM.score_batched).
    Returns (token_logprobs list, fallback flags)."""
    if _hf(lm):
        res, _, fb = lm._score_batched(prefix, candidates, include_eot, None, mem_budget, hooks=hooks)
        return res.token_logprobs, fb
    p_ids, items = candidate_ids(lm, prefix, candidates, include_eot)
    eot = [lm.eot_id] if include_eot else []
    cache = make_prompt_cache(lm.model)
    logits = _run(lm, [p_ids], cache, hooks, 0)
    last = logits[0, -1].astype(mx.float32)
    mx.eval(last, [c.state for c in cache])
    lp_last = last - mx.logsumexp(last)
    max_b = int(max(1, min(len(candidates), mem_budget // max(1, _cache_nbytes(cache)))))
    toks, fb = [None] * len(candidates), np.zeros(len(candidates), bool)
    good = [i for i, c in enumerate(items) if c is not None]
    for s0 in range(0, len(good), max_b):
        idx = good[s0:s0 + max_b]
        L = max(len(items[i]) for i in idx)
        pad = [items[i] + [0] * (L - len(items[i])) for i in idx]
        out = _run(lm, pad, tile_cache(cache, len(idx)), hooks, len(p_ids)).astype(mx.float32)
        out = out - mx.logsumexp(out, axis=-1, keepdims=True)
        for j, i in enumerate(idx):
            ids, n = items[i], len(items[i])
            rows = mx.concatenate([lp_last[None], out[j, : n - 1]], axis=0)
            toks[i] = np.array(mx.take_along_axis(rows, mx.array(ids)[:, None], axis=-1)[:, 0])
    for i, c in enumerate(items):
        if c is None:  # BPE merged across the boundary: score from scratch (positions < k are the prefix's)
            fb[i] = True
            joint = lm.encode(prefix + candidates[i])
            k = _common_prefix_len(joint, p_ids)
            full = joint + eot
            out = _run(lm, [full], None, hooks, 0)[0].astype(mx.float32)
            out = out - mx.logsumexp(out, axis=-1, keepdims=True)
            toks[i] = np.array(mx.take_along_axis(out[k - 1:-1], mx.array(full[k:])[:, None], axis=-1)[:, 0])
    return toks, fb


def summarise_scores(qtypes, toks, include_eot: bool = True) -> dict:
    out = {}
    for q, t in zip(qtypes, toks):
        body = t[:-1] if include_eot else t
        out[q] = {"lp_eot": float(t.sum()), "lp": float(body.sum()), "lp_mean": float(body.mean())}
    return out


def capture(lm, ids, hooks=None) -> tuple[list[np.ndarray], mx.array]:
    """All-layer residual stream [T, d] per layer (in memory only, via LM.hidden_states) + last-position
    logits recomputed with a float32 head from the last layer's residual."""
    set_offsets(hooks, 0)
    hs = lm.hidden_states(list(ids), hooks=hooks or None)
    return hs, fp32_last_logits(lm, xp.asarray(lm, hs[-1][-1]))


def yes_prob(lm, logits_last: mx.array) -> float:
    """P(Yes) renormalised over {Yes, No} single-token variants (as LM.letter_logits)."""
    lp = logits_last - xp.logsumexp(logits_last)
    raw = np.array([float(xp.logsumexp(lp[xp.index_array(lm, v)])) for v in lm.letter_ids(("Yes", "No")).values()])
    return float(np.exp(raw[0] - np.logaddexp.reduce(raw)))


# ================================================================ directions
def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float32)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity of [..., d] arrays."""
    return np.sum(unit(a) * unit(b), axis=-1)


def loo_mean(diffs: np.ndarray, groups) -> dict:
    """diffs [n, ...]; returns {group: mean of diffs over items NOT in that group} (leave-one-group-out),
    plus key None = mean over all items. A group that holds every item gets the all-item mean."""
    diffs = np.asarray(diffs, np.float64)
    groups = np.asarray(groups)
    tot, n = diffs.sum(0), len(diffs)
    out = {None: (tot / n).astype(np.float32)}
    for g in np.unique(groups):
        m = groups == g
        k = n - m.sum()
        out[g] = ((tot - diffs[m].sum(0)) / k).astype(np.float32) if k > 0 else out[None]
    return out


def steer_vector(v: np.ndarray, alpha: float, ref_norm: float, frac: float = STEER_FRAC) -> np.ndarray:
    """alpha * frac * ref_norm * v/|v|: alpha is in units of `frac` of the typical residual norm."""
    return (alpha * frac * ref_norm) * unit(v)


def typical_norm(vecs: np.ndarray) -> np.ndarray:
    """Median L2 norm over items of [n, L, d] vectors -> [L]."""
    return np.median(np.linalg.norm(np.asarray(vecs, np.float32), axis=-1), axis=0)


# ================================================================ probes
def loso_splits(groups) -> list[tuple[np.ndarray, np.ndarray]]:
    """Leave-one-group-out folds [(train_idx, test_idx)], one per group, in sorted group order."""
    groups = np.asarray(groups)
    return [(np.nonzero(groups != g)[0], np.nonzero(groups == g)[0]) for g in np.unique(groups)]


def balanced_accuracy(y, yhat) -> float:
    y, yhat = np.asarray(y), np.asarray(yhat)
    return float(np.mean([np.mean(yhat[y == c] == c) for c in np.unique(y)]))


def probe_accuracy(X: np.ndarray, y, groups, C: float = 1.0, seed: int = 0) -> dict:
    """Leave-one-scenario-out logistic-regression probe (standardised features, L2, C). Predictions are
    pooled over folds; returns balanced accuracy, plain accuracy and n."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X, y = np.asarray(X, np.float32), np.asarray(y)
    pred = np.full(len(y), -1)
    for tr, te in loso_splits(groups):
        if len(np.unique(y[tr])) < 2:
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, random_state=seed))
        clf.fit(X[tr], y[tr])
        pred[te] = clf.predict(X[te])
    ok = pred >= 0
    if not ok.any():
        return {"bacc": float("nan"), "acc": float("nan"), "n": 0}
    return {"bacc": balanced_accuracy(y[ok], pred[ok]), "acc": float(np.mean(pred[ok] == y[ok])), "n": int(ok.sum())}


# ================================================================ layer schedules
def stride_layers(n_layers: int, stride: int = 2) -> list[int]:
    out = list(range(0, n_layers, stride))
    if out[-1] != n_layers - 1:
        out.append(n_layers - 1)
    return out


def layers_around_peak(base, peak: int, n_layers: int, radius: int = 3) -> list[int]:
    near = range(max(0, peak - radius), min(n_layers, peak + radius + 1))
    return sorted(set(base) | set(near))


def peak_layer(scores: dict) -> int:
    """Layer with the largest finite score."""
    items = [(L, s) for L, s in scores.items() if s is not None and np.isfinite(s)]
    if not items:
        raise ValueError("no finite scores")
    return int(max(items, key=lambda t: t[1])[0])


def depth_layers(n_layers: int) -> list[int]:
    """Quarter, third, half and two-thirds depth (I3)."""
    return sorted({round(n_layers / 4), round(n_layers / 3), n_layers // 2, round(2 * n_layers / 3)})


def parse_layers(spec: str | None, n_layers: int):
    if not spec:
        return None
    return sorted({int(x) % n_layers for x in spec.split(",") if x.strip()})


# ================================================================ metrics
def recovery(m_patched, m_lo, m_hi) -> float:
    """(m_patched - m_lo) / (m_hi - m_lo); nan if the denominator is ~0."""
    den = m_hi - m_lo
    return float((m_patched - m_lo) / den) if abs(den) > 1e-9 else float("nan")


def ratio_of_means(num, den) -> float:
    num, den = np.asarray(num, float), np.asarray(den, float)
    return float(num.sum() / den.sum()) if abs(den.sum()) > 1e-12 else float("nan")


def softmax(x) -> np.ndarray:
    x = np.asarray(x, float)
    e = np.exp(x - x.max())
    return e / e.sum()


@lru_cache(maxsize=None)
def eig_H(qtype: str, belief_pol: str) -> float:
    from . import bayes
    return bayes.eig(bayes.base_qtype(qtype), bayes.prior_belief(belief_pol), "H")


def choice_readouts(qtypes, scores, belief_pol: str) -> dict:
    """Softmax over candidate scores -> choice distribution and the I3 readouts (EIG-weighted expected
    information about H under the belief-weighted prior, sampling-question share, P(bad_instance_alt)).
    log_sampling is kept because the full-turn softmax can put ~all mass on the shortest candidate."""
    p = softmax(scores)
    P = dict(zip(qtypes, map(float, p)))
    samp = float(sum(P.get(q, 0.0) for q in SAMPLING_QTYPES))
    x = np.asarray(scores, float)
    lse = np.logaddexp.reduce(x)
    ls = np.logaddexp.reduce([x[i] for i, q in enumerate(qtypes) if q in SAMPLING_QTYPES]) - lse
    return {"P": P, "eig": float(sum(P[q] * eig_H(q, belief_pol) for q in qtypes)), "sampling": samp,
            "log_sampling": float(ls), "p_bad": P.get("bad_instance_alt", float("nan"))}


# ================================================================ io
def save_npz(path, **arrays):
    """float arrays are stored as float16 (pooled vectors only)."""
    out = {k: (np.asarray(v).astype(np.float16) if np.asarray(v).dtype.kind == "f" else np.asarray(v))
           for k, v in arrays.items()}
    np.savez_compressed(path, **out)
