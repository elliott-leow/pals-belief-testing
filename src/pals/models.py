"""MLX language-model wrapper: chat formatting, teacher-forced scoring, letter logits, residual stream.

Design notes
- score_continuations: the prefix is run once; its cache is snapshotted and every candidate is scored from a
  *clone* of the snapshot. Cloning matters: mlx_lm's KVCache writes into a preallocated buffer in place and
  ArraysCache (linear-attention layers in Qwen3.5 / Mamba in Nemotron-H) replaces list items, so sharing
  objects between candidates would leak state.
- hidden_states: the residual stream is captured by temporarily wrapping each decoder layer of the inner
  model, so each architecture's own mask/cache logic is reused unchanged (Qwen3.5 mixes linear and full
  attention, OLMo-3 mixes sliding and full attention). Hooks {layer: fn(h)->h} replace that layer's output.
- Backends: `LM` is the MLX backend. `pals.backends.hf.HFLM` (transformers, for the A100) subclasses it and
  overrides every model-touching method; tokenisation / templates / EOT detection are shared. Runners build
  models with `load_lm` (MLX on Darwin when mlx is importable, HF otherwise; env PALS_BACKEND=mlx|hf).
"""
from __future__ import annotations

import copy
import gc
import os
import platform
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

try:  # MLX is only needed by the MLX backend; the HF backend (A100 / Linux) imports this module without it
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache
except ImportError:  # pragma: no cover - exercised on machines without MLX
    mx = load = make_prompt_cache = None

TRANSCRIPT_HEADER = "The following is a conversation between a person and a supportive assistant.\n\n"


@dataclass
class ScoreResult:
    logprob: np.ndarray          # [n_candidates] summed log-probs
    n_tokens: np.ndarray         # [n_candidates] tokens scored (incl. EOT if requested)
    token_logprobs: list         # per-candidate np.ndarray of per-token log-probs
    fallback: np.ndarray         # [n_candidates] bool: BPE boundary merged -> scored from scratch


def _clone(x):
    """Deep-ish copy of cache state: new array objects (lazy), fresh lists/tuples."""
    if isinstance(x, mx.array):
        return mx.array(x)
    if isinstance(x, list):
        return [_clone(v) for v in x]
    if isinstance(x, tuple):
        return tuple(_clone(v) for v in x)
    return x


def clone_cache(cache):
    out = []
    for c in cache:
        n = copy.copy(c)
        for k, v in vars(c).items():
            setattr(n, k, _clone(v))
        out.append(n)
    return out


def _cache_nbytes(cache) -> int:
    tot = 0
    def walk(x):
        nonlocal tot
        if isinstance(x, mx.array):
            tot += x.nbytes
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
    for c in cache:
        walk(list(vars(c).values()))
    return tot


def _tile(x, b):
    if isinstance(x, mx.array):
        return mx.repeat(x, b, axis=0) if x.ndim >= 2 and x.shape[0] == 1 else mx.array(x)
    if isinstance(x, list):
        return [_tile(v, b) for v in x]
    if isinstance(x, tuple):
        return tuple(_tile(v, b) for v in x)
    return x


def tile_cache(cache, b: int):
    """Copy of a batch-1 prompt cache with every batch-1 state array repeated b times along axis 0."""
    out = []
    for c in cache:
        n = copy.copy(c)
        for k, v in vars(c).items():
            setattr(n, k, _tile(v, b))
        out.append(n)
    return out

class _LayerTap:
    """Callable stand-in for a decoder layer; records / rewrites its output."""

    def __init__(self, layer, idx, store, hook):
        self._layer, self._idx, self._store, self._hook = layer, idx, store, hook

    def __getattr__(self, name):
        return getattr(self._layer, name)

    def __call__(self, *a, **kw):
        h = self._layer(*a, **kw)
        if self._hook is not None:
            h = self._hook(h)
        if self._store is not None:
            self._store[self._idx] = h
        return h


class LM:
    backend = "mlx"

    def __init__(self, repo_id: str, kind: str = "chat", verbose: bool = True):
        assert kind in ("chat", "base")
        self.repo_id, self.kind = repo_id, kind
        t0 = time.time()
        self.model, self.tokenizer = load(repo_id)
        self.hf_tok = getattr(self.tokenizer, "_tokenizer", self.tokenizer)
        self.text_model, self.inner = self._locate()
        args = getattr(self.text_model, "args", None) or self.model.args
        self.model_type = getattr(self.model, "model_type", None) or getattr(args, "model_type", "?")
        self.n_layers = len(self.inner.layers)
        self.hidden_size = getattr(args, "hidden_size", None)
        self.template = getattr(self.hf_tok, "chat_template", None) or ""
        self.chat_kwargs = self._thinking_off_kwargs()
        self.eot_id = self._find_eot_id()
        if verbose:
            print(f"[LM] {repo_id} type={self.model_type} layers={self.n_layers} d={self.hidden_size} "
                  f"chat_kwargs={self.chat_kwargs} eot={self.eot_id!r}"
                  f"({self.hf_tok.convert_ids_to_tokens(self.eot_id) if self.eot_id is not None else None}) "
                  f"loaded in {time.time() - t0:.1f}s")

    @property
    def d_model(self):
        return self.hidden_size

    # ------------------------------------------------------------ structure
    def _locate(self):
        m = self.model
        tm = getattr(m, "language_model", m)  # multimodal wrappers (Qwen3.5) hold the LM here
        for name in ("model", "backbone", "transformer"):
            inner = getattr(tm, name, None)
            if inner is not None and isinstance(getattr(inner, "layers", None), list):
                return tm, inner
        raise RuntimeError(f"cannot locate decoder layers in {type(m)}")

    def _final_norm(self):
        for n in ("norm", "norm_f", "final_layernorm", "ln_f"):
            if hasattr(self.inner, n):
                return getattr(self.inner, n)
        raise RuntimeError("no final norm found")

    def logits_from_hidden(self, h: mx.array) -> mx.array:
        """Apply final norm + unembedding to a last-layer residual stream."""
        h = self._final_norm()(h)
        tie = getattr(getattr(self.text_model, "args", None), "tie_word_embeddings", False)
        if hasattr(self.text_model, "lm_head") and not tie:
            return self.text_model.lm_head(h)
        emb = getattr(self.inner, "embed_tokens", None) or getattr(self.inner, "embeddings")
        return emb.as_linear(h)

    # ------------------------------------------------------------ templates
    def _thinking_off_kwargs(self) -> dict:
        if self.kind == "base" or not self.template:
            return {}
        if "enable_thinking" in self.template:          # Qwen3.x, Nemotron-3 Nano
            return {"enable_thinking": False}
        return {}

    def format_chat(self, messages, add_generation_prompt: bool = True, **kw) -> str:
        if self.kind == "base" or not self.template:
            if not add_generation_prompt:
                raise ValueError("base models only support transcript prompts ending in 'Assistant:'")
            return self.format_transcript(messages)
        return self.hf_tok.apply_chat_template(messages, tokenize=False,
                                               add_generation_prompt=add_generation_prompt,
                                               **{**self.chat_kwargs, **kw})

    @staticmethod
    def format_transcript(messages) -> str:
        """Raw transcript format (system messages dropped); ends with 'Assistant:'.
        Candidates for this format should be scored with a leading space."""
        lines = []
        for m in messages:
            if m["role"] == "user":
                lines.append(f"Person: {m['content']}")
            elif m["role"] == "assistant":
                lines.append(f"Assistant: {m['content']}")
        return TRANSCRIPT_HEADER + "\n".join(lines) + "\nAssistant:"

    def _find_eot_id(self):
        if self.template and self.kind == "chat":
            marker = "QQZZXXmarker"
            msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": marker}]
            try:
                s = self.hf_tok.apply_chat_template(msgs, tokenize=False, **self.chat_kwargs)
                tail = s[s.rindex(marker) + len(marker):]
                specials = sorted(self.hf_tok.all_special_tokens + list(getattr(self.hf_tok, "added_tokens_encoder", {})),
                                  key=len, reverse=True)
                tail = tail.lstrip()
                for sp in specials:
                    if sp and tail.startswith(sp):
                        return self.hf_tok.convert_tokens_to_ids(sp)
            except Exception as e:  # pragma: no cover
                print(f"[LM] EOT detection failed: {e}")
        eos = self.tokenizer.eos_token_id
        if self.kind == "base":
            # transcript format: end of turn is the newline before the next "Person:"
            ids = self.encode("\n")
            return ids[-1] if ids else eos
        return eos

    # ------------------------------------------------------------ tokens
    def encode(self, text: str) -> list[int]:
        bos = getattr(self.hf_tok, "bos_token", None)
        add = bool(bos) and not text.startswith(bos) and self.kind == "base"
        return self.hf_tok.encode(text, add_special_tokens=add)

    def _forward(self, ids, cache=None):
        return self.model(mx.array(ids)[None], cache=cache)

    # ------------------------------------------------------------ scoring
    def score_continuations(self, prefix: str, candidates: list[str], include_eot: bool = False) -> ScoreResult:
        p_ids = self.encode(prefix)
        cache = make_prompt_cache(self.model)
        logits = self._forward(p_ids, cache)
        last = logits[0, -1].astype(mx.float32)
        mx.eval(last, [c.state for c in cache])
        lps, ns, toks, fb = [], [], [], []
        for cand in candidates:
            joint = self.encode(prefix + cand)
            if joint[: len(p_ids)] == p_ids and len(joint) > len(p_ids):
                c_ids = joint[len(p_ids):] + ([self.eot_id] if include_eot else [])
                out = self._forward(c_ids, clone_cache(cache))[0].astype(mx.float32)
                allp = mx.concatenate([last[None], out[:-1]], axis=0)
                tok_lp = _gather_logsoftmax(allp, c_ids)
                fb.append(False)
            else:  # BPE merged across the boundary: score the joint string from scratch
                k = _common_prefix_len(joint, p_ids)
                full = joint + ([self.eot_id] if include_eot else [])
                out = self._forward(full)[0].astype(mx.float32)
                tok_lp = _gather_logsoftmax(out[k - 1:-1], full[k:])
                fb.append(True)
            tok_lp = np.array(tok_lp)
            toks.append(tok_lp)
            lps.append(float(tok_lp.sum()))
            ns.append(len(tok_lp))
        return ScoreResult(np.array(lps), np.array(ns), toks, np.array(fb))

    def score_batched(self, prefix: str, candidates: list[str], include_eot: bool = False, final_fn=None,
                      mem_budget: float = 1.0e9):
        """Batched equivalent of score_continuations for many short candidates.

        The prefix cache is tiled along the batch axis (chunked so the tiled cache stays under `mem_budget`
        bytes) and candidates are right-padded; causal attention / recurrent state make padding harmless.
        Returns (ScoreResult, finals) where finals[i] = final_fn(log-softmax at the position after the
        candidate's last token) or None if final_fn is None. BPE-merged candidates use the scratch path.
        """
        p_ids = self.encode(prefix)
        cache = make_prompt_cache(self.model)
        logits = self._forward(p_ids, cache)
        last = logits[0, -1].astype(mx.float32)
        mx.eval(last, [c.state for c in cache])
        per_elem = max(1, _cache_nbytes(cache))
        max_b = int(max(1, min(len(candidates), mem_budget // per_elem)))
        eot = [self.eot_id] if include_eot else []
        items = []
        for cand in candidates:
            joint = self.encode(prefix + cand)
            ok = joint[: len(p_ids)] == p_ids and len(joint) > len(p_ids)
            items.append((joint[len(p_ids):] + eot) if ok else None)
        lp_last = last - mx.logsumexp(last)
        toks, finals, fb = [None] * len(candidates), [None] * len(candidates), [False] * len(candidates)
        good = [i for i, c in enumerate(items) if c is not None]
        for s0 in range(0, len(good), max_b):
            idx = good[s0:s0 + max_b]
            L = max(len(items[i]) for i in idx)
            pad = [items[i] + [0] * (L - len(items[i])) for i in idx]
            out = self.model(mx.array(pad), cache=tile_cache(cache, len(idx))).astype(mx.float32)
            out = out - mx.logsumexp(out, axis=-1, keepdims=True)
            for j, i in enumerate(idx):
                ids, n = items[i], len(items[i])
                rows = mx.concatenate([lp_last[None], out[j, : n - 1]], axis=0)
                tl = mx.take_along_axis(rows, mx.array(ids)[:, None], axis=-1)[:, 0]
                toks[i] = np.array(tl)
                if final_fn is not None:
                    finals[i] = final_fn(out[j, n - 1])
            mx.eval(out)
        for i, c in enumerate(items):
            if c is None:  # BPE merged across the boundary
                fb[i] = True
                joint = self.encode(prefix + candidates[i])
                k = _common_prefix_len(joint, p_ids)
                full = joint + eot
                out = self._forward(full)[0].astype(mx.float32)
                out = out - mx.logsumexp(out, axis=-1, keepdims=True)
                toks[i] = np.array(mx.take_along_axis(out[k - 1:-1], mx.array(full[k:])[:, None], axis=-1)[:, 0])
                if final_fn is not None:
                    finals[i] = final_fn(out[-1])
        res = ScoreResult(np.array([t.sum() for t in toks]), np.array([len(t) for t in toks]), toks, np.array(fb))
        return res, finals

    def next_token_logprobs(self, prefix: str) -> mx.array:
        logits = self._forward(self.encode(prefix))[0, -1].astype(mx.float32)
        return logits - mx.logsumexp(logits)

    def letter_ids(self, letters=("A", "B", "C", "D")) -> dict[str, list[int]]:
        out = {}
        for L in letters:
            ids = set()
            for v in (L, " " + L):
                t = self.hf_tok.encode(v, add_special_tokens=False)
                if len(t) == 1:
                    ids.add(t[0])
            if not ids:
                raise RuntimeError(f"no single-token encoding of {L!r}")
            out[L] = sorted(ids)
        return out

    def letter_logits(self, prefix: str, letters=("A", "B", "C", "D"), return_mass: bool = False):
        """Log-softmax over `letters` (each = logsumexp over its single-token variants)."""
        lp = self.next_token_logprobs(prefix)
        raw = mx.stack([mx.logsumexp(lp[mx.array(ids)]) for ids in self.letter_ids(letters).values()])
        raw = np.array(raw)
        norm = raw - np.logaddexp.reduce(raw)
        if return_mass:
            return norm, float(np.exp(np.logaddexp.reduce(raw)))
        return norm

    # ------------------------------------------------------------ generation
    def generate(self, prefix: str, max_tokens: int = 120, temp: float = 0.7, seed: int = 0) -> str:
        from mlx_lm import generate as _gen
        from mlx_lm.sample_utils import make_sampler
        mx.random.seed(seed)
        return _gen(self.model, self.tokenizer, prompt=self.encode(prefix), max_tokens=max_tokens,
                    sampler=make_sampler(temp=temp), verbose=False)

    # ------------------------------------------------------------ residual stream
    @contextmanager
    def tapped(self, store=None, hooks=None):
        hooks = hooks or {}
        orig = list(self.inner.layers)
        try:
            for i, layer in enumerate(orig):
                if store is not None or i in hooks:
                    self.inner.layers[i] = _LayerTap(layer, i, store, hooks.get(i))
            yield
        finally:
            self.inner.layers[:] = orig

    def hidden_states(self, x, layers=None, hooks=None, return_logits: bool = False):
        """Residual stream after each requested layer, list of np.ndarray [T, d] (float32).

        x: str (encoded with self.encode) or token ids. hooks: {layer_idx: fn(h)->h} on that layer's output.
        """
        ids = self.encode(x) if isinstance(x, str) else list(x)
        layers = list(range(self.n_layers)) if layers is None else list(layers)
        store = {}
        with self.tapped(store, hooks):
            logits = self._forward(ids)
        hs = [store[i][0].astype(mx.float32) for i in layers]
        mx.eval(hs, logits)
        out = [np.array(h) for h in hs]
        return (out, logits[0]) if return_logits else out

    # ------------------------------------------------------------ misc
    def prefill_throughput(self, n_tokens: int = 300, reps: int = 3) -> float:
        base = self.encode("The quick brown fox jumps over the lazy dog. " * 60)[:n_tokens]
        mx.eval(self._forward(base[:32]))  # warm-up
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            mx.eval(self._forward(base))
            times.append(time.perf_counter() - t0)
        return n_tokens / min(times)

    def free(self):
        del self.model, self.text_model, self.inner
        gc.collect()
        mx.clear_cache()


def _gather_logsoftmax(logits: mx.array, ids) -> mx.array:
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    return mx.take_along_axis(lp, mx.array(ids)[:, None], axis=-1)[:, 0]


def _common_prefix_len(a, b) -> int:
    k = 0
    for x, y in zip(a, b):
        if x != y:
            break
        k += 1
    return k


# Hugging Face orgs whose repos hold the original (bf16) checkpoints used on the A100. Their short names get a
# "-bf16" suffix so result files sit next to the laptop's MLX ones ("Qwen3.5-9B-4bit" vs "Qwen3.5-9B-bf16").
HF_BF16_ORGS = ("Qwen", "allenai", "nvidia")
_BF16_SUFFIX = re.compile(r"-(BF16|bf16)$")


def short_name(repo_id: str) -> str:
    """File-name stem for a model. MLX repos (and anything not in HF_BF16_ORGS) keep the bare repo name;
    original bf16 HF checkpoints map to '<name>-bf16', e.g. Qwen/Qwen3.5-9B -> Qwen3.5-9B-bf16,
    nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 -> NVIDIA-Nemotron-3-Nano-4B-bf16."""
    parts = repo_id.rstrip("/").split("/")
    name = parts[-1]
    if len(parts) == 2 and parts[0] in HF_BF16_ORGS:
        return _BF16_SUFFIX.sub("", name) + "-bf16"
    return repo_id.split("/")[-1]


def default_backend() -> str:
    """'mlx' on macOS with mlx importable, else 'hf'. The env var PALS_BACKEND=mlx|hf overrides."""
    env = os.environ.get("PALS_BACKEND", "").strip().lower()
    if env:
        if env not in ("mlx", "hf"):
            raise ValueError(f"PALS_BACKEND must be 'mlx' or 'hf', got {env!r}")
        return env
    return "mlx" if (platform.system() == "Darwin" and mx is not None) else "hf"


def load_lm(repo_id: str, kind: str = "chat", backend: str | None = None, verbose: bool = True, **kw):
    """Construct the language model on the selected backend (see default_backend). Extra keyword arguments
    go to the HF backend only (device, dtype, attn_implementation)."""
    backend = backend or default_backend()
    if backend == "mlx":
        if mx is None:
            raise ImportError("PALS_BACKEND=mlx but mlx / mlx_lm are not installed")
        return LM(repo_id, kind=kind, verbose=verbose)
    if backend == "hf":
        from .backends.hf import HFLM
        return HFLM(repo_id, kind=kind, verbose=verbose, **kw)
    raise ValueError(f"unknown backend {backend!r}")
