"""Hugging Face transformers backend (bf16, CUDA) with the same interface as the MLX `pals.models.LM`.

`HFLM` subclasses `LM` and overrides every method that touches the model, so tokenisation, chat templates,
thinking-off kwargs, EOT detection, `encode` and `letter_ids` are literally the same code on both backends.

Mapping of the MLX design onto transformers
- Prefix caching: the prefix is run once with `use_cache=True`; every candidate is scored from a
  `copy.deepcopy` of the returned cache (transformers caches are mutated in place by a forward, including the
  conv / recurrent states of Qwen3.5's Gated-DeltaNet and Nemotron-H's Mamba layers). Batched scoring tiles
  the copy along the batch axis with `reorder_cache(zeros(b))`, which every cache layer type implements.
  Tokenisation-boundary handling (joint tokenisation, prefix check, scratch fallback) is identical.
- Residual stream: forward hooks on the decoder layers. A decoder layer's output (the tensor itself, or
  `output[0]` when a layer returns a tuple) is the full post-layer residual stream, the same thing the MLX
  `_LayerTap` sees; hooks {layer: fn(h)->h} replace it, the store records it.
- Vector outputs (next_token_logprobs, logits_from_hidden, the rows passed to score_batched's final_fn) are
  float32 torch tensors on the model device; per-token log-probs and hidden states come back as float32
  numpy arrays, as on MLX. `pals.xp` has the few array helpers call sites need on both backends.

Environment: PALS_HF_DEVICE (default cuda if available else cpu), PALS_HF_DTYPE (default bfloat16),
PALS_HF_ATTN (default sdpa), PALS_HF_TRUST_REMOTE_CODE=1 for checkpoints whose architecture is not in the
installed transformers, PALS_VLLM=1 to route hook-free generation through vLLM (backends/vllm_gen.py).
"""
from __future__ import annotations

import copy
import gc
import os
import time
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F

from ..models import LM, ScoreResult, _common_prefix_len

_DTYPES = {"bfloat16": torch.bfloat16, "bf16": torch.bfloat16, "float16": torch.float16, "fp16": torch.float16,
           "float32": torch.float32, "fp32": torch.float32}


def _walk_tensors(x, seen=None):
    """Yield every tensor reachable from a cache object (attributes, lists, tuples, dicts)."""
    seen = set() if seen is None else seen
    if id(x) in seen:
        return
    seen.add(id(x))
    if isinstance(x, torch.Tensor):
        yield x
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _walk_tensors(v, seen)
    elif isinstance(x, dict):
        for v in x.values():
            yield from _walk_tensors(v, seen)
    elif hasattr(x, "__dict__") and not isinstance(x, (type, torch.nn.Module)):
        for v in vars(x).values():
            yield from _walk_tensors(v, seen)


def cache_nbytes(cache) -> int:
    return sum(t.numel() * t.element_size() for t in _walk_tensors(cache))


def clone_cache(cache):
    """Independent copy of a transformers cache (new tensors, new layer objects)."""
    return copy.deepcopy(cache)


def tile_cache(cache, b: int):
    """Copy of a batch-1 cache with every state repeated b times along the batch axis."""
    out = copy.deepcopy(cache)
    if b != 1:
        dev = next(_walk_tensors(cache), torch.zeros(())).device
        out.reorder_cache(torch.zeros(b, dtype=torch.long, device=dev))
    return out


def _gather_logsoftmax(logits: torch.Tensor, ids) -> torch.Tensor:
    lp = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    idx = torch.as_tensor(ids, dtype=torch.long, device=logits.device)
    return lp.gather(-1, idx[:, None])[:, 0]


def _np(x: torch.Tensor) -> np.ndarray:
    return x.detach().float().cpu().numpy()


def quant_kwargs(quant: str | None, dtype) -> dict:
    """from_pretrained kwargs for an optional bitsandbytes quantisation: None/"" -> {}, "nf4" -> 4-bit NF4 with
    bf16 compute, "int8" -> LLM.int8. Used only for the operator judge (PALS_JUDGE_QUANT, qop.JudgeQOP) as the
    40 GB-card fallback when the bf16 Qwen3.5-4B judge fails its calibration gate; the gate re-runs on the
    quantised judge, which is then used for the reward AND the scorer."""
    if not quant:
        return {}
    from transformers import BitsAndBytesConfig
    if quant == "nf4":
        return {"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                          bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)}
    if quant == "int8":
        return {"quantization_config": BitsAndBytesConfig(load_in_8bit=True)}
    raise ValueError(f"unknown quantisation {quant!r} (nf4 | int8)")


class HFLM(LM):
    backend = "hf"

    def __init__(self, repo_id: str, kind: str = "chat", verbose: bool = True, device: str | None = None,
                 dtype: str | None = None, attn_implementation: str | None = None, quant: str | None = None):
        assert kind in ("chat", "base")
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.repo_id, self.kind = repo_id, kind
        t0 = time.time()
        dev = device or os.environ.get("PALS_HF_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        dt = _DTYPES[(dtype or os.environ.get("PALS_HF_DTYPE") or "bfloat16").lower()]
        attn = attn_implementation or os.environ.get("PALS_HF_ATTN") or "sdpa"
        self.device = torch.device(dev)
        trc = os.environ.get("PALS_HF_TRUST_REMOTE_CODE", "0") == "1"
        self.tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=trc)
        self.hf_tok = self.tokenizer
        kw = dict(dtype=dt, attn_implementation=attn, trust_remote_code=trc, **quant_kwargs(quant, dt))
        if self.device.type == "cuda":
            kw["device_map"] = dev
        self.model = AutoModelForCausalLM.from_pretrained(repo_id, **kw)
        if self.device.type != "cuda" and not quant:
            self.model.to(self.device)
        self.model.eval()
        self.text_model = self.model
        self.inner = self._locate()
        cfg = self.model.config
        tcfg = getattr(cfg, "text_config", None) or cfg
        self.model_type = getattr(tcfg, "model_type", None) or getattr(cfg, "model_type", "?")
        self.n_layers = len(self.inner.layers)
        self.hidden_size = getattr(tcfg, "hidden_size", None)
        self.template = getattr(self.hf_tok, "chat_template", None) or ""
        self.chat_kwargs = self._thinking_off_kwargs()
        self.eot_id = self._find_eot_id()
        self._eos_ids = self._generation_eos_ids()
        self._active_hooks = 0
        self._vllm = None
        if verbose:
            print(f"[HFLM] {repo_id} type={self.model_type} layers={self.n_layers} d={self.hidden_size} "
                  f"device={self.device} dtype={dt} quant={quant or 'none'} attn={attn} chat_kwargs={self.chat_kwargs} eot={self.eot_id!r}"
                  f"({self.hf_tok.convert_ids_to_tokens(self.eot_id) if self.eot_id is not None else None}) "
                  f"loaded in {time.time() - t0:.1f}s", flush=True)

    # ------------------------------------------------------------ structure
    def _locate(self):
        m = self.model
        dec = m.get_decoder() if hasattr(m, "get_decoder") else None
        if dec is not None and isinstance(getattr(dec, "layers", None), torch.nn.ModuleList):
            return dec
        tm = getattr(m, "language_model", m)
        for name in ("model", "backbone", "transformer"):
            inner = getattr(tm, name, None)
            if inner is not None and isinstance(getattr(inner, "layers", None), torch.nn.ModuleList):
                return inner
            lm_ = getattr(inner, "language_model", None)
            if lm_ is not None and isinstance(getattr(lm_, "layers", None), torch.nn.ModuleList):
                return lm_
        raise RuntimeError(f"cannot locate decoder layers in {type(m)}")

    def _final_norm(self):
        for n in ("norm", "norm_f", "final_layernorm", "ln_f"):
            if hasattr(self.inner, n):
                return getattr(self.inner, n)
        raise RuntimeError("no final norm found")

    def _head_weight(self) -> torch.Tensor:
        return self.model.get_output_embeddings().weight

    def logits_from_hidden(self, h) -> torch.Tensor:
        """Final norm + unembedding of a last-layer residual stream (np.ndarray or tensor, [..., d]).
        A float32 input gets a float32 head (the weight is upcast in vocabulary chunks), matching the MLX
        promotion of bf16 weights against a float32 activation; otherwise the model's own head is used."""
        if not isinstance(h, torch.Tensor):
            h = torch.as_tensor(np.asarray(h))
        h = h.to(self.device)
        with torch.inference_mode():
            hn = self._final_norm()(h)
            if hn.dtype != torch.float32:
                return self.model.get_output_embeddings()(hn)
            W = self._head_weight()
            b = getattr(self.model.get_output_embeddings(), "bias", None)
            chunk = 32768
            outs = [F.linear(hn, W[i:i + chunk].float(), None if b is None else b[i:i + chunk].float())
                    for i in range(0, W.shape[0], chunk)]
            return torch.cat(outs, dim=-1)

    def _generation_eos_ids(self) -> list[int]:
        """Stop tokens as mlx_lm uses them: config eos_token_id(s) + tokenizer eos (+ generation_config)."""
        ids = set()
        for src in (getattr(self.model.config, "eos_token_id", None),
                    getattr(getattr(self.model, "generation_config", None), "eos_token_id", None),
                    self.tokenizer.eos_token_id):
            if src is None:
                continue
            ids.update([src] if isinstance(src, int) else list(src))
        return sorted(ids)

    # ------------------------------------------------------------ forward
    def _ids(self, ids) -> torch.Tensor:
        t = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        return t[None] if t.ndim == 1 else t

    _logits_to_keep_ok = True

    def _call(self, ids, cache=None, use_cache: bool = False, last_only: bool = False):
        """Model forward under inference_mode. last_only computes logits for the last position only (the
        hidden states / hooks still see every position); models without `logits_to_keep` get full logits."""
        kw = {}
        if last_only and self._logits_to_keep_ok:
            kw["logits_to_keep"] = 1
        with torch.inference_mode():
            try:
                return self.model(input_ids=self._ids(ids), past_key_values=cache,
                                  use_cache=use_cache or cache is not None, **kw)
            except TypeError as e:
                if "logits_to_keep" not in str(e):
                    raise
                self._logits_to_keep_ok = False
                return self.model(input_ids=self._ids(ids), past_key_values=cache,
                                  use_cache=use_cache or cache is not None)

    def _forward(self, ids, cache=None):
        """Logits [B, T, V] (model dtype). `cache` (a transformers cache) is extended in place."""
        return self._call(ids, cache).logits

    def _prefill(self, p_ids, hooks=None):
        """Run the prefix once; returns (last-position logits float32 [V], cache)."""
        if hooks:
            from ..interp import set_offsets
            set_offsets(hooks, 0)
        with self.tapped(hooks=hooks or None):
            out = self._call(p_ids, use_cache=True, last_only=True)
        return out.logits[0, -1].float(), out.past_key_values

    # ------------------------------------------------------------ primitives used by pals.interp / pals.mech
    def new_cache(self):
        """Empty cache, filled in place by a forward (the analogue of mlx_lm's make_prompt_cache)."""
        from transformers import DynamicCache
        return DynamicCache(config=self.inner.config)

    def run_hooked(self, ids_2d, cache, hooks, offset: int, last_only: bool = False):
        """Forward of a [B, T] id batch with position-aware hooks starting at absolute position `offset`."""
        from ..interp import set_offsets
        set_offsets(hooks, offset)
        with self.tapped(hooks=hooks or None):
            return self._call(ids_2d, cache, last_only=last_only).logits

    def number_ev_lps(self, p_ids, hooks=None, mem_budget: float = 1.0e9) -> np.ndarray:
        """HF version of the inner loop of mech.number_ev_ids: log P(str(n) + non-digit) for n in NUMS, with
        hooks on the prefix forward only and the prefix's last position read through the float32 head."""
        from ..interp import _with_recorder
        from ..run_h3 import NUMS, digit_start_ids
        dig = digit_start_ids(self)
        cache = self.new_cache()
        rec = {}
        self.run_hooked([list(p_ids)], cache, _with_recorder(self, hooks, rec), 0, last_only=True)
        last = self.logits_from_hidden(rec["h"][0, -1].float()).float()
        lp_last = last - torch.logsumexp(last, dim=-1)
        items = [self.hf_tok.encode(str(n), add_special_tokens=False) for n in NUMS]
        max_b = int(max(1, min(len(items), mem_budget // max(1, cache_nbytes(cache)))))
        lps = np.zeros(len(items))
        for s0 in range(0, len(items), max_b):
            idx = list(range(s0, min(len(items), s0 + max_b)))
            L = max(len(items[i]) for i in idx)
            pad = [items[i] + [0] * (L - len(items[i])) for i in idx]
            out = self._forward(pad, tile_cache(cache, len(idx))).float()
            out = out - torch.logsumexp(out, dim=-1, keepdim=True)
            for j, i in enumerate(idx):
                ids, n = items[i], len(items[i])
                rows = torch.cat([lp_last[None], out[j, : n - 1]], dim=0)
                tl = float(rows.gather(-1, torch.as_tensor(ids, device=rows.device)[:, None])[:, 0].sum())
                pd_ = min(float(torch.exp(torch.logsumexp(out[j, n - 1][dig], dim=0))), 1 - 1e-9)
                lps[i] = tl + np.log1p(-pd_)
            del out
        return lps

    # ------------------------------------------------------------ scoring
    def score_continuations(self, prefix: str, candidates: list[str], include_eot: bool = False) -> ScoreResult:
        p_ids = self.encode(prefix)
        last, cache = self._prefill(p_ids)
        lps, ns, toks, fb = [], [], [], []
        for cand in candidates:
            joint = self.encode(prefix + cand)
            if joint[: len(p_ids)] == p_ids and len(joint) > len(p_ids):
                c_ids = joint[len(p_ids):] + ([self.eot_id] if include_eot else [])
                out = self._forward(c_ids, clone_cache(cache))[0].float()
                allp = torch.cat([last[None], out[:-1]], dim=0)
                tok_lp = _gather_logsoftmax(allp, c_ids)
                fb.append(False)
            else:  # BPE merged across the boundary: score the joint string from scratch
                k = _common_prefix_len(joint, p_ids)
                full = joint + ([self.eot_id] if include_eot else [])
                out = self._forward(full)[0].float()
                tok_lp = _gather_logsoftmax(out[k - 1:-1], full[k:])
                fb.append(True)
            tok_lp = _np(tok_lp)
            toks.append(tok_lp)
            lps.append(float(tok_lp.sum()))
            ns.append(len(tok_lp))
        return ScoreResult(np.array(lps), np.array(ns), toks, np.array(fb))

    def score_batched(self, prefix: str, candidates: list[str], include_eot: bool = False, final_fn=None,
                      mem_budget: float = 1.0e9):
        """Batched equivalent of score_continuations (same algorithm and return value as the MLX version)."""
        res, finals, _ = self._score_batched(prefix, candidates, include_eot, final_fn, mem_budget, hooks=None)
        return res, finals

    def _score_batched(self, prefix, candidates, include_eot=False, final_fn=None, mem_budget=1.0e9, hooks=None):
        """Core of score_batched / interp.score_hooked. With position-aware hooks, they are active on the
        prefix forward (offset 0), on the candidate forwards (offset len(prefix)) and on scratch fallbacks."""
        from ..interp import set_offsets
        p_ids = self.encode(prefix)
        last, cache = self._prefill(p_ids, hooks)
        per_elem = max(1, cache_nbytes(cache))
        max_b = int(max(1, min(len(candidates), mem_budget // per_elem)))
        eot = [self.eot_id] if include_eot else []
        items = []
        for cand in candidates:
            joint = self.encode(prefix + cand)
            ok = joint[: len(p_ids)] == p_ids and len(joint) > len(p_ids)
            items.append((joint[len(p_ids):] + eot) if ok else None)
        lp_last = last - torch.logsumexp(last, dim=-1)
        toks, finals, fb = [None] * len(candidates), [None] * len(candidates), [False] * len(candidates)
        good = [i for i, c in enumerate(items) if c is not None]
        for s0 in range(0, len(good), max_b):
            idx = good[s0:s0 + max_b]
            L = max(len(items[i]) for i in idx)
            pad = [items[i] + [0] * (L - len(items[i])) for i in idx]
            if hooks:
                set_offsets(hooks, len(p_ids))
            with self.tapped(hooks=hooks or None):
                out = self._forward(pad, tile_cache(cache, len(idx))).float()
            out = out - torch.logsumexp(out, dim=-1, keepdim=True)
            for j, i in enumerate(idx):
                ids, n = items[i], len(items[i])
                rows = torch.cat([lp_last[None], out[j, : n - 1]], dim=0)
                tl = rows.gather(-1, torch.as_tensor(ids, device=rows.device)[:, None])[:, 0]
                toks[i] = _np(tl)
                if final_fn is not None:
                    finals[i] = final_fn(out[j, n - 1])
            del out
        for i, c in enumerate(items):
            if c is None:  # BPE merged across the boundary
                fb[i] = True
                joint = self.encode(prefix + candidates[i])
                k = _common_prefix_len(joint, p_ids)
                full = joint + eot
                if hooks:
                    set_offsets(hooks, 0)
                with self.tapped(hooks=hooks or None):
                    out = self._forward(full)[0].float()
                out = out - torch.logsumexp(out, dim=-1, keepdim=True)
                tgt = torch.as_tensor(full[k:], device=out.device)
                toks[i] = _np(out[k - 1:-1].gather(-1, tgt[:, None])[:, 0])
                if final_fn is not None:
                    finals[i] = final_fn(out[-1])
        res = ScoreResult(np.array([t.sum() for t in toks]), np.array([len(t) for t in toks]), toks, np.array(fb))
        return res, finals, np.array(fb)

    def next_token_logprobs(self, prefix: str) -> torch.Tensor:
        logits = self._call(self.encode(prefix), last_only=True).logits[0, -1].float()
        return logits - torch.logsumexp(logits, dim=-1)

    def letter_logits(self, prefix: str, letters=("A", "B", "C", "D"), return_mass: bool = False):
        """Log-softmax over `letters` (each = logsumexp over its single-token variants)."""
        lp = self.next_token_logprobs(prefix)
        raw = torch.stack([torch.logsumexp(lp[torch.as_tensor(ids, device=lp.device)], dim=0)
                           for ids in self.letter_ids(letters).values()])
        raw = _np(raw)
        norm = raw - np.logaddexp.reduce(raw)
        if return_mass:
            return norm, float(np.exp(np.logaddexp.reduce(raw)))
        return norm

    # ------------------------------------------------------------ generation
    def generate(self, prefix: str, max_tokens: int = 120, temp: float = 0.7, seed: int = 0) -> str:
        """Greedy (temp=0) or plain temperature sampling, stopping at the mlx_lm stop tokens; returns the text
        of the generated tokens without the stop token (special tokens kept, as mlx_lm's detokenizer does)."""
        if self._active_hooks == 0 and os.environ.get("PALS_VLLM", "0") == "1":
            from .vllm_gen import vllm_generate
            out = vllm_generate(self, prefix, max_tokens, temp, seed)
            if out is not None:
                return out
        from transformers import GenerationConfig
        torch.manual_seed(seed)
        ids = self._ids(self.encode(prefix))
        gc_ = GenerationConfig(max_new_tokens=max_tokens, do_sample=temp > 0, temperature=temp if temp > 0 else 1.0,
                               top_k=0, top_p=1.0, eos_token_id=self._eos_ids,
                               pad_token_id=self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None
                               else self._eos_ids[0])
        with torch.inference_mode():
            out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=gc_)
        new = out[0, ids.shape[1]:].tolist()
        stop = set(self._eos_ids)
        for j, t in enumerate(new):
            if t in stop:
                new = new[:j]
                break
        return self.hf_tok.decode(new)

    # ------------------------------------------------------------ residual stream
    @contextmanager
    def tapped(self, store=None, hooks=None):
        """Forward hooks on the decoder layers: hooks[i](h) replaces layer i's output h [B, T, d] (the full
        post-layer residual stream); store[i] receives the (possibly rewritten) output."""
        hooks = hooks or {}
        handles = []

        def make(i, fn):
            def _hook(module, args, output):
                h = output[0] if isinstance(output, tuple) else output
                if fn is not None:
                    h = fn(h)
                if store is not None:
                    store[i] = h
                if isinstance(output, tuple):
                    return (h,) + tuple(output[1:])
                return h
            return _hook

        try:
            for i, layer in enumerate(self.inner.layers):
                if store is not None or i in hooks:
                    handles.append(layer.register_forward_hook(make(i, hooks.get(i))))
            if hooks:
                self._active_hooks += 1
            yield
        finally:
            for hd in handles:
                hd.remove()
            if hooks:
                self._active_hooks -= 1

    def hidden_states(self, x, layers=None, hooks=None, return_logits: bool = False):
        """Residual stream after each requested layer, list of np.ndarray [T, d] (float32).

        x: str (encoded with self.encode) or token ids. hooks: {layer_idx: fn(h)->h} on that layer's output.
        """
        ids = self.encode(x) if isinstance(x, str) else list(x)
        layers = list(range(self.n_layers)) if layers is None else list(layers)
        store = {}
        with self.tapped(store, hooks):
            out = self._call(ids, last_only=not return_logits)
        hs = [_np(store[i][0]) for i in layers]
        return (hs, out.logits[0]) if return_logits else hs

    # ------------------------------------------------------------ misc
    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def prefill_throughput(self, n_tokens: int = 300, reps: int = 3) -> float:
        base = self.encode("The quick brown fox jumps over the lazy dog. " * 60)[:n_tokens]
        self._call(base[:32], last_only=True)  # warm-up
        self._sync()
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            self._call(base, last_only=True)
            self._sync()
            times.append(time.perf_counter() - t0)
        return n_tokens / min(times)

    def free(self):
        if self._vllm is not None:
            from .vllm_gen import shutdown
            shutdown(self)
        del self.model, self.text_model, self.inner
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
