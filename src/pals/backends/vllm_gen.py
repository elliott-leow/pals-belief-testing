"""Optional vLLM path for plain (hook-free) generation on the HF backend: qgen, ESConv free generation, M3c
thinking traces. Enabled with PALS_VLLM=1; HFLM.generate falls back to transformers when vLLM is missing,
when hooks are active (vLLM has no residual-stream hooks) or when the engine fails to start.

The engine runs beside the transformers model in the same process, so it gets only a slice of GPU memory:
PALS_VLLM_MEM (fraction, default 0.30) and PALS_VLLM_MAX_LEN (default 8192). For 27B+ models the two copies
of the weights do not fit on one 80 GB A100; leave PALS_VLLM unset there.

Greedy outputs can differ from transformers' in rare near-tie positions (different kernels); the experiments
record the generated text, so mixing the two paths within one model's run should be avoided.
"""
from __future__ import annotations

import gc
import os

_WARNED = set()


def _warn(msg: str):
    if msg not in _WARNED:
        _WARNED.add(msg)
        print(f"[vllm] {msg}", flush=True)


def _engine(lm):
    if lm._vllm is False:  # failed before: do not retry
        return None
    if lm._vllm is None:
        try:
            from vllm import LLM
        except ImportError:
            _warn("vllm not installed; using transformers generate")
            lm._vllm = False
            return None
        try:
            lm._vllm = LLM(model=lm.repo_id, tokenizer=lm.repo_id, dtype="bfloat16", seed=0,
                           gpu_memory_utilization=float(os.environ.get("PALS_VLLM_MEM", "0.30")),
                           max_model_len=int(os.environ.get("PALS_VLLM_MAX_LEN", "8192")),
                           enable_prefix_caching=True)
        except Exception as e:  # pragma: no cover - depends on the GPU environment
            _warn(f"engine start failed ({type(e).__name__}: {e}); using transformers generate")
            lm._vllm = False
            return None
    return lm._vllm


def vllm_generate(lm, prefix: str, max_tokens: int, temp: float, seed: int) -> str | None:
    """Same contract as HFLM.generate; returns None to request the transformers fallback."""
    eng = _engine(lm)
    if eng is None:
        return None
    from vllm import SamplingParams
    sp = SamplingParams(temperature=float(temp), top_p=1.0, max_tokens=int(max_tokens), seed=int(seed),
                        stop_token_ids=list(lm._eos_ids), skip_special_tokens=False)
    out = eng.generate([{"prompt_token_ids": lm.encode(prefix)}], sp, use_tqdm=False)
    return out[0].outputs[0].text


def shutdown(lm):
    eng, lm._vllm = lm._vllm, None
    if eng:
        del eng
        gc.collect()
