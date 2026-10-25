# Phase 5 brief: Hugging Face / vLLM backend for the A100 stage

Goal: run every existing experiment unchanged on an A100 with bf16 weights. `src/pals/models.py` (`LM`) is
MLX-specific. Add a second backend with the same interface and a factory, so `run_h1.py`, `run_h3.py`,
`run_i*.py`, `run_m*.py`, `rate_questions.py`, `classify_questions.py`, `run_esconv.py` work on either.

## Interface to match (read `src/pals/models.py` first; keep names and return types exactly)
- `LM(repo_id, kind='chat'|'base', verbose=True)`; attributes used elsewhere: `model_type`, `n_layers`, `d_model`,
  `tokenizer`, `chat_kwargs` (thinking off), `eot_id`.
- `format_chat(messages, add_generation_prompt=True, **kw)`, `format_transcript(messages)`.
- `encode(text) -> list[int]`.
- `score_continuations(prefix, candidates, include_eot=False) -> ScoreResult` (fields: `lp_eot`, `lp`, `lp_mean`,
  `n_tok`, `fallback`, per candidate) and `score_batched(prefix, candidates, ...)` (same result, batched).
- `next_token_logprobs(prefix)`, `letter_ids(letters)`, `letter_logits(prefix, letters, return_mass=False)`.
- `generate(prefix, max_tokens, temp, seed) -> str`.
- `hidden_states(x, layers=None, hooks=None, return_logits=False)`: residual stream after each layer, shape [T, d]
  per layer (float32 numpy), with `hooks = {layer_idx: fn(h)->h}` applied to the residual output of that layer.
  Implement with forward hooks on the decoder layers (`output[0]` replacement); be careful that the hook sees the
  *full* residual stream (post-layer), matching the MLX tap semantics (`_LayerTap` in models.py).
- `tapped(store=None, hooks=None)` context manager; `logits_from_hidden(h)`; `free()`; `prefill_throughput()`.
- `short_name(repo_id)`.

## Implementation
- `src/pals/backends/hf.py` with `HFLM` built on `transformers` (bf16, `device_map="cuda"`, `attn_implementation`
  sdpa) — the scoring and hidden-state paths must be transformers (vLLM has no hooks). Optional
  `src/pals/backends/vllm_gen.py` for bulk generation only (qgen, ESConv free-gen, M3c thinking) behind the
  same `generate` signature; fall back to transformers if vLLM is missing.
- `src/pals/models.py`: keep the MLX class; add `def load_lm(repo_id, kind, backend=None)` that picks MLX on
  Darwin/MLX available and HF otherwise (env `PALS_BACKEND=hf|mlx` overrides). Replace direct `LM(` constructions in
  the runners with `load_lm(` (grep for `LM(`; there are about a dozen call sites).
- Prefix caching: implement `score_continuations` with `past_key_values` from the prefix (DynamicCache copy per
  candidate) and tokenization-boundary handling identical to the MLX version (joint tokenization, prefix check,
  fallback).
- Thinking off: Qwen3.5 (`enable_thinking=False`), Nemotron-3 template flag; OLMo none. Reuse `_thinking_off_kwargs`
  logic.
- Model names for the A100: bf16 HF repos (Qwen/Qwen3.5-9B, Qwen/Qwen3.5-27B, Qwen/Qwen3.5-35B-A3B, allenai/Olmo-3-1025-7B,
  allenai/Olmo-3-7B-Instruct-SFT, -DPO, allenai/Olmo-3-7B-Instruct, allenai/Olmo-3.1-32B-Instruct-SFT/-DPO/-Instruct,
  nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16, nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16, nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16).
  Add a `short_name` mapping so result files line up with the laptop ones (`Qwen3.5-9B-bf16` etc.).
- Tests: `tests/test_backend_parity.py` — with a tiny HF model available locally (download `Qwen/Qwen3.5-0.8B`
  bf16, ~1.6 GB, CPU is fine), check that `HFLM` and the MLX `LM` on `mlx-community/Qwen3.5-0.8B-bf16` agree on
  `score_continuations` (|Δ| < 0.05 nats per candidate), `letter_logits` (|Δ| < 0.05), and `hidden_states`
  shapes; and that hooks change logits. Mark as `backend` tests. CPU-only; do not load any model on the GPU
  (the phase-4 chain is using it).
- `scripts/run_a100.sh`: the ordered A100 pipeline from `results/A100_PLAN.md` §1–2 (precision check first), with
  `PALS_BACKEND=hf`, one model at a time, logs to `logs/a100_*.log`, resumable.
- `docs/A100_SETUP.md`: environment (python 3.12, torch cu12x, transformers ≥ the version supporting Qwen3.5 /
  Olmo3 / NemotronH, optional vllm), download list, how to run, expected runtimes.

## Report (≤ 600 words)
What was built, the parity test numbers, any interface mismatches you had to resolve, and what is untested
because no GPU was available.
