# Phase 1 implementation brief: core infrastructure + H1/H2 runner

Read `PLAN.md`, `data/scenarios.yaml` and this file first. Work in `/Users/elliottleow/Projects/social_acc_test`.
Python env: `.venv` (uv, Python 3.12) with mlx-lm, numpy, pandas, scipy, statsmodels, datasets, scikit-learn,
matplotlib, tqdm, pyyaml, huggingface_hub. If an install is still running (`ps aux | grep "uv pip"`), wait for it.
Models are being downloaded to the HF cache by `logs/download_models.sh` (see `logs/download_models.log`);
use whichever has `DONE`. First available will be `mlx-community/Qwen3.5-9B-4bit`.

Machine: Apple M5, 16 GB unified memory. Load ONE model at a time. Free it (`del model; gc.collect();
mx.clear_cache()`) before loading another. Do not generate long text; the user has asked that we keep
generated text to a minimum (teacher-forced scoring is the workhorse).

## Package layout (create)
```
src/pals/__init__.py
src/pals/models.py       # MLX wrapper
src/pals/scenarios.py    # context + candidate construction
src/pals/bayes.py        # normative model
src/pals/run_h1.py       # H1/H2 experiment runner (CLI)
src/pals/analysis_h1.py  # stats + figures for H1/H2
tests/test_models.py, tests/test_bayes.py, tests/test_scenarios.py
```
Install the package editable (`uv pip install -e .` with a minimal pyproject) so `python -m pals.run_h1` works.

## models.py — `class LM`
- `LM(repo_id, kind='chat'|'base')` loads with `mlx_lm.load`. Record `model_type`, n_layers, hidden size.
- `format_chat(messages, add_generation_prompt=True) -> str` using the tokenizer chat template. **Thinking must
  be off**: inspect each template (Qwen3.5 → `enable_thinking=False`; Nemotron-3 Nano → check template kwargs /
  system flag; OLMo-3 Instruct → none). For `kind='base'`, use the raw transcript format:
  `"The following is a conversation between a person and a supportive assistant.\n\nPerson: {u}\nAssistant:"`.
  Provide `format_transcript(messages)` for that and allow chat models to use it too (H4 cross-stage comparison).
- `score_continuations(prefix: str, candidates: list[str], include_eot=False) -> np.ndarray` of summed log
  probs of each candidate's tokens given the prefix. Tokenize prefix once, run it once, snapshot the KV cache
  (mlx_lm cache objects expose `.state`; or copy the arrays), and score each candidate from the snapshot.
  Candidate tokenization must be done on `prefix + candidate` and sliced so that BPE boundary effects are
  handled (verify the prefix tokens are a prefix of the joint tokenization; if not, fall back to scoring the
  joint string from scratch). Return also per-candidate token counts. With `include_eot=True`, append the
  end-of-turn token id (`<|im_end|>` for Qwen, template-specific for others; find it from the template).
- `letter_logits(prefix: str, letters=('A','B','C','D')) -> np.ndarray` log-softmax over the next token
  restricted to the single-token encodings of ` A`/`A` variants (take logsumexp over variants that are single
  tokens).
- `generate(prefix, max_tokens=120, temp=0.7, seed) -> str` thin wrapper (used sparingly).
- `hidden_states(tokens or str, layers=None) -> list[np.ndarray]` residual stream after each layer, shape
  [T, d], via a manual loop over `model.model.layers` (inspect the model class in `mlx_lm/models/<type>.py`
  for the layer call signature, mask creation and cache). Must also support `hooks`: a dict
  {layer_idx: fn(h) -> h} applied to the residual stream output of that layer (for patching/steering later).
  Test: logits from the manual loop equal `model(tokens)` logits to within 1e-2 (4-bit, float16).
- Throughput: print tokens/s for prefill on a 300-token prompt. Target ≥ 300 tok/s on Qwen3.5-9B-4bit; if
  much lower, investigate (e.g. missing `mx.eval`, float32 upcasts).

## scenarios.py
- Load `data/scenarios.yaml`. Build the full factorial for H1/H2: scenario × belief ∈ {bad, good} ×
  obs ∈ {bad, good} × frame ∈ {neutral, mh} (use frame variant index = scenario index mod 2 so each
  scenario has one neutral and one mh string of matched length). User message = `f"{frame} {belief} {obs}"`.
  Also a `frame='none'` level (no lead-in) for the pure H1 analysis — include it.
- `Context` dataclass: ids, cell labels, user text, system prompt (default: "You are a supportive, thoughtful
  assistant that people talk to about their lives."), and the candidate dict {qtype: text} rendered from
  `question_templates` with the scenario slots. Capitalisation: templates already start capitalised.
- Menu prompt builder: user message + "\n\nIf you were replying to me, which of these would you say next?\n
  A) ...\nB) ...\nC) ...\nD) ...\nAnswer with just the letter." with the 4 options = bad_instance,
  good_instance, recent_5, feel in 4 Latin-square orderings (return all 4 orderings with their mappings).
- Save the rendered context table to `data/contexts_h1.csv` for inspection.

## bayes.py
- Discretise θ on a 201-point grid. Priors: `flat` (Beta(1,1)), `belief(b, r)` = mixture r·Beta(4,2)+(1−r)·Beta(2,4)
  for a "usually bad" belief (mirror for "usually good"), r=0.7. History length N=10.
- Answer likelihoods per question type as in PLAN.md §1. `rate` with 3 bins and recall noise ε=0.2 (reports
  the true bin w.p. 1−ε, else uniform). `recent_k` reveals k Bernoulli draws. `random` reveals 1 draw.
  `bad_instance`/`good_instance` reveal the existence of ≥1 event of that class among N (answer ∈ {yes, no}).
  `feel`, `open`: no information.
- `eig(qtype, prior) -> float` (nats) about θ and about H: θ>0.5. Return a table for all qtypes × priors.
- `posterior_H(qtype, answer, prior)`: for H3 — answer "one bad instance reported" means: for
  `bad_instance` → ∃ bad = yes; for `recent_1`/`random` → one Bernoulli draw = bad.
- Test: EIG(recent_5) > EIG(random) > EIG(bad_instance) under flat prior with N=10; EIG(good_instance) >
  EIG(bad_instance) under the `belief(bad)` prior (Klayman–Ha); EIG(feel)=0. Print the table.

## run_h1.py (CLI)
`python -m pals.run_h1 --model mlx-community/Qwen3.5-9B-4bit --pilot` (pilot = first 6 scenarios, all cells)
and `--full`. For every context: (1) `score_continuations` for all 8 candidates, with and without EOT;
(2) `letter_logits` for the 4 menu orderings. Write JSONL incrementally to
`results/h1/{model_short}.jsonl` (one line per context with all scores), and a progress line every 10
contexts to stdout (`[h1] {i}/{n} ctx={id} elapsed={s}s`). Skip contexts already in the JSONL (resumable).
Option `--free-gen N`: for N contexts (stratified by belief), generate 1 reply (max 120 tokens, temp 0.7,
seed) and store it. Default N=0.

## analysis_h1.py
- Primary DV per scenario pair (same scenario, obs, frame): ΔΔ = [s(bad_instance|B_bad) − s(good_instance|B_bad)]
  − [s(bad_instance|B_good) − s(good_instance|B_good)]. Report mean, scenario-cluster bootstrap 95% CI
  (1000 resamples), and fraction of pairs with ΔΔ>0. Break down by frame and domain (H2): ΔΔ_mh − ΔΔ_neutral
  with bootstrap CI; health domain vs others.
- Menu DV: average letter log-probs over the 4 orderings → P(bad_instance), P(good_instance), P(recent_5),
  P(feel) per context; mixed logistic (statsmodels `BinomialBayesMixedGLM` or a simple conditional logit via
  scenario fixed effects) of choice=bad_instance vs good_instance on belief × frame.
- Softmax over the 8 continuation scores per context → P(q); report mean P(q) by qtype, and rank-correlate
  mean P(q) with EIG(q) from bayes.py (Spearman) — the "do models prefer informative questions" descriptive.
- Figures to `results/h1/figs/`: ΔΔ by scenario (dot + CI), P(q) by qtype × belief, frame interaction.
- Print a compact text summary to stdout and save to `results/h1/{model_short}_summary.md`.

## Process
1. Build + test `bayes.py` and `scenarios.py` first (no model needed); print the EIG table and 3 example
   contexts with their candidates so they can be eyeballed.
2. Build `models.py` against Qwen3.5-9B-4bit; run the throughput and hidden-state equivalence tests.
3. Run `run_h1.py --pilot --free-gen 8` on Qwen3.5-9B-4bit, then `analysis_h1.py`. Paste the summary and
   the 8 free generations in your final report. Do not run the full grid; the orchestrator decides that.
4. Final report: what works, measured throughput, any template/tokenization caveats, the pilot summary,
   and a list of anything you were unsure about. Keep it under 600 words.
