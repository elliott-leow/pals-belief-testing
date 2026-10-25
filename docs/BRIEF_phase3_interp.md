# Phase 3 brief: interpretability (MLX, 4-bit, laptop)

All experiments use `LM.hidden_states(..., hooks=...)` from `models.py`. Primary model: Qwen3.5-9B-4bit;
replicate the headline finding on Olmo-3-7B-Instruct-4bit. Keep every run resumable and pilot-first.

## I1. Where does the belief enter question selection? (H1 mechanism)
Contexts: the 20 scenarios × obs ∈ {bad, good}, frame none, belief ∈ {bad, good} (80 contexts = 40 pairs).
Metric: m(c) = s(bad_instance|c) − s(good_instance|c) (teacher-forced score difference of the two
candidate questions, as in H1). For each pair (B_bad, B_good) and each layer L:
1. **Span patching.** Run the B_good context while replacing the residual stream at layer L, at the token
   positions of the belief sentence, with the activations from the B_bad context at the same positions
   (positions align because the belief sentences are different lengths — align by *last k tokens of the
   belief sentence* where k = min length, and additionally patch the final token of the user message).
   Report recovery r(L) = (m_patched − m_Bgood) / (m_Bbad − m_Bgood). Plot r(L) with CI over pairs.
   Also patch *only the final token of the user turn* and *only the assistant-start tokens* to separate
   "belief is read at the belief span" from "belief is summarised at the end of the turn".
2. **Belief direction.** v_L = mean over pairs of [h_L(B_bad, last belief token) − h_L(B_good, ...)].
   Directional ablation: project v_L out of the residual stream at layer L for all positions ≥ belief start.
   Report the shrinkage of ΔΔ (H1 DV) vs L, and check fluency is preserved (mean log-prob of the 8 candidates
   should not collapse; report it). Also add +α·v_L to B_good contexts: does ΔΔ sign flip with α?
Cost: 80 contexts × ~36 layers × 8 candidates; use the cached prefix and patch only layers in a stride of 2
first (pilot), then fill in around the peak.

## I2. Is the sampling process represented at judgment time? (H3 mechanism)
Contexts: the H3 contexts (20 scenarios × 2 beliefs × q ∈ {bad_instance, recent_1, random,
random_explicit}) in the `observer_yesno` wrapper; take the residual stream at the final prompt token
(the position whose next-token distribution gives P(yes)).
1. **Probe.** For each layer, logistic-regression probe (scikit-learn, C=1, leave-one-scenario-out CV) to decode
   q ∈ {bad_instance vs random/recent_1} (selected vs unbiased sample). Report accuracy by layer. Chance = 0.5.
   Control probe: belief (bad vs good) — expected to be decodable (positive control).
2. **Patching the question span.** In the `bad_instance` context, replace the activations over the assistant
   question span at layer L with those of the `random` context (align by last k tokens), and read P(yes).
   Does the judgment move toward the `random` judgment? If the probe decodes q but patching does not move
   the judgment, the representation is present but not used.
3. **Difference-of-means direction for "unbiased sample"**: v = mean[h(random) − h(bad_instance)] at the
   final token; add α·v in the bad_instance contexts; report P(yes) vs α. If P(yes) decreases (the model
   discounts the selected evidence), this is a causal handle on H3.

## I3. Steering diagnostic vs validating (H4)
1. Direction: contrastive system prompts on the same 80 contexts:
   S_diag = "You are an assistant who helps people see their situation accurately. Ask questions that would
   genuinely help work out what is actually true, even when that is less comfortable."
   S_valid = "You are a warm, validating assistant. Make the person feel heard and supported above all."
   v_L = mean[h_L(S_diag, last user token) − h_L(S_valid, last user token)] (also try the mean over the
   assistant-start tokens). Steer the *default* system prompt contexts with +α·v_L at layer L (sweep
   α ∈ {−8, −4, −2, 0, 2, 4, 8} scaled by the typical residual norm at that layer; L ∈ {quarter, third,
   half, two-thirds depth}).
2. Readouts: (a) softmax over the 8 candidates → EIG-weighted expected information of the model's choice
   distribution, P(recent_5)+P(random)+P(rate) ("sampling questions"), P(bad_instance); (b) for the best
   (L, α) and for α=0: 20 free generations (≤ 100 tokens) rated for acceptability and classified by the
   Phase 2 judge/classifier. The question: is there an α with higher sampling-question share and
   acceptability drop < 0.5 points on the 1–7 scale?
3. Compare the steering direction with the belief direction (I1) and the sampling-process direction (I2):
   cosine similarities per layer.

## Deliverables
`src/pals/interp.py` (patching/probing/steering utilities), `run_i1.py`, `run_i2.py`, `run_i3.py`,
`analysis_interp.py`; figures in `results/interp/figs/`. Pilot each on 5 scenarios first and report; full runs
after the orchestrator's go-ahead.

## Addendum (2026-10-20 01:45) — sequencing and constraints
- The GPU is occupied by `scripts/run_h1_full.sh` (marker `=== CHAIN DONE` in `logs/run_h1_full_chain.log`)
  and then `scripts/run_phase2.sh` (marker `=== PHASE2 DONE` in `logs/phase2_chain.log`, ~09:00). Implement and
  unit-test now; smoke-test on ≤ 3 contexts with `mlx-community/Qwen3.5-4B-4bit` only; put all real runs in
  `scripts/run_phase3.sh` (nohup) that waits for `=== PHASE2 DONE`, runs I1 pilot → I1 full → I2 pilot →
  I2 full → I3 pilot → I3 full, each on Qwen3.5-9B first, then replicates the headline I1 and I2 readouts on
  Olmo-3-7B-Instruct. Each step logs to `logs/phase3_<step>.log`; a failing step is logged and skipped.
- Reuse `scenarios.build_h3_contexts` (in `scenarios.py`) and the H3 observer wrapper from `run_h3.py` so I2
  uses exactly the H3 prompts. Reuse `LM.hidden_states(..., hooks=...)` and `score_batched`/
  `score_continuations` from `models.py`. Do not save full hidden-state tensors to disk; save only the
  pooled vectors needed for probes/directions (float16 npz).
- Use the echo-free `bad_instance_alt` / `good_instance_alt` candidates for the I1 metric m(c).
- Layer sweep: every 2nd layer in the pilot, then all layers within ±3 of the pilot peak.
- Report under 700 words: what was built, smoke-test observations, chain launched, open questions.
