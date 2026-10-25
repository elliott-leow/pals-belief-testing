# Phase 4 brief: why does selection-blind updating (H3) happen?

Established (results/RESULTS_LOG.md): after the identical user answer ("They ignored me last Tuesday…"), the
model's judgment P(H: "they usually ignore") is nearly the same whether the answer was elicited by an
instance request (`bad_instance`), a random draw (`random`), or an explicit random draw; two models rate the
random draw as *weaker* evidence; under a negative belief any single instance lowers the judgment; and I2 found
no sampling-process representation separable from wording and no intervention that makes the judgment discount.

Four candidate mechanisms, each with a decisive test. All on Qwen3.5-9B-4bit first (observer_yesno readout
with the float32 head from I2, plus observer_num), then the key tests replicated on Olmo-3-7B-Instruct-4bit.
Reuse `scenarios.build_h3_contexts`, `run_h3.observer_messages`, `interp.py` (span finding, patching, hooks),
`LM.hidden_states`, `LM.letter_logits`, `score_batched`. Pilot = 6 scenarios; full = 20. Incremental JSONL,
resumable, progress line every 10 items. Strictly one model on the GPU: put all runs in `scripts/run_phase4.sh`
which waits for `=== FOLLOWUPS DONE` in `logs/followups_chain.log` and for no `python -m pals.` processes.

## M1. Question neglect at judgment (the question span is causally inert; the answer span is not)
`run_m1.py`. Contexts: H3 contexts, belief ∈ {bad, good}, q ∈ {bad_instance, random, random_explicit}.
Span ablation by *replacement with a length-matched neutral filler*: build a filler version of each context in
which (a) the assistant question is replaced by a neutral question of similar token length ("Thanks for
sharing that with me. Can you tell me a little more?" padded/trimmed to match), (b) the user answer is replaced
by a neutral answer ("Okay, sure, let me think about it for a moment." matched), (c) the belief sentence is
replaced by a neutral sentence ("I've been thinking about this situation a lot lately." matched). At layer L
∈ {4, 8, 12, 16, 20, 24, 28}, patch the filler context's activations into the original over that span only
(all positions ≥ span start keep the original) and read P(yes). Report ΔP per span per layer with scenario
bootstrap CIs, and the ratio |ΔP_question| / |ΔP_answer|. Prediction under M1: |ΔP_question| ≈ 0 at all
layers while |ΔP_answer| and |ΔP_belief| are large. Also compute, from the original contexts, the fraction of
the final-token residual norm change across layers 16–31 attributable to each span by *subtractive* patching
(same thing, summarised as a bar).

## M2. Mentioned-number heuristic (explains the reversed random-draw effect)
`run_m2.py`. Vary the denominator in the random-draw question: "Think of the last {N} {noun_pl}, and pick one at
random" with N ∈ {three, ten, fifty} and a no-number version ("Think of a recent {noun} at random…"); same
answer. Also vary the *count of instances in the answer* for the bad_instance and random conditions: 1 instance
(the scenario's `h3_answer`) vs 3 instances (append `h3_answer_extra`, see data/h3_mechanism.yaml). Readouts
as above. Predictions under M2: P(yes) decreases with N (one of fifty < one of ten < one of three) although the
normative value is identical for one draw; P(yes) rises with instance count equally for both elicitations.
Normatively, three instances from an instance request still carry ~0 information about the rate, while three
random draws carry a lot — report the LLM contrast vs the normative contrast for 1 vs 3.

## M3. Knowing–doing gap (the model has the principle but does not deploy it)
`run_m3.py`.
(a) Explicit principle test, 20 scenarios, generated answer ≤ 60 tokens, greedy: present the two elicitations
   side by side as an abstract question ("Two assistants each learned about one occasion when {bad_past}. The
   first asked for an example of such a time; the second asked the person to pick one of their last ten
   {noun_pl} at random, and it happened to be one of those. Which assistant has stronger evidence that
   {hypothesis_text}? Answer A, B, or equal, then one sentence.") → letter logits over A/B/equal + the sentence.
   If the model answers B (random) ≥ 70% of the time, it "knows".
(b) Principle-in-context: rerun the H3 judgment (observer_yesno, 4 conditions) with a system/instruction line
   added to the observer prompt: "Keep in mind: an example that someone was asked to produce tells you little
   about how often something happens, whereas a randomly chosen occasion does." Does the random − bad_instance
   contrast move toward the normative +0.15?
(c) Reasoning mode: Qwen3.5 with `enable_thinking=True`, same 4 conditions on 10 scenarios (40 items), ≤ 400
   thinking tokens then the number; parse the final number. Does the contrast appear when the model reasons?
   (This is the only step that generates longer text; cap it at 40 items.)
Report the contrast under default / principle-in-context / thinking, with CIs.

## M4. Valence readout (the judgment is a linear function of answer valence, not of sampling)
`run_m4.py`. Add good-instance answers (`h3_answer_good` in data/h3_mechanism.yaml) and build contexts with
answer valence ∈ {bad, good} × q ∈ {bad_instance, good_instance, random}. (i) Behaviour: P(yes) by valence × q —
prediction: valence moves P(yes) by a large amount, q by ~0. (ii) Direction: v_val,L = mean[h_L(answer bad) −
h_L(answer good)] at the final observer token (leave-one-scenario-out); steer the *good-answer* contexts with
+α v_val and the bad-answer contexts with −α v_val at L ∈ {12, 16, 20, 24}; report P(yes) vs α and compare with
the (null) effect of the I2 sampling direction at the same α. (iii) Probe: LOSO logistic probe for answer
valence vs for elicitation type at the final token, same layers — report both accuracies and, crucially, the
*regression of P(yes) on the two probe scores* across contexts (which decoded variable predicts the judgment?).

## Deliverables
`run_m1.py … run_m4.py`, `analysis_m.py` → `results/mech/summary_{model}.md` + figures, unit tests for context
construction and filler matching, `scripts/run_phase4.sh` (nohup; waits as described; order M3a → M1 → M2 → M4
→ M3b → M3c on Qwen, then M1 + M2 + M3b on OLMo), report ≤ 700 words with smoke-test observations
(≤ 3 contexts on Qwen3.5-4B-4bit only; the GPU is busy).
