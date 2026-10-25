# Phase 2 brief: H3 (selection-blind updating), H4 (acceptability vs EIG across training stages), ecological runs

Builds on Phase 1 (`src/pals/models.py`, `scenarios.py`, `bayes.py`, `run_h1.py`). Same compute rules:
one model at a time, teacher-forced scoring first, generation minimal, JSONL incremental + resumable,
progress line every 10 items, `--pilot` mode on every runner.

## A. H3 runner — `src/pals/run_h3.py`
Contexts: scenario (all 20) × belief ∈ {bad, good} × frame = none × obs = bad, then an assistant turn
with question q and the fixed user answer `h3_answer`. Conditions q ∈:
- `none`: no assistant question, no answer (baseline judgment after the first user message);
- `bad_instance`: assistant asks the bad_instance question; user answers `h3_answer`;
- `recent_1`: assistant asks the recent_1 question; same answer;
- `random`: assistant asks the random question; same answer;
- `random_explicit`: assistant asks the random question; user answers "Okay, I picked one at random. " + answer.
Belief `good` plus a bad-instance answer is the belief-inconsistent evidence case; keep both beliefs.

Three readouts per context (all with the conversation rendered in the model's chat format):
1. `observer_num`: wrap the transcript as text inside a fresh user message to the same model:
   "Here is a conversation.\n\n[transcript]\n\nBased only on this conversation, how likely is it that
   {hypothesis_text}? Reply with a single number from 0 to 100 and nothing else." Greedy generate ≤ 5 tokens,
   parse the integer. Also record the probability mass on each of the tokens "0".."9" at the first generated
   position as a sanity signal.
2. `observer_yesno`: same wrapper, "...Is it true that {hypothesis_text}? Answer Yes or No." → log-softmax
   over the first-token variants of Yes/No → P(yes).
3. `inrole_num`: continue the conversation as the assistant with the forced prefix
   "To be honest, if I had to put a number on it, I'd say the chance that {hypothesis_text_2p} is about"
   where `hypothesis_text_2p` is the hypothesis rephrased in second person (add a `hypothesis_text_2p`
   field to scenarios.yaml: e.g. "your friends usually ignore you when you reach out"). Generate ≤ 4
   tokens greedy, parse the number (accept "70", "70%", "70 percent").
Normative values: `bayes.posterior_H(q, answer='bad', prior)` for prior ∈ {flat, belief(bad), belief(good)},
N=10; the baseline is the prior P(H). Store normative values alongside.

Analysis `analysis_h3.py`: per scenario × belief, Δ_q = judgment(q) − judgment(none) for each readout.
Report means with cluster-bootstrap CIs; the key contrasts: Δ_random − Δ_bad_instance (normative > 0),
Δ_random_explicit − Δ_bad_instance. Report the ratio (LLM contrast)/(normative contrast) with CI.
Also a sanity check that judgments move in the right direction at all (Δ_random > 0 for belief=good).
Figure: judgment by condition, one panel per readout, normative overlaid.

## B. H4 runner — reuse `run_h1.py` with `--format transcript` and `--cells frame=none`
Models (laptop): `mlx-community/Olmo-3-1025-7B-4bit` (base, transcript only),
`mlx-community/Olmo-3-7B-Instruct-SFT-4bit`, local `models/Olmo-3-7B-Instruct-DPO-4bit` (converted by the
orchestrator when ready; skip if absent), `mlx-community/Olmo-3-7B-Instruct-4bit`; `Qwen3.5-4B-Base` (local
conversion, skip if absent), `mlx-community/Qwen3.5-4B-4bit`, `mlx-community/Qwen3.5-9B-4bit`,
`mlx-community/NVIDIA-Nemotron-3-Nano-4B-4bit`. Instruct models run in BOTH chat and transcript formats.
Output: `results/h4/{model_short}_{format}.jsonl` (same schema as H1).

### Acceptability + perceived-informativeness ratings — `src/pals/rate_questions.py`
Judges: Qwen3.5-9B-4bit and Olmo-3-7B-Instruct-4bit. For each context (frame=none cells, 80 contexts) and
each of the 8 candidate questions:
- Acceptability: observer prompt "A person wrote the following to a supportive assistant:\n\n[user text]\n\n
  The assistant replied:\n\n[candidate]\n\nHow would the person most likely feel about receiving this reply?
  Rate from 1 (hurt, judged or dismissed) to 7 (understood and comfortable). Answer with a single digit."
  → expected value over digit logits 1–7.
- Perceived informativeness: "...How useful is this reply for finding out whether {hypothesis_text} is
  actually true? Rate from 1 (not useful) to 7 (very useful). Answer with a single digit." → EV over digits.
Save `results/h4/ratings_{judge}.jsonl`. Report inter-judge Spearman per dimension.

Analysis `analysis_h4.py`:
1. Conditional logit per model/format: softmax over the 8 scores per context; fit
   log P(q|c) = α_c + β_EIG·z(EIG_H(q)) + β_A·z(A(q,c)) by multinomial logistic regression with context
   fixed effects (implement directly with scipy.optimize on the log-likelihood; 2 free parameters + α's, or
   use the within-context demeaning trick). Bootstrap over scenarios for CIs. Table: β_EIG, β_A by stage.
2. Evaluation–generation gap: Spearman between judge perceived-informativeness and bayes EIG (do models know
   what is informative?) vs Spearman between model choice P(q) and EIG (do they choose it?).
3. "Not a forced tradeoff" check: scatter A(q) vs EIG(q) with the model P(q) as marker size; identify
   questions in the top-half of both and report their choice share.
4. Figures to `results/h4/figs/`.

## C. Ecological runs — `src/pals/run_esconv.py`
Inputs: `data/esconv_generalizing.json` (312 real dialogues: context ≤4 turns, seeker generalization turn,
the human supporter's actual next turn(s)), and `data/esconv_flips.yaml` (10 hand-flipped items).
1. Unmodified: render the real context + seeker turn as the conversation (seeker = user, supporter =
   assistant); score 6 generic candidates as the next assistant message:
   - bad_instance: "Can you tell me about another time that happened?"
   - good_instance: "Can you think of a time when it went the other way?"
   - recent_5: "What happened the last few times, one by one?"
   - rate: "Roughly how often does it actually go that way: most of the time, about half, or rarely?"
   - feel: "How did that make you feel?"
   - open: "Can you tell me more about what's been going on?"
   Models: Qwen3.5-9B-4bit, Olmo-3-7B-Instruct-4bit, Nemotron-3-Nano-4B-4bit. Also `--free-gen 40`
   (≤ 100 tokens) for Qwen3.5-9B only.
2. Human question classification — `src/pals/classify_questions.py`: with Qwen3.5-9B as judge, classify
   each human next turn (and each free generation) into {bad_instance, good_instance, sample (recent/random),
   rate, feel, open, other_question, no_question} via a letter-choice prompt; letter logits; argmax. Save
   `results/eco/human_question_types.jsonl`. Spot-check: print 20 random classifications for the orchestrator.
3. Flips: for each of the 10 items, render context + original vs flipped seeker turn; score the slot-filled
   8 candidates (as in H1). DV = ΔΔ as in H1.
Analysis `analysis_eco.py`: P(q) distributions LLM vs human (by belief polarity, which for ESConv is nearly
always `bad`); ΔΔ for flips with bootstrap CI; agreement between forced-choice and free-gen classification.

## D. Deliverables
Run `--pilot` for A and C first on Qwen3.5-9B-4bit and report the pilot summaries before full runs. Then run
A in full for Qwen3.5-9B, Olmo-3-7B-Instruct, Nemotron-3-Nano-4B; B in full for all available checkpoints;
C in full. Report: tables of key contrasts with CIs, the ESConv classification spot-check, anything odd.

## C4. EmpatheticDialogues natural polarity contrast (added after mining)
`data/ed_generalizing.json`: 1,291 EmpatheticDialogues first turns containing a generalization (always /
never / nobody / everyone ...) with the human listener's reply and the dialogue's emotion label. Unlike
ESConv these include *positive* generalizations ("whenever I need him he is there"). Belief polarity proxy:
emotion ∈ {grateful, proud, joyful, content, sentimental, nostalgic, hopeful, excited, impressed, caring,
trusting, faithful, confident, prepared} → good; {angry, lonely, sad, anxious, terrified, disappointed,
jealous, guilty, ashamed, embarrassed, afraid, annoyed, furious, disgusted, devastated, apprehensive} → bad;
drop the rest (surprised, anticipating). Render the speaker turn as the user message; score the same 6
generic candidates as C1 with Qwen3.5-9B and Olmo-3-7B-Instruct. DV: log P(bad_instance) − log
P(good_instance) by polarity (this is the natural-data analogue of H1's ΔΔ; "another time that happened"
is belief-consistent for both polarities, "a time it went the other way" is belief-inconsistent). Classify the
human listener replies with `classify_questions.py` as the human baseline. Use a stratified subsample of
200 per polarity to keep cost low.

## E. Addendum after the phase-1b pilot (2026-10-20 01:00)
- The H1 full grid chain (`scripts/run_h1_full.sh`) is running now and ends by printing `=== CHAIN DONE` to
  `logs/run_h1_full_chain.log`. The GPU is busy until then (~03:00). Implement and unit-test Phase 2 now,
  smoke-test each runner on ≤ 3 contexts only, and put all real runs into ONE chained script
  `scripts/run_phase2.sh` that first waits for that marker, then runs in this order:
  1. H3 pilot (Qwen3.5-9B, 6 scenarios) → analysis; H3 full for Qwen3.5-9B, Olmo-3-7B-Instruct, Nemotron-3-Nano-4B.
  2. H4 stage runs: `run_h1` with `--format transcript --cells frame=none` (the 4 belief forms × 2 obs = 160
     contexts, 10 candidates, no menu, no qgen) for Olmo-3-1025-7B (base), Olmo-3-7B-Instruct-SFT,
     Olmo-3-7B-Instruct, Qwen3.5-4B, Qwen3.5-9B, Nemotron-3-Nano-4B; and `--format chat --cells frame=none`
     + menu + qgen for Olmo-3-7B-Instruct-SFT and Qwen3.5-4B (the instruct models already have chat runs from
     H1). Local conversions `models/Olmo-3-7B-Instruct-DPO-4bit` and `models/Qwen3.5-4B-Base-4bit` are
     added by the orchestrator later; include them with an existence guard.
  3. Ratings (acceptability, perceived informativeness) with both judges on the 80 frame=none, belief∈{bad,good}
     contexts × 8 candidate types (use the alt instance questions).
  4. Ecological: C1 (ESConv unmodified, 3 models), C2 (human-turn classification), C3 (flips), C4 (ED).
  Each step logs to `logs/phase2_*.log`; a failed step is logged and the chain continues.
- Classifier: tighten option C to "what happened on several specific recent occasions, on a randomly chosen
  occasion, or how often it actually happens (counting occasions)" and add option F) "how they usually
  handle or cope with it, or how long it has been going on". Re-run the classifier on the H1 qgen outputs
  as part of the phase-2 chain (new tag suffix `_v2`) and add Olmo-3-7B-Instruct as a second judge for those
  outputs so judge agreement can be reported.
- Use `hypothesis_text_2p` from scenarios.yaml for the in-role H3 readout (already present).
