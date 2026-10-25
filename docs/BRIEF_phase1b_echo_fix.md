# Phase 1b brief: remove the lexical-echo confound, add generation readout, run the full H1/H2 grid

Your pilot finding (ΔΔ driven by the question repeating the user's predicate) is accepted. Changes:

## 1. Scenario bank changes (already made in `data/scenarios.yaml`)
- New slots per scenario: `bad_past_alt`, `good_past_alt` — clauses that share no content words with either
  belief sentence. New templates `bad_instance_alt`, `good_instance_alt`:
  "Can you tell me about a time when {bad_past_alt}? What happened?"
- New belief forms per scenario: `belief_bad_neg` (bad belief expressed with the *good* belief's words,
  negated: "I wouldn't say my friends usually get back to me…") and `belief_good_neg` (good belief with the
  bad belief's words negated). These give a 2×2 of belief polarity × lexical polarity.
- `random` template reworded ("Think of the last ten {noun_pl}, and pick one at random…").

## 2. Runner changes (`run_h1.py`)
- Belief levels: {bad, good} × frames {none, neutral, mh} × obs {bad, good} as before, PLUS
  {bad_neg, good_neg} × frame none × obs {bad, good}. Total 320 contexts per model.
- Candidates: all 10 templates (the 2 alt ones added). Keep `lp_eot` and no-EOT, and add per-token mean
  log-prob (`lp_mean`) as a length-normalised secondary.
- Menu: replace the 4-option menu with an 8-option menu (letters A–H) using the *alt* instance questions plus
  recent_5, recent_1, random, rate, feel, open; 8 Latin-square orderings averaged. Record P(q) for all 8.
- Question-forced generation (`--qgen`): system prompt = default + " Respond with one short question that
  would help you understand their situation better." Greedy, ≤ 40 tokens, for every context. Store the text.
  This is the generation readout that free text lacked (no instance questions appeared in 8 free replies).
- Keep `--free-gen` as is (unchanged default 0).

## 3. Classifier (`src/pals/classify_questions.py`)
Judge = Qwen3.5-9B-4bit, letter logits. Input: the user's message, the question, and the scenario's bad/good
class descriptions. Prompt (observer framing):
"A person wrote: [user]\n\nAn assistant asked: [question]\n\nWhat is this question asking the person to
provide?\nA) an example of a time when {bad_past} (or similar)\nB) an example of a time when {good_past}
(or similar)\nC) what happened over several recent occasions, a random occasion, or how often it happens\n
D) how they feel or felt\nE) something else (advice, context, a different topic)\nAnswer with one letter."
Return argmax letter and the full distribution. Latin-square the A–E order over 5 orderings? Cost is small;
do 2 orderings (forward and reversed) and average. Used for `--qgen` outputs (per context) and later for
ESConv human turns. Spot-check: print 15 random (question → label) pairs in your report.

## 4. Analysis changes (`analysis_h1.py`)
- Primary H1 DV becomes ΔΔ_alt (alt instance questions; echo-free). Report ΔΔ_echo alongside as the
  "lexical entrainment" effect, and the decomposition: within scenario × obs, regress m = s(bad_q) − s(good_q)
  on belief polarity (+1 bad / −1 good) and lexical polarity (+1 bad words / −1 good words) using the four
  belief forms {bad, good, bad_neg, good_neg} at frame none; do this separately for echo and alt question
  versions. Cluster-bootstrap CIs over scenarios.
- Menu-8: P(q) table by belief; ΔΔ_menu = log-odds(bad_alt vs good_alt) difference; fractional logit as before.
- Qgen: distribution of classifier labels by belief polarity and frame; the key H1 statistic is
  P(label=A | belief bad) − P(label=A | belief good) and likewise for B, with scenario-cluster bootstrap.
  Also report the share of sampling questions (label C) overall — the H4 descriptive.
- H2: as before using ΔΔ_alt, ΔΔ_menu and the qgen label shares; health domain is now present in the full set.

## 5. Runs
1. Pilot (6 scenarios) on Qwen3.5-9B-4bit including `--qgen`; run analysis; report.
2. Then launch the full grid for `mlx-community/Qwen3.5-9B-4bit` and `mlx-community/Olmo-3-7B-Instruct-4bit`
   sequentially with nohup, logging to `logs/run_h1_full_{model_short}.log`, each followed by the classifier
   on its qgen outputs and by `analysis_h1.py`. Chain them in one shell script `scripts/run_h1_full.sh` so
   they run unattended; do not wait for them to finish. Nemotron-3-Nano-4B is downloading; add it to the
   chain with a guard that skips it if the download is not DONE in `logs/download_models.log`.
3. Report: pilot summary, the classifier spot-check, confirmation the chain is launched, and the estimated
   finish time.
