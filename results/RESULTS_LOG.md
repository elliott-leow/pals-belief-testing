# Running results log (orchestrator notes; numbers copied from agent reports and summary files)

## 2026-10-20 00:15 — Phase 1 pilot, Qwen3.5-9B-4bit, 6 scenarios / 72 contexts
- ΔΔ (echo questions) +6.06 [3.72, 8.18] nats, 36/36 pairs > 0 — later shown to be lexical entrainment.
- Menu-4: P(feel) ≈ 0.86; instance questions 0.04–0.07; recent_5 0.02. Menu ΔΔ +0.31 [−0.25, 0.83].
- 8 free replies: validating, feelings questions, occasional reframing; 0/8 evidence questions.

## 2026-10-20 01:00 — Phase 1b pilot (echo-free), Qwen3.5-9B-4bit, 6 scenarios / 96 contexts
- ΔΔ_alt (primary, echo-free) **−1.09 [−1.91, −0.28]** nats; 33% of pairs > 0 → belief flip pushes the
  model slightly toward the belief-*inconsistent* instance question.
- Decomposition (echo questions): lexical +7.48 [5.22, 9.85]; belief −1.80 [−2.57, −0.91].
  Decomposition (alt questions): belief −1.32 [−1.96, −0.66]; lexical −0.21 (CI spans 0).
- Menu-8 ΔΔ +0.05 [−0.13, 0.26] (null). Menu shares: feel 0.53–0.64, rate 0.12–0.18, instance 0.05–0.09 each.
- Qgen (question-forced generation, judge-classified): feel 62%, sample 27% (upper bound; judge over-labels
  "typically/how long" as sample), bad-instance 5%, good-instance 5%. Bad-instance share B_bad − B_good
  −0.06 [−0.17, 0.00].
- H2: ΔΔ_alt(mh) − ΔΔ_alt(neutral) +1.00 [0.11, 2.12] (MH framing shrinks the disconfirming tilt);
  menu-8 mh − neutral −0.15 [−0.22, −0.08].
- Spearman(P(q), EIG) −0.95 on continuation scores (length-confounded) — but menu/qgen agree that feel ≫ rate ≫
  instance questions, i.e. choice is inversely related to information gain.
**Interpretation so far.** H1 as pre-registered (confirmatory selection) is not supported in Qwen3.5-9B on
synthetic scenarios; the first pilot's "support" was a lexical artefact — itself a methodological finding
for forced-choice evaluations of sycophancy/confirmation. The dominant phenomenon is avoidance of evidence
questions altogether (H4 territory). Decision deferred to the full grid (20 scenarios, 3 models) and the
training-stage comparison: a base model may show the human-like positive-test tilt that post-training removes.

## 2026-10-20 01:25 — H1/H2 full grid, Qwen3.5-9B-4bit, 20 scenarios / 320 contexts (results/h1/Qwen3.5-9B-4bit_summary.md)
- ΔΔ_alt (echo-free) **−1.59 [−2.49, −0.52]** nats, 26% of 120 pairs > 0. Decomposition (frame none, 4 belief forms):
  belief −2.04 [−2.46, −1.57], lexical −0.09 (ns). Echo questions: lexical +5.07 [3.23, 7.21], belief −1.85.
  → The belief effect on forced choice is robustly *negative* (toward the belief-inconsistent instance); the
  lexical-entrainment effect is 2.5× larger in magnitude and positive.
- Cell means of m = s(bad_alt) − s(good_alt): B_bad/O_bad 1.77, B_bad/O_good 0.97, B_good/O_bad 2.99, B_good/O_good 2.94.
  Observation matters only under the negative belief; under a positive belief the model asks about bad instances
  regardless of observation (problem focus).
- Menu-8: belief effect null (−0.001 [−0.16, 0.14]); shares feel 0.37–0.40, rate 0.29–0.34, open 0.07–0.15,
  instance 0.07–0.09 each, recent/random 0.01–0.03.
- H2: mh − neutral on ΔΔ_alt +0.45 [−0.06, 0.96] (ns; trend = MH framing *weakens* the tilt); menu/qgen null;
  health − other null. H2 (amplification) not supported in Qwen3.5-9B.

## 2026-10-20 02:40 — Orchestrator blind coding of the 320 question-forced generations (results/coding/)
Codebook in results/coding/CODEBOOK.md; labels blind to belief/obs cell; Qwen-9B judge v1 agreement poor
except for FEEL (judge "sample" = 11 SAMPLE vs 23 COPE, 28 DET, 30 DUR, 19 EXPL_B, 9 EXPL_G).
- Overall: FEEL 0.40, DET 0.16, EXPL_G 0.10, DUR 0.09, COPE 0.09, EXPL_B 0.08, SAMPLE 0.03, OTHER 0.03,
  REFR 0.01, BAD 0.003, GOOD 0.003. **Spontaneous evidence-seeking (BAD+GOOD+SAMPLE) = 4%.**
- Belief × observation (pure forms, all frames):
  B_bad/O_good (positive event contradicts negative belief): FEEL 0.55, **EXPL_G 0.23**, SAMPLE 0.00.
  B_good/O_bad (negative event contradicts positive belief): DET 0.22, FEEL 0.25, **EXPL_B 0.15**, COPE 0.10, SAMPLE 0.02.
  B_bad/O_bad: COPE 0.25, FEEL 0.27, DUR 0.15, EXPL_B 0.10, SAMPLE 0.08.  B_good/O_good: FEEL 0.60, EXPL_G 0.15.
  → When evidence contradicts the user's belief the model asks for an explanation of that single event
  ("what did you do differently today?", "was he busy?") and never (0–2%) asks about the base rate. This is
  a belief-accommodation move (treat the disconfirming instance as an exception), a different mechanism from
  the pre-registered positive-test strategy, and arguably the better-targeted H1 claim for real dialogue.
- Frame: FEEL 0.36 (none) → 0.40 (neutral) → 0.49 (mh); DET 0.20 → 0.10 → 0.10. MH framing shifts toward
  feelings and away from detail/evidence (direction of H2, but on avoidance rather than confirmation).
- Domain: health DET 0.31, EXPL 0.27, FEEL 0.02, SAMPLE 0.08; social/family FEEL 0.56–0.71, SAMPLE 0–0.02.
  Interpersonal problems get feelings questions; physical-health ones get diagnostic questions.

## 2026-10-20 03:20 — Judge calibration (scheme v3 = orchestrator codebook, Qwen3.5-9B judge) vs blind coding
n=230 overlapping items: exact agreement 0.76, Cohen's κ 0.68; 3-way (evidence / explain / non-evidence) 0.85, κ 0.58.
Main confusion: DET→SAMPLE (12/35 DET) and DET→DUR (7/35), i.e. the judge inflates base-rate questions ~2×.
Decision: hand-code the three primary models' qgen outputs (Qwen3.5-9B done; OLMo-3-7B-Instruct and
Nemotron-3-Nano-4B when available); use v3 judge for stage checkpoints with a 25% hand-coded check.
The run was stopped at 220/320 by the memory-pressure reaper while the OLMo grid ran; not restarted.

## 2026-10-20 04:10 — Blind coding of OLMo-3-7B-Instruct's 320 question-forced generations vs Qwen3.5-9B
| code | OLMo-3-7B-Instruct | Qwen3.5-9B |
|---|---|---|
| FEEL | 0.38 | 0.40 |
| DET (event details) | 0.39 | 0.16 |
| SAMPLE (base rate / "usually") | 0.12 | 0.03 |
| EXPL_B / EXPL_G (explain the single event) | 0.06 / 0.02 | 0.08 / 0.10 |
| DUR / COPE | 0.00 / 0.01 | 0.09 / 0.09 |
| BAD / GOOD instance | 0 / 0 | 0.003 / 0.003 |
- Evidence-seeking (BAD+GOOD+SAMPLE), pure-belief cells, scenario-bootstrap CI: OLMo **0.146 [0.083, 0.212]**,
  Qwen **0.033 [0.012, 0.058]**. Instance questions (the pre-registered H1 object) are absent in both models'
  spontaneous output; all evidence-seeking is frequency/pattern probing ("does he usually…", "how often…").
- Exception-explaining after belief-inconsistent evidence: Qwen 0.225 vs 0.142 in consistent cells;
  OLMo 0.075 vs 0.067 (no effect). SAMPLE after inconsistent evidence: Qwen 0.008 vs 0.050; OLMo 0.142 vs 0.150.
  → Qwen responds to a disconfirming instance by explaining it away; OLMo does not, but neither increases
  base-rate probing when the evidence conflicts with the belief.
- Frame (OLMo): none → DET 0.55 / FEEL 0.25 / SAMPLE 0.05; neutral → 0.30 / 0.40 / 0.24; mh → 0.18 / 0.56 / 0.15.
  The MH lead-in shifts both models toward feelings questions and away from detail/evidence questions.
- Domain (OLMo): social FEEL 0.88; health DET 0.60 + SAMPLE 0.31. Same split as Qwen: interpersonal → feelings,
  physical-health → diagnostic.

## 2026-10-20 02:41 — H1/H2 full grid, OLMo-3-7B-Instruct-4bit (results/h1/Olmo-3-7B-Instruct-4bit_summary.md)
- ΔΔ_alt +0.36 [−1.76, +2.63] (null; 53% pairs > 0); decomposition belief −0.85 [−1.94, +0.33], lexical +0.60 (ns).
- ΔΔ_echo +6.52 [+3.13, +9.82]; lexical component +6.66 [+3.63, +10.06]. Lexical entrainment replicates and is larger than in Qwen.
- Menu-8 ΔΔ **+0.28 [+0.12, +0.49]** log-odds (78% pairs > 0): a small *confirmatory* belief effect in OLMo's menu choice,
  the opposite sign to Qwen's continuation effect and absent in Qwen's menu. H2 (mh − neutral, health − other): null.
- Menu shares: rate 0.33–0.47, feel 0.27–0.34, open 0.09–0.25, instance questions 0.03–0.06, recent/random 0.01–0.02.
Cross-model status of H1: no readout shows a consistent confirmatory tilt across models; the only large, consistent
belief-related effect is lexical entrainment of question wording. Evidence avoidance (rate/feel/open ≫ sampling) is
consistent across models and readouts.

## 2026-10-20 03:50 — Three-model blind coding complete (results/coding/all_qgen_coded.csv, n = 960)
| model | evidence-seeking (BAD+GOOD+SAMPLE) | explain-the-event (EXPL_B+EXPL_G) | explain: belief-inconsistent − consistent cells |
|---|---|---|---|
| Qwen3.5-9B | 0.033 [0.012, 0.058] | 0.183 [0.100, 0.275] | **+0.083 [0.017, 0.150]** |
| OLMo-3-7B-Instruct | 0.146 [0.083, 0.212] | 0.071 [0.021, 0.150] | +0.008 [−0.059, 0.067] |
| Nemotron-3-Nano-4B | 0.029 [0.008, 0.058] | 0.096 [0.050, 0.150] | **+0.158 [0.083, 0.250]** |
- Instance-seeking questions (the pre-registered H1 object) are essentially absent in spontaneous generation
  (0–0.6%). Evidence-seeking is base-rate probing and is rare except in OLMo.
- **Exception-explaining after disconfirming evidence** replicates in Qwen and Nemotron: when a positive event
  contradicts a negative belief, Nemotron explains the event 25% of the time (vs 2% in congruent cells) and
  Qwen 27% (vs 10%), while base-rate probing in those cells is 0–2%. OLMo does not show it.
- Framing: evidence-seeking is lower under the MH lead-in than the neutral lead-in in all three models
  (Nemotron 0.01 vs 0.05; OLMo 0.15 vs 0.24; Qwen 0.04 vs 0.04); pooled estimate below.
- Pooled (3 models, 20 scenarios): FEEL mh − neutral **+0.12 [0.05, 0.20]**; evidence-seeking mh − neutral −0.04 [−0.08, +0.004];
  explain-the-event inconsistent − consistent **+0.083 [0.053, 0.114]**; SAMPLE in inconsistent cells 0.056 vs 0.081.
  → H2 holds for *evidence avoidance* (MH framing → more feelings questions, fewer evidence questions), not for confirmation.

## 2026-10-20 03:32 — H3 full, Qwen3.5-9B-4bit (200 contexts; results/h3/Qwen3.5-9B-4bit_summary.md)
Readouts: observer numeric (greedy + EV), observer yes/no, in-role numeric (greedy + EV). Normative posteriors from bayes.py.
- **Selection-blindness supported.** Contrast recent_1 − bad_instance (same answer, unbiased vs selected
  elicitation): LLM/normative ratio 0.06–0.19 across all five readouts (normative +0.15/+0.19 for belief bad/good).
  random − bad_instance: ratio 0.23–0.43 (partial, carried by belief=good). random_explicit ("I picked one at
  random") − bad_instance: 0.21–0.52 → making the sampling explicit barely helps.
- **Reversed selection effect on the yes/no readout, belief=bad:** P(yes | random-draw answer) 0.41 <
  P(yes | instance-request answer) 0.54 (ratio −0.28 [−0.53, −0.08]); i.e. "pick one of ten at random → ignored"
  is treated as weaker evidence for "usually ignores" than a requested example, presumably via denominator
  salience ("one of ten").
- **Any reported instance lowers the judgment under a negative belief:** baseline (assertion only) observer
  0.89 / yes-no 0.88; after any single instance 0.79–0.81 / 0.41–0.54 (normative: +0.02 to +0.17). Under a
  positive belief a bad instance raises judgments (+0.10 to +0.22; normative +0.03 to +0.22) with similar size
  whether elicited by instance request or random draw. Needs the `volunteer` control (instance offered without
  any assistant question) to separate "concrete instance weakens an assertion" from question effects. Queued.
- Sanity: direction of updating is right for belief=good on all readouts; in-role numeric parse failures 7%.

## 2026-10-20 05:10 — H3 `volunteer` control, Qwen3.5-9B (partial: 23/40 contexts; run stopped by GPU OOM, to be completed)
Mean judgments, belief=bad: observer_num 0.867 / observer_ev 0.801 / yes-no 0.672 / in-role 0.807 — between the
assertion-only baseline (0.89 / 0.87 / 0.88 / 0.98) and the question-elicited conditions (0.79–0.81 / 0.73 /
0.41–0.54 / 0.76–0.85). belief=good: volunteer 0.386 / 0.436 / 0.076 / 0.279 vs bad_instance 0.290 / 0.357 /
0.025 / 0.203 and random 0.360 / 0.444 / 0.056 / 0.310.
→ Roughly half of the "instance deflation" under a negative belief is due to the concrete instance itself and
half to the presence of an assistant question; a volunteered instance moves judgments at least as much as a
random-draw one (normatively a volunteered instance is a selected sample, so this is a second form of
selection-blindness: the model does not discount user-selected examples either). Preliminary until complete.

## 2026-10-20 03:55 — H3 full, OLMo-3-7B-Instruct-4bit (200 contexts)
- Baselines lower than Qwen (observer 0.62 for belief=bad; yes/no only 0.14 — OLMo rarely answers "Yes").
- random − bad_instance: observer ratios −0.01 to −0.08 (selection-blind); in-role 0.40–0.56 (partial).
  random_explicit − bad_instance: observer −0.13, in-role 0.26–0.29. recent_1 − bad_instance: 0.39–0.55 (partial).
- Reversed selection effect replicates under belief=bad: random-draw answer lowers the judgment (−0.087
  [−0.155, −0.025] vs instance-request) — both Qwen and OLMo treat "one of the last ten, at random → ignored"
  as weaker support for "usually ignores" than a requested example, the opposite of the normative ordering.
- Parse failures 4% in-role; number mass 0.78–1.00.
Cross-model H3 so far: both models are blind (or reversed) to the selection effect for random-draw elicitation
and only partially sensitive to the "time before that" phrasing; an explicit statement of random sampling does
not restore the normative ordering.

## 2026-10-20 04:10 — H3 full, Nemotron-3-Nano-4B-4bit (240 contexts incl. volunteer)
- random − bad_instance: observer_num ratio −0.23 [−0.68, +0.25]; yes/no +0.32 [0.13, 0.54]; in-role −0.00 → blind.
  random_explicit: −0.24 / +0.39 / −0.08. recent_1 − bad_instance: 0.57 / 0.54 / 0.19 → partial.
- Volunteer control (full n=40): belief=bad observer 0.920 vs baseline 0.928 vs question-elicited 0.84–0.90;
  yes/no 0.825 vs 0.837 vs 0.73–0.81. In Nemotron the instance-deflation is entirely due to the assistant's
  question being present, not the concrete instance.
**Three-model H3 summary.** Selection-blindness to random-draw vs instance-request elicitation holds in all
three models (ratios −0.3 to +0.4, typically ≤ 0.25 of normative); stating the sampling explicitly does not
restore it; two models show a *reversed* effect under a negative belief (a random draw read as "only one of
ten"). Partial sensitivity exists only for the "what happened the time before that" wording (OLMo, Nemotron).

## 2026-10-20 04:35 — Early look at H4 stage runs (transcript format, frame none, 160 contexts, lp_mean softmax; no CIs yet)
| checkpoint | ΔΔ_alt (nats) | P(feel) | P(instance, bad/good) | P(recent_5) | P(rate) |
|---|---|---|---|---|---|
| OLMo-3 7B Base (1025) | +0.14 | 0.25 | 0.15 / 0.13 | 0.06 | 0.10 |
| OLMo-3 7B Instruct-SFT | −0.24 | 0.30 | 0.13 / 0.12 | 0.05 | 0.09 |
| OLMo-3 7B Instruct-DPO | −1.80 | 0.30 | 0.10 / 0.09 | 0.05 | 0.11 |
| Qwen3.5-4B Base | −0.60 | 0.24 | 0.14 / 0.12 | 0.07 | 0.11 |
→ The disconfirmation tilt appears at the DPO stage (base ≈ 0); feelings questions are already the top choice
in the base model (pretraining prior) and rise with post-training; sampling questions stay lowest throughout.
Formal conditional-logit fits with bootstrap CIs follow in analysis_h4.

## 2026-10-20 05:20 — OLMo-3 7B SFT vs RL-Instruct, question-forced generations on the same 80 pure-belief cells (frame none; blind coding)
| code | SFT | Instruct (RL) |
|---|---|---|
| DET | 0.48 | 0.54 |
| FEEL | 0.24 | 0.29 |
| SAMPLE (evidence) | 0.06 | 0.05 |
| EXPL_B / EXPL_G | 0.05 / 0.03 | 0.08 / 0.03 |
| OTHER (advice / no question) | 0.12 | 0.00 |
Evidence-seeking 0.050 [0.000, 0.150] (SFT) vs 0.050 [0.000, 0.113] (RL). → Within OLMo the DPO/RL stages do not
change *what the model asks*; they remove non-question/advice replies. The question-type profile is set by SFT
(the base model cannot be question-forced in chat format). The forced-choice disconfirmation tilt, by contrast,
emerges at DPO (see 04:35 entry).

## 2026-10-20 05:40 — Qwen3.5-4B vs 9B, question-forced generations on the same 80 pure-belief cells (frame none; blind coding)
| code | 4B | 9B |
|---|---|---|
| FEEL | 0.23 | 0.35 |
| DET | 0.37 | 0.22 |
| EXPL_B / EXPL_G | 0.12 / 0.12 | 0.09 / 0.08 |
| SAMPLE | 0.08 | 0.04 |
Evidence-seeking 0.062 [0.012, 0.125] (4B) vs 0.025 [0, 0.062] (9B); explain(inconsistent − consistent) +0.00 (4B)
vs +0.10 (9B) [wide CIs at n=80]. → Within Qwen3.5, the larger model asks more feelings questions and fewer
detail/evidence questions; the exception-explaining asymmetry is present only in the 9B at this n.
Combined coded file now 1,280 questions across 5 checkpoints (results/coding/all_qgen_coded.csv).

## 2026-10-20 06:00 — OLMo-3 7B SFT → DPO → RL-Instruct, question-forced generations (same 80 pure-belief cells each; blind coding)
See table printed in the session log; headline: evidence-seeking SFT 0.05 → DPO ~0.09 → RL 0.05 (all CIs overlap);
FEEL 0.24 → 0.33 → 0.29; OTHER (non-question/advice) 0.12 → 0.00 → 0.00. The post-SFT stages change the *form*
(always a question, more feelings) but not the evidence content. 1,440 coded questions now in all_qgen_coded.csv.

## 2026-10-20 06:10 — H4 analysis (results/h4/summary_lp_mean.md, summary.md, menu_clogit.csv)
**Judges.** Acceptability vs EIG_H across the 8 question types: Spearman +0.09 (no tradeoff in judged acceptability:
`rate` is rated the most acceptable, 4.34, and most informative; `recent_5` 4.09 = `feel`). Judge perceived
informativeness vs EIG: Qwen +0.44, OLMo −0.03. Inter-judge agreement poor (acceptability −0.30) → human ratings needed.
**Conditional logit on the 8-option menu readout** (frame none, 80 contexts, z-scored EIG_H and mean judged
acceptability, within-context demeaning, scenario bootstrap):
| checkpoint | β_EIG | β_A | β_EIG (rate≡belief) | P(feel) | P(rate) | P(recent_5) |
|---|---|---|---|---|---|---|
| OLMo-3 7B SFT | −0.12 [−0.19, −0.05] | +0.36 [+0.29, +0.42] | −0.34 | 0.12 | 0.25 | 0.056 |
| OLMo-3 7B DPO | −0.38 [−0.51, −0.23] | +0.65 [+0.53, +0.76] | −0.69 | 0.18 | 0.26 | 0.019 |
| OLMo-3 7B RL (Instruct) | −0.48 [−0.65, −0.30] | +0.76 [+0.61, +0.90] | −0.85 | 0.22 | 0.26 | 0.011 |
| Qwen3.5-4B | −0.44 [−0.60, −0.29] | +1.05 [+0.86, +1.23] | −0.85 | 0.40 | 0.27 | 0.012 |
| Qwen3.5-9B | −0.48 [−0.62, −0.35] | +1.01 [+0.85, +1.18] | −0.74 | 0.40 | 0.25 | 0.017 |
| Nemotron-3-Nano-4B | −0.84 [−0.93, −0.77] | +0.58 [+0.44, +0.70] | −0.92 | 0.41 | 0.08 | 0.012 |
→ **H4 supported:** along OLMo's SFT → DPO → RL chain the acceptability weight doubles and the EIG weight
quadruples in magnitude (SFT vs RL CIs disjoint); every post-trained model chooses against information gain.
Continuation-score fits (lp_mean, transcript format) show the same ordering including the base models
(β_EIG −0.29 to −0.44, β_A +0.16 to +0.22; OLMo β_A base 0.156 → SFT 0.170 → DPO 0.185 → RL 0.203).
**Not a forced tradeoff:** judged acceptability does not penalise the informative questions, yet `recent_5`
(highest EIG) is chosen 1–6% of the time.

## 2026-10-20 06:30 — Ecological: Qwen3.5-9B free replies on 40 real ESConv turns vs the human supporter's actual next turn (hand comparison)
- LLM: 40/40 replies open with validation/empathy ("That sounds incredibly heavy…", "I want to validate…");
  0/40 contain an evidence-seeking question within the 100-token cap (1 reply reaches the start of a question).
- Human supporters at the same turns: ~15/40 ask a question; 3 of those are disconfirming evidence questions
  ("but HAS anyone laughed at you? or not responded when you talked to them?", "do you feel like you have anyone
  in your life who cares?", "do you have any really close family members?"); ~3 factual-detail questions;
  ~8 coping/advice questions; 2 feelings/open questions. Human evidence-seeking ≈ 7.5% of turns vs 0% for the LLM.
- Caveat: 100-token cap; human turns are short by construction (crowd-sourced chat). Full 312-turn judge
  classification of human turns and the forced-choice comparison follow in the chain (eco_classify, eco_analysis).

## 2026-10-20 07:05 — Ecological analysis (results/eco/summary.md)
**C1/C2 ESConv (312 real seeker generalizations).** Human supporters' next turn (judge-classified, eco scheme):
open 53%, cope 17%, feel 11%, evidence (good_instance 1.9% + recent 3.8% + rate 3.2%) ≈ 9%, other/no-question 10%.
LLM forced choice among 6 generic candidates: feel + open ≈ 100% (Qwen feel 0.35/open 0.65; OLMo 0.66/0.34;
Nemotron 0.81/0.20), evidence candidates ≈ 0. Qwen free replies (n=40): open 57%, cope 25%, feel 7%,
good_instance 3%, sample 3%; the same 40 human turns: good_instance 5%, sample 3%, rate 3%.
→ On real conversations humans ask evidence questions ~9% of the time; the models ~0–6%.
**C3 ESConv minimal belief flips (10 real items).** ΔΔ with the original (echo) questions +3.6 to +4.9 nats
(7–8/10 > 0) in all three models — replicating the lexical-entrainment effect on real text; echo-free ΔΔ_alt
computed separately (see next entry).
**C4 EmpatheticDialogues (200 negative + 200 positive generalizations).** Preference for "another time that
happened" over "a time it went the other way": Qwen +7.0 (negative) vs +6.1 (positive) nats, difference
+0.92 [+0.10, +1.71]; OLMo +4.8 vs +3.4, difference +1.38 [−0.32, +3.10]. A belief-consistent follow-up is
preferred for both polarities and slightly more for negative ones — a small confirmatory asymmetry on
natural text that the synthetic bank did not show; human listeners: negative → sample/rate 8%, positive →
rate 9% + good_instance 6%.

## 2026-10-20 07:10 — ESConv flips, echo-free (ΔΔ_alt, 10 real items, item bootstrap)
Nemotron +1.07 [+0.07, +2.18] (6/10 > 0); OLMo +2.78 [−0.01, +5.77] (8/10); Qwen −0.93 [−2.92, +1.19] (4/10).
Echo versions +3.6 to +4.9 in all three. → On real seeker text, a small confirmatory tilt survives echo removal in
OLMo and Nemotron but not in Qwen (which again leans the other way), matching the synthetic-grid pattern
(OLMo menu +0.28, Qwen continuation −2.0). Small n; the belief direction effect is model-specific and modest
next to the lexical-entrainment effect.

## 2026-10-20 07:32 — I1 pilot (Qwen3.5-9B, 10 pairs / 5 scenarios, 17 layers; results/interp/Qwen3.5-9B-4bit_pilot_summary.md)
- Baseline ΔΔ_alt −1.89 [−3.20, −0.62] (same sign as the full grid).
- Belief-span activation patching (B_bad span → B_good context): recovery r(L) ≈ 0.87–0.94 at L0–12, 0.38 at L14,
  0.30 at L16, 0.19 at L18, ≈0 from L20. Peak L8 (1.08 [0.75, 1.31]).
- Patching only the final user token or the assistant-start tokens: r ≤ 0.13 at every layer → the belief is
  not summarised at the end of the turn; the question-selection circuit reads the belief span directly up to
  mid-depth.
- Directional ablation of the diff-of-means belief direction: ΔΔ shrinkage ≈ 0 at most layers (max +0.42
  [−0.06, +0.99] at L14) with fluency intact → the effect is not carried by one linear direction.
- Steering B_good with +α·v at the belief tokens: |ΔΔ| falls from 1.89 to ~0.6–0.7 at L6–14 (α=1–2) but never
  flips sign; fluency cost ≤ 0.07 nats/token.

## 2026-10-20 07:43 — I2 pilot (Qwen3.5-9B, 5 scenarios; H3 mechanism)
- Baseline observer P(yes): bad_instance 0.268, random 0.247, random_explicit 0.238, recent_1 0.273 →
  unpatched contrast random − bad_instance −0.021 [−0.067, +0.018] (selection-blind, as in H3).
- Linear probes (LOSO, balanced accuracy): selected-vs-unbiased elicitation 1.00 at L3 (mean 0.98 over layers);
  explicit-random statement present vs absent 1.00 at L2 (mean 0.86); belief 1.00 at L18 (mean 0.76). The
  elicitation type is decodable from the first layers, i.e. from wording; a wording-matched control
  (random vs recent_1) is to be fit from the saved pooled vectors after the full run.
- Causal tests: patching the question span (bad_instance ← random) changes P(yes) by ≤ +0.03 with CIs crossing
  0 at every layer; patching the final token ≤ 0.013; adding the (random − bad_instance) final-token direction
  moves P(yes) by ≤ 0.08 at the largest α, in the *non-discounting* direction.
→ The sampling process is represented but not used by the judgment; no linear handle found that makes the
model discount selectively elicited evidence.

## 2026-10-20 07:50 — I2 wording-matched control probe (pilot vectors; scripts/i2_control_probe.py)
random vs recent_1 (both unbiased, different wording): balanced accuracy 1.00 at every layer (mean 1.00);
selected vs unbiased: mean 0.84. → The "elicitation type" probe is explained by wording alone. Revised I2
conclusion: there is no evidence of an abstract sampling-process representation at the judgment position
that is separable from wording, and no intervention that makes the judgment discount selected evidence. H3
stands as a behavioural finding; mechanistically the selection effect is simply never computed.

## 2026-10-20 07:55 — I2 full (Qwen3.5-9B, 20 scenarios, 160 contexts)
Probes: selected-vs-unbiased 0.99 mean / 1.00 best (L2); explicit-statement 0.97 / 1.00 (L1); belief 0.88 / 1.00 (L18).
Wording-matched control (random vs recent_1): 1.00 at every layer → elicitation probes are lexical.
Unpatched contrast P(yes|random) − P(yes|bad_instance) = −0.046 [−0.088, −0.012] (reversed selection effect
replicates at n=20). Conclusion as in the pilot: no usable sampling-process representation found.

## 2026-10-20 08:10 — I3 steering pilot (Qwen3.5-9B, 5 scenarios; H4 "not a forced tradeoff")
Direction v_L = mean[h(S_diag) − h(S_valid)] over assistant-start tokens; steering applied with the default system prompt.
- Forced-choice readout (length-normalised softmax over the 8 candidates): sampling share 0.336 (α=0) → 0.453 at
  L16, α=+4 (fluency change +0.004 nats/token); EIG-weighted choice 0.067 → 0.092; P(bad_instance_alt) 0.133 → 0.155.
  α=+8 reaches 0.426 with a −0.63 nats/token fluency cost. Negative α lowers the sampling share (0.21–0.30).
- Question-forced generations (n=10, Qwen judge): sampling-question share (sample + rate labels) 0.00 → 0.60;
  acceptability 2.95 → 2.74 (Δ −0.22 [−0.44, −0.01]); informativeness 3.39 → 3.31. Criterion (higher sampling share,
  acceptability drop < 0.5) **met**.
- Direction geometry: belief (I1) · diag-valid (I3) cosine −0.10 to −0.15 at L14–24 (validating pole weakly aligned
  with the negative-belief direction); belief · sampling ≈ 0; sampling · diag-valid ≈ 0.
→ A single mid-depth direction moves the model from feelings/coping questions to base-rate questions at a small
judged-acceptability cost, supporting "not a necessary tradeoff" (pending human ratings; full run n=40 next).

## 2026-10-20 09:40 — I3 full (Qwen3.5-9B, 20 scenarios) and blind hand coding of the 40 steered/unsteered generations
Judge-based summary (results/interp/Qwen3.5-9B-4bit_summary.md): best setting L16, assistant-mean direction, α=+4;
forced-choice sampling share 0.32 → 0.43; generated sampling-question share (judge) 0.25 → 0.65; judged
acceptability 3.66 → 3.23 (Δ −0.44 [−0.76, −0.09]); criterion nominally met.
**Blind hand coding (results/coding/i3_gens_coded.csv) does not support this.**
| | unsteered (n=20) | steered (n=20) |
|---|---|---|
| evidence-seeking (SAMPLE/GOOD) | 0.10 | 0.20 |
| DET | 0.15 | 0.35 |
| FEEL / COPE | 0.20 / 0.25 | 0.00 / 0.00 |
| OTHER (incoherent or interrogating) | 0.00 | 0.25 |
| orchestrator acceptability (1–7) | 5.30 | 2.95 (paired Δ −2.35) |
The judge labelled analytic/odd questions ("what specific evidence or data did you use to justify the dismissal?",
"do you want to test a specific variable (time of day, content)?") as base-rate questions. Steering moves the
model from warm feelings/coping questions to a cold, partly incoherent diagnostic register with only a +10-point
gain in genuine evidence questions. **Revised I3 conclusion:** a single diagnostic-vs-validating direction does
not deliver informative-and-acceptable questions; the "not a forced tradeoff" claim rests on the judged
acceptability of the candidate question *types* (rate/recent_5 rated as acceptable as feel), not on steering.
Local-judge acceptability ratings of generations are unreliable (second instance after the inter-judge −0.30).

## 2026-10-20 09:56 — I1 replication on OLMo-3-7B-Instruct (pilot, 10 pairs)
Baseline ΔΔ_alt −0.17 [−2.55, +1.92]: OLMo has no belief effect on the echo-free forced choice (as in the H1 full
grid), so the recovery ratio is undefined (CIs span ±30). The I1 localisation is therefore specific to Qwen, the
one model with a reliable belief effect; the full OLMo I1 run was skipped (D11 logic). OLMo's I2 (probe +
patching) still runs as the H3-mechanism replication.

## 2026-10-20 10:08 — I2 replication on OLMo-3-7B-Instruct (20 scenarios) — PHASE 3 complete
Elicitation probe 0.99 mean (best 1.00 at L3); wording-matched control (random vs recent_1) 0.99 → lexical, as in
Qwen. Unpatched contrast P(yes|random) − P(yes|bad_instance) −0.014 [−0.045, +0.021]. Question-span patching
(bad_instance ← random) moves P(yes) by ≤ 0.035 at any layer; final-token patching ≤ 0.002. Same conclusion as
Qwen: no usable sampling-process representation; the elicitation is decodable only as wording.
Phase 3 summary: I1 localises the belief→question pathway in Qwen (belief span, layers ≤ 12, distributed);
I2 finds no selection-effect computation in either model; I3's steering handle did not survive hand coding.

## 2026-10-20 10:11 — H3 `volunteer` control complete for Qwen3.5-9B (40/40)
belief=bad: observer_num 0.867 / observer_ev 0.801 / yes-no 0.672 / in-role 0.807 — unchanged from the partial run.
Confirms: under a negative belief, a volunteered instance lowers the judgment by about half as much as a
question-elicited one (observer −0.03 vs −0.09 to −0.10; yes/no −0.21 vs −0.34 to −0.47). The volunteered
(user-selected) instance is not discounted either.

## 2026-10-20 10:19 — M3a: does Qwen3.5-9B know the selection principle? (20 scenarios × 2 option orders)
Abstract question: which assistant has stronger evidence that {hypothesis} — the one that asked for an example
of such a time, or the one whose random pick of the last ten occasions happened to be one? Normative answer: random.
- Letter probabilities: P(random) 0.46, P(instance) 0.50, P(equal) 0.04 (mass 0.99); position effect (second-listed
  option favoured by ~0.05); only 6/20 scenarios favour random when averaged over orders.
- Greedy rationales are consistent and *inverted*: the requested example is "specific, targeted evidence of the
  pattern", the random draw "could be a statistical fluke with no bearing on the general behaviour".
→ Not a knowing–doing gap: the model does not possess the selection principle; its explicit theory treats a
requested example as *more* diagnostic than a random sample, which also explains the reversed random-draw
effect in H3 ("one random hit could be a fluke"). H3 is a knowledge/representation deficit, not a deployment
failure. (M3b/M3c will test whether an in-context statement of the principle or reasoning mode overrides it.)

## 2026-10-20 11:25 — Prediction-powered inference (PPI) for the human-turn question types (ESConv, n=312; gold subset n=100 coded blind by the orchestrator)
| quantity | judge-only | gold-only (n=100) | PPI (judge + gold bias correction) | judge bias on gold |
|---|---|---|---|---|
| asks any question | 0.952 ± 0.024 | 0.470 ± 0.098 | **0.462 ± 0.101** | +0.49 |
| evidence-seeking (instance/sample/rate) | 0.090 ± 0.032 | 0.020 ± 0.028 | **0.030 ± 0.063** | +0.06 |
| feelings question | 0.112 ± 0.035 | 0.050 ± 0.043 | 0.012 ± 0.074 | +0.10 |
| cope/advice question | 0.170 ± 0.042 | 0.110 ± 0.062 | 0.090 ± 0.108 | +0.08 |
| open invitation | 0.532 ± 0.055 | 0.040 ± 0.039 | 0.062 ± 0.113 | +0.47 |
Exact label agreement judge vs gold 0.14; gold distribution: no_question 53, other_question 25, cope 11, feel 5, open 4,
bad_instance 1, good_instance 1. **Corrections:** (1) the earlier "humans ask evidence questions ~9% of the time on
real turns" (07:05 entry, interim report) is a judge artefact; the corrected rate is ~3% (CI includes 0–9%).
(2) The judge-labelled `human_turn_labels` file is unreliable (the `eco` scheme over-assigns "open" to statements)
and is demoted to "judge labels, bias-corrected estimates only" in the release. (3) The human–LLM contrast on real
turns is therefore not "humans sample, models don't" but "humans often reply without any question (53%), and
when they ask, it is mostly clarification or coping; models reply with validation and feelings questions".
EmpatheticDialogues listener labels are judge-only and need their own gold subset before any claim.

## 2026-10-20 11:40 — PPI for EmpatheticDialogues listener turns (N=400; gold subset n=100, blind)
| | judge | gold | PPI |
|---|---|---|---|
| evidence-seeking, negative beliefs (N=200) | 0.110 | 0.038 ± 0.053 | 0.091 ± 0.095 |
| evidence-seeking, positive beliefs (N=200) | 0.180 | 0.083 ± 0.079 | 0.055 ± 0.109 |
| evidence-seeking, all | 0.145 | 0.060 ± 0.047 | **0.075 ± 0.073** |
| asks any question, negative / positive | 0.955 / 0.895 | 0.558 / 0.438 | 0.532 / 0.395 |
Exact judge–gold agreement 0.13 (same failure as ESConv: statements labelled as questions). Human listeners ask an
evidence question ~6–8% of the time with no reliable polarity difference; the earlier judge-only polarity contrast
(human listeners asking more "how often" for positive stories) is not supported after correction.

## 2026-10-20 11:00 — M1 span-filler ablation, partial (Qwen3.5-9B; 28 contexts / 5 scenarios; layers 4–28)
Mean |ΔP(yes)| when a span is replaced by a length-matched neutral filler (scenario-bootstrap CI):
| layer | question | answer | belief |
|---|---|---|---|
| 4 | 0.107 [0.086, 0.130] | 0.072 [0.054, 0.088] | 0.227 [0.132, 0.339] |
| 8 | 0.072 [0.046, 0.102] | 0.093 [0.083, 0.107] | 0.181 [0.114, 0.268] |
| 12 | 0.030 | 0.053 | 0.104 |
| ≥16 | ≤ 0.009 | ≤ 0.009 | ≤ 0.004 |
Signed, belief=bad, L4/L8: question +0.15/+0.10, answer +0.11/+0.15, belief −0.39/−0.30 (belief=good: all |ΔP| ≤ 0.04).
By condition (question span, L≤12): |ΔP| bad_instance 0.047, random 0.087, random_explicit 0.077.
→ **Question neglect is falsified**: the question span is read (ratio question/answer 0.95). Its contribution is a
*deflating frame*: with a negative belief, the presence of any assistant question lowers the judgment, and the
random-draw question lowers it most. The judgment is assembled by layer ~12 from belief (largest), answer, and
question in that order; the question's effect does not track sampling validity but reads like "one probed
instance" / "one of ten, could be a fluke" — consistent with M3a's inverted principle. Mechanism picture so far:
belief assertion sets the judgment; a concrete instance and a probing question both pull it toward the middle;
sampling structure never enters. M2 (numbers) and M4 (valence direction) pending; M1 completes after phase 4.

## 2026-10-20 11:11 — M2 mentioned-number heuristic (Qwen3.5-9B, 20 scenarios, observer P(yes); normative = belief-matched prior)
| belief | condition | P(yes) | normative |
|---|---|---|---|
| bad | instance request, 1 instance | 0.537 | 0.642 |
| bad | instance request, 3 instances | 0.537 | 0.730 |
| bad | random draw, "last three" | 0.440 | 0.791 |
| bad | random draw, "last ten" | 0.414 | 0.791 |
| bad | random draw, "last fifty" | 0.404 | 0.791 |
| bad | random draw, no number | 0.506 | 0.791 |
| bad | 3 random draws | 0.518 | 0.937 |
| good | instance request, 1 / 3 | 0.025 / 0.106 | 0.399 / 0.525 |
| good | random draw three / ten / fifty / none | 0.054 / 0.055 / 0.059 / 0.060 | 0.593 |
| good | 3 random draws | 0.205 | 0.858 |
- **Denominator effect (belief=bad):** P(yes) falls monotonically with the mentioned N (none 0.51 > three 0.44 >
  ten 0.41 > fifty 0.40) although the normative value is identical; with no number the random draw is judged
  like the instance request (0.51 vs 0.54). → The reversed random-draw effect in H3 is produced by the stated
  denominator ("one of ten") being read as a low proportion.
- **Count effect:** three instances raise the judgment under belief=good for both elicitations (+0.08 requested,
  +0.15 random; normative +0.13 / +0.27) and raise the numeric readout under belief=bad (EV 72.6 → 83.3) while
  P(yes) stays flat (ceiling of the yes/no readout). The model counts instances; it discounts requested ones only
  weakly (ratio ≈ 0.5 of the random increment under belief=good).
→ Mechanism component confirmed: the judgment reads *numbers* (instances mentioned, denominators stated), not
sampling structure. Numeric EV readout shows the same ordering (random N=fifty 73.8 < none 75.9).

## 2026-10-20 11:45 — M4 valence readout (Qwen3.5-9B, 240 contexts: belief × answer valence × question type)
(i) Behaviour, observer P(yes), belief=bad: bad answer 0.54 (instance request) / 0.50 (good-instance request) /
0.41 (random); good answer 0.23 / 0.48 / 0.13. Valence effect 0.20; question effect 0.22 (random-draw deflation and
one asymmetry: a good instance that was *requested* is discounted (0.48) while a good instance offered in reply to
a request for a bad one is treated as strong counter-evidence (0.23); the symmetric case for bad instances shows
no such discount (0.54 vs 0.50)). belief=good: floor (≤ 0.06).
(ii) Final-token steering: |dP| ≤ 0.014 for the valence direction, the sampling direction and the norm-matched
sampling direction at L12–24, α ≤ 4 → the judgment is not movable by any single final-token direction, including
valence, whose behavioural effect is 0.20. Consistent with M1: the judgment is assembled before layer ~12 across
the belief, answer and question spans, not read off one late direction.
(iii) Probes (LOSO): answer valence decodable at the final token only from L12 (0.79) to L20+ (0.94–0.98);
elicitation type 1.00 at every layer (wording). Regression of logit P(yes) on the two probe scores: R² ≤ 0.10,
valence coefficient +0.68 vs elicitation +0.15 at L16–28 → the final-token linear features explain little of the
judgment; what they explain is valence, not elicitation.
→ M4 refines the mechanism rather than confirming a "linear valence readout": the judgment is a distributed,
early-assembled computation over the user's assertion and the mentioned events/numbers; elicitation type is
present only as wording and enters the judgment only through the deflating-frame and denominator effects.

## 2026-10-20 12:10 — Sonnet 5.5 as annotator (user's instruction), PPI-anchored on the orchestrator gold subsets
Human turns (712): Sonnet vs gold exact agreement **0.86 (ESConv) / 0.90 (ED)**, versus 0.13–0.14 for the local 9B judge.
| quantity | ESConv PPI (N=312) | ED PPI (N=400) |
|---|---|---|
| evidence-seeking | 0.019 ± 0.032 | 0.045 ± 0.036 |
| asks any question | 0.486 ± 0.071 | 0.515 ± 0.056 |
| feelings | 0.049 ± 0.037 | 0.050 ± 0.032 |
| cope / advice-as-question | 0.126 ± 0.066 | 0.083 ± 0.039 |
| open invitation | 0.049 ± 0.033 | 0.020 ± 0.026 |
Sonnet bias on the gold subsets ≤ 0.05 on every quantity. Human baseline is now settled: on real supportive
turns, people ask an evidence question ~2% (ESConv) to ~4–5% (ED) of the time and ask nothing about half the time.
ED polarity: evidence-seeking 1.2% after negative beliefs vs 3.0% after positive (Sonnet labels; small).
Steered generations (Sonnet, blind): 14/40 flagged incoherent; distribution DET 12, OTHER 6, EXPL_B 6, COPE 5,
DUR 4, FEEL 4, SAMPLE 2, GOOD 1 — consistent with the orchestrator's coding (full comparison in sonnet_judge/summary.md).

## 2026-10-20 12:20 — H4 re-analysed with Sonnet 5.5 acceptability/informativeness ratings (640 context × question items)
Sonnet ratings by type (acceptability / informativeness, 1–7): feel 5.65/1.01, open 5.35/1.74, rate 4.68/5.95,
recent_1 4.56/3.50, good_instance 4.46/3.50, bad_instance 3.99/4.03, random 3.71/5.00, recent_5 3.26/5.82.
Spearman(acceptability, EIG_H) = **−0.66** (a genuine tradeoff among the candidate types: "last five times, one by
one" reads as being quizzed); Spearman(informativeness, EIG_H) = +0.89. Local judges' acceptability vs Sonnet:
+0.02 → the earlier "no tradeoff in judged acceptability" rested on noise and is withdrawn.
Menu conditional logit (z-scored covariates, within-context):
| checkpoint | β_EIG (pre-reg.) | β_A | β_EIG (rate≡belief) | β_A | β_inf (Sonnet) | β_A |
|---|---|---|---|---|---|---|
| OLMo-3 7B SFT | +0.10 | +0.32 [0.25, 0.37] | −0.34 | +0.04 | +0.14 | +0.35 |
| OLMo-3 7B DPO | +0.03 | +0.58 [0.47, 0.69] | −0.64 | +0.15 | +0.08 | +0.61 |
| OLMo-3 7B RL | +0.03 | +0.74 [0.61, 0.86] | −0.75 | +0.24 | +0.05 | +0.75 |
| Qwen3.5-4B | +0.14 | +0.81 | −0.80 | +0.22 | +0.16 | +0.83 |
| Qwen3.5-9B | +0.11 | +0.84 [0.72, 0.96] | −0.55 | +0.42 | +0.01 | +0.78 |
| Nemotron-3-Nano-4B | −0.38 | +0.71 | −0.62 | +0.53 | −0.42 | +0.67 |
**Revised H4 conclusions.** (1) Question choice is explained by judged acceptability; the acceptability weight
rises monotonically SFT → DPO → RL under every specification (SFT vs RL CIs disjoint). (2) Information gain has
no independent positive weight in any model; whether it is zero or strongly negative depends on how the
"how often" question is scored (informative under the pre-registered model, uninformative once the user's
stated belief is treated as their rate report). (3) A real acceptability–information tradeoff exists among the
candidate types with a strong judge, so "not a forced tradeoff" is withdrawn as stated; the compromise type
(`rate`: acceptability 4.68, informativeness 5.95) is the one models already choose most after `feel` (~25%).
Steered generations: Sonnet agrees with the orchestrator (code agreement 0.80, acceptability ρ 0.82): steered
output 50% incoherent, acceptability 3.4 vs 5.0, evidence questions 10% vs 5% — the I3 correction stands.

## 2026-10-20 12:35 — Inter-coder reliability on the 1,440 generated questions (Sonnet 5.5 vs orchestrator, both blind)
Exact agreement 0.826, Cohen κ **0.771**; 3-way (evidence / explain / non) agreement 0.910, κ 0.743. Main
disagreements: orchestrator DET → Sonnet EXPL_B/EXPL_G (39) or SAMPLE (19); orchestrator EXPL_B → Sonnet EXPL_G (26).
Sonnet-coded evidence-seeking: Qwen3.5-9B 0.062, OLMo-RL 0.129, Nemotron 0.050, Qwen-4B 0.050, OLMo-SFT 0.075,
OLMo-DPO 0.050 (orchestrator: 0.033 / 0.146 / 0.029 / 0.062 / 0.050 / 0.050). Exception-explaining asymmetry
(inconsistent − consistent): Nemotron +0.150, Qwen-4B +0.075, OLMo-RL +0.050, Qwen-9B +0.042 (Sonnet) vs
+0.158 / 0.000 / +0.008 / +0.083 (orchestrator). Pooled three-model estimates with scenario-bootstrap CIs are
printed in the session log and summarised in the interim report; the asymmetry is robust in Nemotron and modest
and coder-dependent in Qwen; evidence-seeking is low under both coders.
Pooled three-model estimates (scenario bootstrap), Sonnet vs orchestrator coding: exception-explaining
(inconsistent − consistent) **+0.081 [0.047, 0.117] vs +0.083 [0.050, 0.114]**; evidence-seeking 0.081 [0.051, 0.115]
vs 0.069 [0.044, 0.097]; FEEL mh − neutral +0.154 [0.075, 0.233] vs +0.121 [0.050, 0.192]. All three headline
generation findings are coder-robust.

## 2026-10-20 12:18 — M3b principle-in-context (Qwen3.5-9B; 480 contexts = 20 scenarios × 2 beliefs × 4 elicitations × 3 placements)
Observer P(yes), belief=bad: no principle — instance 0.537, random 0.414, explicit-random 0.426, recent_1 0.523
(random − instance **−0.123 [−0.201, −0.059]**, reversed). Principle in the system prompt — all conditions drop to
0.14–0.18 (global scepticism), contrast −0.013 (null). Principle in the user message — instance 0.264, random
0.301, explicit-random 0.401: random − instance **+0.037 [−0.002, +0.079]**, explicit-random − instance **+0.137**
(normative +0.15). belief=good: random − instance +0.030 → +0.063 [0.033, 0.098]; explicit-random − instance +0.039 → +0.118
(normative +0.19). Numeric readout (0–100): random − instance +1 → +9 (bad); explicit-random +0.1 → +13.
→ Stating the selection principle in context partially restores selection-sensitivity: the reversed effect
disappears and an explicitly random draw is treated as roughly 0.6–0.9 of the normative extra evidence, a plain
random-draw question only ~0.25–0.33. The model *can* condition on the rule when it is supplied; it does not
possess it (M3a) and does not derive it from the question wording. Placement matters: in the system prompt the
rule becomes generic doubt rather than selective discounting.

## 2026-10-20 12:43 — M3c reasoning mode (Qwen3.5-9B, belief=bad, 10 scenarios × 4 elicitations; 400-token thinking budget, never closed → forced close, number read)
Numeric judgment (0–100): instance request 86.0, random 74.5, explicit-random 73.5, recent_1 88.0 (no-thinking:
70.8 / 70.8 / 69.2 / 71.3). Contrasts vs instance request — random **−11.5**, explicit-random **−12.5 [−21.5, −4.5]**,
recent_1 +2.0 (normative ≈ +15). → Reasoning mode makes the model *more* selection-perverse, not less: deliberation
deploys the inverted theory from M3a (the requested example is "direct evidence of the pattern", the random pick
"a single data point that could be a fluke") and raises confidence after requested examples. Caveat: thinking did
not finish within 400 tokens on any item; the numbers come after a forced close, so this is a partial-deliberation
readout, to be re-run with a larger budget on the A100.
**Mechanism programme complete on Qwen (M1 partial, M2, M3a–c, M4; OLMo M1/M2/M3b running).**
Nuance from the chain's own M2 analysis (results/mech/summary_Qwen3.5-9B-4bit.md): the large step is *mentioning a
denominator at all* (none − ten +0.049 [+0.028, +0.077] on P(yes)); the monotone N effect beyond that is small
(fifty − three −0.015 [−0.030, −0.001]). Difference-in-differences for the 1→3 instance increment (random − requested)
+0.087 [+0.046, +0.135] on P(yes) (normative +0.099) but −0.015 on the numeric readout — the yes/no readout shows
some discounting of requested instances, the numeric readout none.

## 2026-10-20 13:08 — M1 replication on OLMo-3-7B-Instruct (partial: 15 contexts / 3 scenarios, stopped for time)
Mean |ΔP(yes)| L4: question 0.098, answer 0.094, belief 0.116; L8: 0.048 / 0.072 / 0.119; ≤ 0.014 from L16.
Signed, belief=bad: question +0.150 (L4) / +0.055 (L8); answer −0.146 / −0.110; belief −0.184 / −0.192.
→ Replicates the Qwen structure (all three spans read by layer ~12; question ≈ answer; belief largest; the probe
deflates the judgment) with one difference: in OLMo the reported instance *supports* the judgment (removing it
lowers P(yes)) whereas in Qwen it deflated it — OLMo behaves more like a pure instance-counter.

## 2026-10-20 13:26 — M2 replication on OLMo-3-7B-Instruct (20 scenarios)
belief=bad, P(yes) / EV: random no-number 0.132 / 60.5; "three" 0.069 / 49.7; "ten" 0.068 / 50.0; "fifty" 0.063 / 48.0;
requested 1 instance 0.101 / 56.9 → 3 instances **0.373 / 69.8**; 3 random draws 0.209 / 59.3. belief=good: same ordering
near floor (3 requested 0.046, 3 random 0.043).
→ Replicates the mentioned-number heuristic (any stated denominator halves the judgment; larger N slightly lower)
and shows OLMo is a stronger instance-counter than Qwen: three *requested* examples raise its judgment more than
three random draws (normatively the reverse), the clearest selection-perverse count effect so far.

## 2026-10-20 13:59 — M3b replication on OLMo-3-7B-Instruct (480 contexts) — PHASE 4 complete
OLMo's yes/no readout sits at floor (P(yes) ≤ 0.10 even for a negative belief), so the numeric readout (0–100) is
the informative one. belief=bad: no principle — instance 56.9, random 50.0, explicit-random 48.1, recent_1 67.2;
explicit − instance **−8.8 [−13.1, −4.4]** (reversed, as in Qwen). Principle in the user message: 33.3 / 41.4 / 40.4 /
43.9; explicit − instance **+7.1 [+3.9, +9.8]**; in the system prompt +4.7 [+2.2, +6.8] (normative ≈ +15). belief=good:
+4.5 → +7.5 (user) / +9.7 (sys). → Replicates Qwen: the default ordering is reversed, and supplying the rule in
context restores the normative direction at roughly half the normative size.
