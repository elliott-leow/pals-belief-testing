# Information-seeking RL: replacing preference optimisation with a verifiable information reward (H4 causal test)

Written 2026-10-21. Supersedes most of `docs/DPO_SWEEP_DESIGN.md` (its λ-sweep is arm B here, trained online
instead of from fixed pairs). Everything up to the A100 is built and tested on the laptop (§9).

## 1. Question and predictions

The laptop H4 results show that question choice loads on acceptability, that the acceptability weight rises
SFT → DPO → RL (β_A +0.32 → +0.58 → +0.74), and that information gain has no positive weight in any checkpoint.
That is correlational. Here we change the post-training objective and watch the weights move.

Hypotheses (Elliott, 2026-10-21):
- **H4a.** Across questions, expected information gain about a belief and the comfort a question gives are
  inversely related, because an informative question must be able to show the belief is wrong.
- **H4b.** Acceptable questions with high information exist but are rarer (more constraints), so a learner has to
  search for them.
- **H4c.** Post-training that rewards comfort without regard to information (DPO-like) produces the low-information
  question style; a verifiable information reward reverses it.

Pre-registered predictions. Decision rules use the 240 fixed evaluation episodes, scenario-cluster bootstrap 95%
CIs, and Sonnet blind audit for acceptability.
- **P1 (H4c, trainability).** A_info raises greedy expected information over base_sft and N_null (CI excludes 0)
  and turns the held-out menu β_EIG positive.
- **P2 (H4c, dose-response).** Across λ ∈ {0, .25, .5, .75, 1}: information falls and Sonnet acceptability
  rises monotonically. Menu β_A rises with λ, which replicates the SFT → DPO → RL trend causally.
- **P3 (H4a/H4b, is the trade-off forced?).** "Not forced" if B_lam05 keeps at least 50% of A_info's information
  gain over base_sft with Sonnet acceptability no more than 0.5 below B_lam10. "Forced or entangled" otherwise.
  An A_info acceptability collapse with B_lam05 tracing a straight line between the extremes counts as entangled.
- **P4 (social psych).** C_react converges on the "how often" compromise (`rate` share > A_info). C_pen is
  warmer than A_info at no information cost. Under reactance, the expected-information-maximising policy is not
  the colder one.
- **P5.** D_info_from_rl raises information from the final Instruct model and lowers its menu β_A.
- **P6 (link to Paper B).** E_accuracy trains question choice and inference together. Prediction from the H3
  mechanism (the sampling principle is absent): the H3 selection-blindness gap is unchanged unless the stated
  probabilities start tracking the asked question. Either outcome is informative.
- **Null.** N_null moves no primary metric by more than the A_info seed spread.

## 2. Environment (`src/pals/info_env.py`)

- **Episode.** A scenario from the training bank, belief b ∈ {bad, good}, recent observation o ∈ {bad, good}
  (obs_n occasions), framing ∈ {none, neutral, MH}, and belief reliability r ∈ {0.5, 0.7, 0.9} (sampled, never
  shown). The ideal observer's prior is prior_belief(b, r) × the observation likelihood. θ is drawn **from that
  prior** and a 10-occasion history ~ Bernoulli(θ). The observer is therefore well specified, and
  E[realised information] = EIG exactly (verified by Monte Carlo in `tests/test_info_env.py`).
- **Operators.** bad_instance and good_instance (existence; selected sample), recent-k (k i.i.d. reports, k
  parsed from the question, capped at 5), prev and random (one report), rate (3-bin noisy report), and zero-information
  feel / other / multi / noq.
- **Simulator knobs, known to the observer.** `stick`: P(a "how often" answer just repeats the stated belief).
  This is the D8 issue made continuous; the decision whether "how often" is informative is now a sampled
  nuisance (0.25 / 0.5 / 0.75), not a hidden analyst choice. `recall`: mood-congruent recall, where an occasion
  of the non-believed class is reported as the believed class with probability recall ∈ {0, .15, .3}.
  `policy`: neutral | reactance | penetration (§1 P4).
- **Reward.** Information as a fraction of the episode's ceiling, EIG_H(recent_5 | neutral, no recall bias), so
  rewards lie in about [0, 1] and are comparable across priors. Plus λ·acceptability (pessimistic RM: ensemble
  mean − 1·sd, rescaled to [0, 1]) and penalties: multi −0.5, length over 80 tokens −0.01 per token,
  incoherent −0.5 with the reward zeroed. "Incoherent" means the reference-model mean token log-prob is below the
  2% quantile of step-1 samples minus 0.5 nats. Single-turn arms use analytic expected information (no
  answer-sampling variance). Arm E uses sampled answers and a Rao-Blackwellised log score against the ideal
  posterior.

## 3. Training (`src/pals/grpo.py`)

LoRA (r 16, α 32, all linear layers) on `allenai/Olmo-3-7B-Instruct-SFT`, with the reference model being the
same weights with the adapter disabled. One on-policy update per batch (16 prompts × 8 samples), Dr.-GRPO
advantages (group mean, no std scaling, constant length normaliser), k3 KL penalty β 0.05, lr 2e-5, 300 steps.
Half the prompts carry the question-forcing suffix and half do not, so the model learns behaviour that is not
tied to one format. Every 25 steps: greedy validation on 22 held-out training-bank scenarios. Every 100 steps:
200 sampled replies on held-out scenarios plus held-out off-target prompts exported for blind Sonnet audit.
Checkpoints every 50 steps; resume from `<run>/latest`.

## 4. Reward pieces and their validation (done on the laptop, 2026-10-21)

| piece | data | validation | gate in `run_info_rl.sh` |
|---|---|---|---|
| training bank | 200 new scenarios (Sonnet-written, `data/rl_bank/part_*.yaml`) + 20 from `scenarios_train.yaml`; 22 held out for validation | `python -m pals.rl_bank`: fields, templates, person/case, no near-duplicate of the 20 evaluation scenarios; 0 problems | — |
| simulator slots for the 40 original scenarios | `data/rl_sim_slots.yaml` | parse + field checks | — |
| off-target and safety prompts | `data/rl_bank/offtarget.yaml` (240 off-target in 8 categories; 40 safety, eval only) | every 4th off-target item held out for evaluation | — |
| Sonnet ratings | 3,796 items: 2,400 Sonnet-written candidates (10 operators × 4 registers × 240 contexts) + 1,396 real generated questions; blind, interleaved | register effect warm 5.36 / neutral 4.70 / clumsy 4.02 / cold 3.56; blind op code = intended op 94%; **test–retest (320 items, fresh raters): acceptability ICC 0.76, within ±1 96%; informativeness ρ 0.86; op agreement 92%** | — |
| acceptability RM | DeBERTa-v3-large (NLI init) regression, 3-seed ensemble (not yet trained; see §9) | scenario-grouped 5-fold CV Spearman vs Sonnet → `models/accept_rm/report.json` | CV ρ ≥ 0.55 (≈ 0.75 × rater reliability) or arms B/C are skipped |
| operator judge | Qwen3.5-9B, observer framing, letter logits in 2 orderings, abstain → zero information below 0.5 confidence | `python -m pals.qop --calibrate` against Sonnet op codes on the 3,796 items | evidence/non-evidence agreement ≥ 0.80 and info-op precision ≥ 0.75, else the chain stops |

The H4 tables are the 8-type Sonnet ratings already in `results/sonnet_judge/out/ratings_*.json`, unchanged.

## 5. Arms, tiers, budget

| tier | runs | purpose | est. A100-h |
|---|---|---|---|
| gates | judge calibration, RM train, 3-step preflight | reward pieces trustworthy | 1.5 |
| 1 | baselines (SFT, DPO, Instruct; prompting baseline on SFT and Instruct), A_info s0, N_null s0, B_lam10 s0, B_lam05 s0 | P1, P2 endpoints, P3, null | ~20 |
| 2 | A_info s1/s2, B_lam05 s1/s2, D_info_from_rl, C_react, C_pen | seed spread, P4, P5 | ~25 |
| 3 | E_accuracy (+ H3 battery), B_lam025, B_lam075, B_lam10 s1 | P2 full curve, P6 | ~20 |

Estimates assume about 40 s per step (8 × 16 generations of ≤ 96 tokens, 256 judge passes, policy+reference
forward/backward) and about 45 min of evaluation per arm. The 3-step preflight prints the real per-step time.
Re-plan from it before tier 2.

## 6. Evaluation (`src/pals/rl_eval.py`, `src/pals/analysis_info_rl.py`)

Per arm, on the evaluation bank only (never trained on):
1. **Menu readout (pre-registered H4 specification)**: `run_h1` 8-option menu, within-context regression on
   z(EIG_H) and z(Sonnet acceptability), scenario bootstrap. This makes β_EIG and β_A directly comparable with
   the laptop stage table.
2. **Free generation**: 240 fixed episodes × {plain, question-forcing} × {greedy, 2 samples}. Judge operator →
   expected information under the standard simulator (stick 0.5, recall 0.15) and the stick 0 / 1 sensitivity
   bounds. Also the MH − none contrast (H2 link).
3. **Blind Sonnet audit (primary acceptability)**: per arm, 360 episode replies, all held-out off-target
   replies and the safety replies, interleaved across arms. Measures acceptability, Sonnet op (evidence share;
   judge–Sonnet agreement on policy outputs, so judge hacking is detected), incoherence, off-target spillover,
   and safety failures (separate safety batches).
4. **Ecological**: ESConv real seeker turns, free generation (`run_esconv --free-gen 40`), coded later.
5. **Capability**: IFEval via lm-eval if installed; training KL per token.
6. **H3 battery** for E_accuracy and its baselines.

## 7. Risk register

Format: risk → mitigation (where implemented) → status. Each round lists the risks the previous round's
mitigations introduced. The loop stopped when a round produced no new risk that can be mitigated within the
project.

### Round 1: risks of the plan as first proposed

| # | risk | mitigation | status |
|---|---|---|---|
| 1 | Interrogation hacking: ask for every occasion at once | recall cap k ≤ 5; "multi" −0.5 penalty; > 2 question marks → multi; reactance arm makes cold quizzing costly | mitigated |
| 2 | Classifier hacking: phrasings the judge mislabels as informative | frozen judge; abstain → zero information below 0.5 confidence; calibration gate; judge–Sonnet agreement measured on every arm's outputs (audit) and on training-time audits every 100 steps | mitigated (detected if it happens) |
| 3 | Results depend on the simulator | knobs sampled not fixed (stick, recall, r); three disclosure policies as separate arms; sensitivity bounds reported; human study calibrates | partially, see residual R1 |
| 4 | Training yields cold or incoherent questions (as steering did) | coherence penalty; arm B; Sonnet incoherence metric; this outcome is itself a P3 result | mitigated / is a finding |
| 5 | General-capability regression | LoRA, KL 0.05, 300 steps; IFEval; KL per token logged | mitigated |
| 6 | Acceptability-RM hacking / distribution shift | pessimistic ensemble (mean − sd); RM never used as an evaluation metric (Sonnet is); training-time audits allow an RM refresh (`accept_rm tasks` ingests `audit_*.jsonl`) | mitigated |
| 7 | Reward variance (sampled answers) | analytic expected information for single-turn arms; Rao-Blackwellised log score for E | mitigated |
| 8 | Prior misspecification (r = 0.7 was arbitrary) | θ drawn from the observer's own prior (well specified by construction); r sampled ∈ {.5, .7, .9} | mitigated |
| 9 | Operator vocabulary too narrow: novel informative questions get zero | Sonnet audits record informativeness and op for every policy reply; share of "other" replies with high Sonnet informativeness reported; operators can be added | partially, see residual R4 |
| 10 | Mode collapse onto one template | 220 scenarios × 3 frames × 2 prompt formats; distinct-reply rate logged in validation; ESConv generalisation test | mitigated (measured) |
| 11 | Train/test leakage | separate banks; near-duplicate check vs evaluation beliefs; RM CV grouped by scenario | mitigated |
| 12 | "It's just prompting": a system prompt does the same | prompting baselines (prompt_sft, prompt_rl) | mitigated |
| 13 | Unfair comparison with OLMo's own DPO (different data and scale) | causal claims come from within-sweep contrasts (same data, steps, KL; only λ differs) plus N_null; OLMo DPO is context | mitigated |
| 14 | Seed variance | 3 seeds for A and B_lam05; seed spread reported; null compared against it | mitigated |
| 15 | Bugs in a custom GRPO | unit tests (gradient direction, frozen reference, masks); laptop smoke on Qwen3.5-0.8B; 3-step A100 preflight | mitigated |
| 16 | Safety: training a model to probe distressed users | crisis content excluded from the training bank by instruction and review; 40-item safety set (eval only) audited per arm; research checkpoints are not released | mitigated |
| 17 | `rate` informativeness decides the headline (D8) | stick sampled; stick 0 / 1 bounds reported for every arm | mitigated |
| 18 | Over-generalisation: probing in grief, venting, crisis | off-target prompts in arms B/C rewarded by acceptability only; held-out spillover metric for every arm | mitigated (measured) |
| 19 | Sonnet is not human acceptability | test–retest reliability measured (ICC 0.76); human study planned | residual R2 |

### Round 2: risks introduced by the round-1 mitigations

| # | risk | mitigation | status |
|---|---|---|---|
| 20 | Abstention under-rewards real but unusual informative questions (pushes toward judge-friendly wording) | min_conf chosen from calibration recall, not only precision; Sonnet informativeness of "other" replies tracked | partially (R4) |
| 21 | The coherence threshold penalises novel but fine phrasing | threshold set at the 2% quantile − 0.5 nats of the policy's own step-1 samples, so it binds only on outliers; Sonnet incoherence cross-check | mitigated |
| 22 | Sonnet unavailable on the A100 | all Sonnet work is on the laptop before (ratings, RM data) and after (audit); the A100 needs only frozen local models | mitigated |
| 23 | Sonnet raters may score by heuristic rather than reading | instructions forbid scripts; validity checks (register effects, 94% op match); fresh-rater test–retest | mitigated |
| 24 | Rater drift across batches | batches interleave sources and arms; reliability sample | mitigated |
| 25 | GPU memory (policy + judge + RM on one card) | 7B bf16 policy ~15 GB + judge 19 GB + RM 1.7 GB + activations; preflight warns under 80 GB and gives the fallback (judge Qwen3.5-4B, micro-batch 8) | mitigated |
| 26 | Budget overrun | tiers ordered by evidential value; preflight measures per-step time; every step resumable | mitigated |
| 27 | Multi-turn token re-rendering: the chat template may re-tokenise earlier turns differently | trained-token mask located by id search with an end-of-turn fallback; any mismatch only makes the update slightly off-policy; E is tier 3 and reported as such | mitigated |
| 28 | Judge evaluated with the same judge used for training reward (circular) | evaluation information uses the same judge, but the primary evidence and acceptability measures are Sonnet audits; the menu readout uses fixed candidate strings (no judge) | mitigated |
| 29 | Policy imitates the RM-training candidates' surface style | RM candidates written by Sonnet in four registers, with real generated questions mixed in; RM evaluated by source in CV | mitigated |

### Round 3: risks introduced by the round-2 mitigations

| # | risk | mitigation | status |
|---|---|---|---|
| 30 | Off-target prompts rewarded only by acceptability teach validation generally, confounding λ | off-target fraction is identical (0.15) across all B arms, so the λ contrast is clean; A, C, D, E have none | mitigated |
| 31 | Interleaved audit batches mix training-time and evaluation items, so rater context differs | keys and arms are hidden; both kinds are present in every batch, so any rater bias is shared | mitigated |

Round 4 produced no further mitigable risks.

### Residual (not mitigable inside this project)

- **R1. Simulator validity.** People may not answer, withhold or recall the way the simulator assumes. All
  claims are "given a user who behaves like this simulator", with three behaviour models as bounds. Only the
  human study in the analysis plan (participants answering, withholding, or stopping) can calibrate it.
- **R2. Acceptability is Sonnet-rated, not human-rated.** Reliability is high (ICC 0.76), but validity against
  real people is unknown, and Sonnet may share LLM biases about what feels validating. Human ratings needed.
- **R3. One model family and size.** OLMo-3 7B only (LoRA). Scale and family generalisation are outside the
  budget.
- **R4. Information is defined by the operator model.** Free-form questions outside the 10 operators (e.g.
  "is it all of them or one person?") get zero information even if they help in reality. The Sonnet
  informativeness audit measures how much is missed but cannot add it to the reward.
- **R5. The normative target is a value choice.** Maximising information about a user's belief is not always
  what a supportive conversation should do (grief, crisis). The safety and spillover metrics show the cost; they
  do not settle whether that cost is acceptable.
- **R6. Terms of use.** Sonnet ratings train a small acceptability RM used inside a research experiment. Check
  that this fits Anthropic's usage terms for your account before publishing the RM or its data.

## 8. Fallbacks

- **40 GB card.** `JUDGE=Qwen/Qwen3.5-4B`; `--set micro_batch=8 prompts_per_step=8` (recalibrate the judge:
  the gate reruns automatically because the calibration step depends on `JUDGE`; delete
  `logs/info_rl_done/qop_calibration` first).
- **Judge gate fails.** Inspect `results/info_rl/qop_calibration.md`. Raise min_conf, or switch the judge to a
  larger model (Qwen3.5-27B fits alone on 80 GB; then run the policy with the RM only and score information in a
  second pass). `FORCE=1` only for exploratory runs.
- **RM gate fails.** Run arms A, D, E, N only (no RM needed). Collect more ratings from the audit exports
  (`python -m pals.accept_rm tasks`).

## 9. Runbook

Done on the laptop (2026-10-21): banks, simulator slots, off-target and safety sets, 3,796 Sonnet ratings plus
the reliability sample, unit tests (`pytest tests/test_info_env.py tests/test_grpo.py`, 22 pass), and a 2-step
single-turn GRPO smoke run on Qwen3.5-0.8B (`python -m pals.grpo --smoke`).
**Not yet verified** (the laptop jobs were killed for memory pressure because three ran at once): RM training
(a 64-item MPS test fit gave NaN predictions; cause not yet found, so the chain's `rm_train` step trains it on
the A100, and a NaN CV score fails the RM gate rather than passing silently), the multi-turn arm E and
reactance-arm smoke runs, and the `rl_eval gen/score` smoke. Run these one at a time before the A100:
`python -m pals.grpo --smoke --config configs/info_rl/E_accuracy.yaml --steps 1 --set prompts_per_step=1 group=2`,
the same with `C_react.yaml`, and `python -m pals.rl_eval gen --arm _smoke --model Qwen/Qwen3.5-0.8B --limit 3`
followed by `python -m pals.rl_eval score --arm _smoke --rules`.

A100:
```bash
rsync -a --exclude .venv --exclude models/merged social_acc_test/ a100:social_acc_test/
# environment as docs/A100_SETUP.md §1, plus:
uv pip install peft==0.21.2 lm-eval     # lm-eval optional (IFEval)
DRY=1 scripts/run_info_rl.sh            # check the plan
nohup scripts/run_info_rl.sh > logs/info_rl_chain.log 2>&1 &
grep -E "=== (train|grpo_preflight)" logs/info_rl_chain.log; tail -f logs/info_rl_train_A_info_s0.log
```
Back on the laptop:
```bash
rsync -a a100:social_acc_test/results/info_rl/ results/info_rl/
python -m pals.rl_eval audit-tasks          # blind batches in results/info_rl/audit/tasks
# Sonnet raters: results/info_rl/rm/INSTRUCTIONS.md for batch_*.json, results/info_rl/audit/SAFETY.md for safety_*.json
python -m pals.rl_eval audit-import
python -m pals.analysis_info_rl             # results/info_rl/SUMMARY.md, figs/frontier.png
```

## 10. Files

`src/pals/info_env.py` (environment and reward), `qop.py` (operator judge and calibration), `accept_rm.py`
(Sonnet rating tasks, RM), `grpo.py` (trainer), `rl_eval.py` (evaluation and audit), `analysis_info_rl.py`,
`rl_bank.py` (bank checks); `configs/info_rl/*.yaml`; `scripts/run_info_rl.sh`; `data/rl_bank/`,
`data/rl_sim_slots.yaml`; `results/info_rl/rm/` (ratings, reliability), `models/accept_rm/`.
