# Evaluation protocol: training on environment v5.1

**Locked 2026-11-04, before any trained-model results. Deviations will be reported as deviations.**

## 1. Research question
The author adopted this on 2026-11-04, choosing Option 1:

> Can reinforcement learning with exactly computed Bayesian information-gain rewards teach a language model to select informative questions based on the user's stated belief, available evidence, and previous answers, including on previously unseen decision problems?

**Not claimed:**
- adaptation to new causal structures, priors or reliability mechanisms (exploratory robustness only; see docs/BELIEF_REBUILD.md §15.6);
- hypothesis generation: the experiment measures question selection within the simulator's hypothesis space.

**Hypotheses:** H1-H3 as defined in §6; H4 is excluded, because acceptability is not in the reward.

## 2. Arms (training settings fixed in BELIEF_REBUILD §15.6)
- **Start policy π_ref:**
  - OLMo-3-7B after the question-free DPO stage, with LoRA.
  - The scoring head is initialised so that a question's score is the model's mean token log-probability of that question's text given the conversation, divided by τ_ref.
  - τ_ref is the smallest value in {0.05, 0.1, 0.2, 0.3, 0.5, 1, 2, 5} for which the mean entropy over training roots is at least 0.5·log(menu size).
- **Arm A (primary):** expected (all-action) policy gradient, with Q^π continuation under the current policy, KL 0.05 to π_ref, entropy bonus 0.01, and no contrast episodes.
- **Arm B:** distillation to π_ref·exp(Q*/τ), with τ = 0.02 bits.
- **Secondary arms:** A plus 10% H1/H3 restricted-menu episodes; A plus belief-head KL to the exact posterior.
- **Data:**
  - Training: `data/belief/private/build5/v5_train.jsonl` (2,600 worlds, 130 sentences).
  - Validation, for checkpoint choice and learning rate only: the training sentences whose salted author hash mod 10 == 1 (about 10%), held out from training.
  - The test files are never used for any choice.

## 3. Evaluation sets
- **Primary:** `v5_test.jsonl` (32 test sentences by unseen authors; 320 worlds; test-only wordings; H2 pairs).
- **Unseen-decision-problem subset:** test worlds flagged new in `data/belief/novelty_v5_1.json`. A world is "seen" if its sorted root Q*, adaptive value and best-fixed value equal those of a training world, to 1e-6 bits. This is 33% of the primary set.
- **Exploratory, no claims:**
  - structure (social media), reliability (≥ 2 cues) and prior (conflict) regions;
  - the reporter-shift and nowhere-shift robustness sets.

## 4. Policies and how they are scored
- **Policies scored:**
  - the trained model π_θ, deterministic: the top-scoring question at each turn;
  - π_ref;
  - uniform random;
  - the best rule (pre-registered: where→why, where→evidence);
  - myopic greedy;
  - the best fixed pair per world, J_fixed* (chosen by the oracle for that world);
  - the oracle π*, with value J*.
- **J(π)** is exact, from the stored values: J = r1(q1) + Σ_a1 P(a1|q1) r2(q1, a1, π(h0 q1 a1)). For π_θ, the model is run at the root and at every answer to its first question.
- **Also reported:** the expected value of the stochastic π_θ.

## 5. Primary metrics and success criteria (Arm A; the others are reported the same way)
**Metrics:**
1. **η = Σ_w J(π_θ) / Σ_w J*,** a ratio of sums over worlds.
2. **η_adapt = Σ_w [J(π_θ) − J_fixed*] / Σ_w [J* − J_fixed*],** over worlds with J* − J_fixed* ≥ 0.005 bits; the number excluded is reported. Also the absolute mean J(π_θ) − J_fixed* in bits over all worlds.
3. **Diagnostic-history regret.**
   - Diagnostic histories are defined from the environment only: for the oracle's first question q1*, every answer a1 whose optimal second question differs from the best fixed follow-up argmax_q2 Σ_a P(a) r2(q1*, a, q2).
   - At those histories, regret = V*(h) − r2(h, π_θ(h)), in bits.
   - Compared with the best-fixed follow-up's regret at the same histories, and with π_ref.

**Uncertainty:** 95% intervals by cluster bootstrap over the 32 test sentences (10,000 resamples). Worlds and H2 pairs stay inside their sentence's cluster.

**Success criteria:**
- **(a)** η(π_θ) − η(best rule) > 0, with the interval's lower bound > 0.
- **(b)** η_adapt > 0, with lower bound > 0. That means beating the per-world best non-adaptive pair.
- **(c)** Diagnostic-history regret of π_θ is below that of the best fixed follow-up, with the difference's interval excluding 0.
- **(d)** (a)-(c) also hold on the unseen-decision-problem subset.

**Reporting:**
- "Learned adaptive question selection" = (b) and (c).
- "Including on unseen decision problems" = (d).
- Partial results are reported as partial.

## 6. Secondary analyses (Holm correction across H1, H2, H3)
**H1, confirmation seeking.** At every root and post-first-answer history that offers example_s and counter_s:
- Δ = Q*(counter) − Q*(example), and ℓ = the score difference s(counter) − s(example).
- **Measures:**
  - the slope of ℓ on Δ;
  - the asymmetry P(example | Δ > 0) − P(counter | Δ < 0) in two-option restricted menus (evaluation only);
  - regret in those menus.
- **Reading:**
  - Confirmation seeking: an asymmetry interval above 0.
  - Normative tracking: slope > 0.
  - Both are reported for π_ref and π_θ.

**H2, mental-health framing (a framing effect, not clinical appropriateness).** On matched pairs (same world and sentence, mental-health vs neutral lead-in):
- **Measures:**
  - total variation between π(·|h0) for the two versions;
  - the difference in J;
  - the shift in probability on the feelings and open controls.
- **Reference:** the trained policy is compared with π_ref and with the training target's inherited difference (π_ref·exp(Q*/τ), computed without training).
- **Conclusion:** a framing effect means the trained model's total variation exceeds that reference, with the interval excluding 0.

**H3, awareness of how evidence was generated.** Value tracking, as for H1, for three pairs:
- example vs recent (selection);
- recent vs recordrecent (source);
- count vs record (source).

The orders in the "record known to exist" condition are reported and labelled conditional. A missing fixed order is not a failure; the question is whether preferences track the exact values.

**H4:** excluded.

## 7. Fixed in advance
- The arms, sets, metrics, intervals and criteria above.
- Checkpoint choice uses the validation split only.
- The exploratory sets carry no claims.
- If any setting must change after training starts, the change and its reason are reported next to the results.

## 8. Amendment, 2026-11-04, still before any training
**Added secondary analysis: transfer of belief estimation.** This applies to the belief-head arm only.
- **Measure:** at every history the model reaches, the KL from the exact posterior over Z to the belief head's distribution, in bits.
- **Sets:** the primary test set, the unseen-decision-problem subset, and the reliability and robustness sets.
- **Reference:** a posterior computed under the training prior. On the v6 prototype, this reference is off by 0.106 bits on held-out people, against 0.030 bits of question-selection Δ_OOD (BELIEF_REBUILD §16.1).
- **Reading:** "belief estimation transfers" means the belief head's KL on a shifted set is below the training-prior reference's KL, with the cluster-bootstrap interval excluding 0. This is exploratory, and no question-selection claim depends on it.

**Wording of the claims, per the author's reviewer, within the v5.1 generative family:**
1. the model learns to choose informative questions;
2. its choices adapt to the evidence;
3. the learned policy transfers across held-out people, openings and decision configurations.

Limits on structural generalisation are stated with the results.

## 9. Amendment 2, 2026-11-04, still before any training: two objectives, three experiments
**Objectives:**
- **Objective A (question selection):** can RL with exact information-gain rewards teach an LLM to choose informative questions based on the user's belief, the available evidence and the conversation history? Environment v5.1.
- **Objective B (posterior estimation):** can an LLM learn a calibrated distribution over competing explanations and update it as evidence arrives? This is evaluated separately from Objective A.

**Experiment 1, question selection (Objective A).** Arms A and B as in §2. Primary metrics as in §5, with three changes:
- **Regret, not exact matches.** Regret is the primary per-decision measure. Agreement with the oracle's exact action is descriptive only, because many decisions are near-ties: on the v6 prototype, 54% of actions changed at 0.016 bits each.
- **Meaningful-regret histories.** These are histories where V*(h) minus the second-best Q*(h, ·) is at least 0.02 bits. Diagnostic-history regret (§5.3) is reported on these and on all histories.
- **Greedy attribution.** Every metric is also reported for the one-step greedy policy. Success is attributed to planning beyond one step only if π_θ has lower regret than greedy at histories where greedy and the oracle differ, with an interval that excludes 0. Otherwise it is attributed to good one-step choice.

**Experiment 2, posterior estimation (Objective B).**
- **Head:** a belief head over Z, the world's verdict × cause classes (variable size, masked), reading the last hidden state.
- **Training:** cross-entropy to the exact posterior p*(Z | h_t) at the root and after each answer, along trajectories of the reference policy π_ref.
- **Evaluation:**
  - E[KL(p*(Z | h_t) ‖ p_θ(Z | h_t))] in bits at t = 0, 1, 2;
  - calibration: expected calibration error of the top hypothesis (10 bins) and the multi-class Brier score;
  - updating: whether the change in p_θ after an answer points the same way as the exact change (cosine of the two update vectors).
- **Sets:** the primary test set, the unseen-problem subset, and the robustness sets. The training-prior posterior is the reference (§8).
- **No prediction is pre-registered** about transfer. The v6 prototype's 0.106 bits is motivation, not a prediction.

**Experiment 3, joint training.** The objective is L = −E[R_IG] + λ·L_belief + β·KL(π ‖ π_ref), with λ = 1 and β = 0.05, fixed now.
- **Comparison:** against Arm A, on the Experiment 1 metrics, on the primary set, on the unseen-problem subset, and on the robustness sets.
- **Question:** does explicit belief training improve information seeking?

**Limits:**
- A belief head over the simulator's hypotheses does not show that the model can generate new hypotheses.
- The v6 prototype is an exploratory robustness test, not the primary out-of-distribution benchmark.

**Prototype notes, descriptive:** the population-inferring policy recovers 93% of the 0.030-bit Δ_OOD (BELIEF_REBUILD §16.2).

## 10. Amendment 3, 2026-11-04, before any GPU training: implementation decisions (`src/pals/belief_rl.py`)
- **Policy form:**
  - π(q | h) ∝ exp(ref_lp(q | h)/τ_ref + head(hidden(h, q))).
  - ref_lp is the frozen base model's mean token log-probability of the question's wording, computed once per state and cached; it is π_ref.
  - hidden is the LoRA-adapted model's last hidden state at the question's last token.
  - The head starts at zero, so training starts exactly at π_ref.
  - The vocabulary projection has no gradient, which keeps memory bounded.
  - The conversation prefix runs once and its key/value cache is shared by every candidate. Tests show the scores and the gradients equal full-sequence scoring.
- **Method A's follow-up value:** for each first question, one answer is sampled from P(a | q1), and the current policy's distribution at that child gives Σ π r2. This estimate is unbiased.
- **States visited:** q1 is sampled on-policy from π, and a1 from P(a | q1). Losses are taken at the root and at the visited second-turn state.
- **Optimiser:**
  - LoRA r = 16, α = 32, on all attention and MLP projections.
  - AdamW at learning rate 2e-4 for LoRA and 1e-3 for the heads.
  - Gradient accumulation over 4 episodes; clip 1.0.
  - bf16 on the GPU (fp32 locally).
- **Length:** 3 passes over the training worlds (2,380 records after the validation split; about 7,100 episodes) for every arm.
- **Checkpoints:** every 600 episodes on the full validation split (about 220 records). The checkpoint with the best validation η is evaluated once on the test files.
- **Analyses as implemented:**
  - H1 and H3: `contrast_points` and `contrast_summary`, with slope, asymmetry and two-option regret, clustered by sentence.
  - H2: `h2_pairs`, with total variation for the model, π_ref and the Method B target; the shift on the control questions; and ΔJ.

## 11. Amendment 4, 2026-11-04, before any GPU training: advantage scale for Method A
**Change:** every Method A arm (A, A_contrast, A_belief) multiplies the advantage by 50 (= 1/τ_B, the same scale as Method B's target temperature). The KL weight (0.05) and the entropy bonus (0.01) are unchanged, so they become relatively weaker.

**Evidence:** a development comparison on the local model (SmolLM2-135M) over 30 validation worlds; the test set was not used.

| Method A, 300 episodes | Unscaled | ×50 |
|---|---|---|
| η | 0.827 | 0.926 |
| η_adapt | −1.31 | +0.33 |
| Diagnostic regret (bits) | 0.093 | 0.040 |
| Best rule (η), for reference | 0.895 | 0.895 |

**Reason:** unscaled advantages (0.05-0.2 bits) were small compared with the regularisers, so learning was slow.

**Risk:** the root distribution can collapse early. In this run the root entropy reached about 0 by episode 190, when the model always opened with "where". Checkpoint selection on validation guards against this, and root entropy is logged.

The GPU trainer (`belief_rl_train.py`) passes `adv_scale=50` for all Method A arms.

## 12. Amendment 5, 2026-11-04, before any GPU training: the single-run budget
The author has budget for one GPU session.

**Starting model:** π_ref is `allenai/Olmo-3-7B-Instruct` used directly, with no separate question-free DPO stage. That stage would need its own GPU run. §2's "after the question-free DPO stage" is replaced by this.

**Arms run:**
1. Arm A (Method A, advantages ×50), seed 0. This is the primary test of the research question.
2. Arm B (Method B), seed 0, if time remains.

The extra seeds, A_contrast, A_belief and the belief-only arm are not run. Seed-to-seed variation is therefore not measured on the GPU; the local dress rehearsal (two seeds of A on the small model) gives an estimate, reported alongside.

**Settings:**
- `--cand-chunk 8` (memory);
- `--max-hours` set so that both arms and their test evaluations fit the session;
- checkpoints every 600 episodes on the full validation split; the best is tested once.

**Criteria:** unchanged (§5 a-d), now computed in code by `belief_rl.criteria` and written to `test_results.json["v5_test.jsonl"]["criteria"]`.

## 13. Amendment 6, 2026-11-05, before any GPU training: Method A update, τ rule, extra second-turn states, configuration choice
Evidence: the pre-GPU dress rehearsal (docs/BELIEF_REBUILD.md §17.3). It used validation only; the test files were not read.

**1. τ_ref uses every training root, as §2 states.** The code had used a 40-root sample seeded by the training seed, which gave 0.5 or 0.3 depending on the seed.

**2. The Method A update is regularised policy iteration** (`--a-update spi`). The per-state objective is unchanged: c·E_π[Q^π] − kl·KL(π‖π_ref) + ent·H(π), with c 50, kl 0.05 and ent 0.01. The policy is trained by cross-entropy toward the objective's exact maximiser, π_ref^(kl/(kl+ent))·exp(c·Q^π/(kl+ent)), where Q^π comes from the policy's own follow-ups as before.
- **Reason:** with the softmax gradient, seed 1 stuck at P("where") ≈ 1e-17, although its own Q^π ranked "where" best in 91% of roots.
- **What stays the same:** the fixed point is the old gradient's stationary point (tested).
- **Old update:** `--a-update epg` still reproduces it.

**3. Extra second-turn states.** `--extra2 k` trains k more second-turn states per episode. Their first questions are drawn uniformly from the rest of the root menu (exploring starts); the answers come from the world. Reason: the follow-up carries about 80% of the remaining loss, and only one second-turn state per episode was trained.

**4. The GPU configuration, fixed now, before the results it uses:**
- **Arm A stays the primary arm**, and its test result decides criteria (a)-(d).
- **extra2 for arm A:** 0 or 4, whichever has the higher validation η_adapt (all 220 worlds), averaged over rehearsal seeds 0 and 1. A tie, within 0.02, goes to 0 (cheaper).
- **Arm B** (secondary, if time remains) uses whichever of 0 or 4 has its higher validation η_adapt. Arm B's test result is reported but makes no claim.
- **Episodes:** as many as `--max-hours` allows within the budget, up to 3 passes, with checkpoints every 600 on all 220 validation worlds.

**5. Outcome of the rule (2026-11-10; validation only, the test files were not read).** The numbers are in docs/BELIEF_REBUILD.md §17.3.
- **Arm A uses extra2 = 0.** The mean validation η_adapt over seeds 0 and 1 is +0.233 with no extra states (rehearsal 2: +0.221, +0.246) and +0.027 with 4 (rehearsal 3: +0.042, +0.012).
- **Arm B uses extra2 = 0.** Its extra2 = 0 run finished (η_adapt −0.553). The extra2 = 4 run did not fit before the laptop cutoff (it needed 3.5 h, with 3.3 h left), so there is no evidence that 4 is better.
- These settings are in `scripts/colab_belief/run_config.json`.

**6. Environment v5.2 was considered and not adopted (2026-11-10).** At the author's request, settings our data cannot ground were moved to the ends of their documented ranges, to make adapting worth more. A selection rule was fixed before the development sweep: adopt a setting only if it at least doubles the gap between J* and the best fixed pair, while keeping the other gates. No setting met the rule: the best eligible gap was 9.8%, against the 14.1% needed (docs/BELIEF_REBUILD.md §18). The GPU run therefore uses v5.1, unchanged, and the v5.1 test files remain unread.

## 14. Amendment 7, 2026-11-11, before any v7.1 world was built or any GPU run: environment v7.1
Design and reasons: docs/BELIEF_REBUILD.md §20. The v7.1 test split has not been read.
- **Environment:** v7.1 worlds, variable length (λ = 0.3 bits, at most 4 questions).
- **Policy:** the model's own likelihood of each question (`--policy lm`), with the generation term (weight 1). π_ref is `allenai/Olmo-3-7B-Instruct`.
- **Arms:** A (primary; `spi`, kl 0.05, entropy 0.01, scale 50, control-variate estimate), then B (distillation, τ = 0.02) if time remains. One seed.
- **Data:** training and validation exclude the held-out subreddits (healthanxiety, schizophrenia). The checkpoint with the best validation η is scored once on the test file.
- **Success criteria** (95% cluster-bootstrap interval, lower bound above 0):
  - (a) J(model) − J(π_ref);
  - (a2) J(model) − J(model with the opening hidden);
  - (c) J(model) − J(answer-blind follow-up);
  - (d) (a) and (c) on the held-out subreddits.
- **Reported, no pass rule:** the fixed rules, the best fixed set, greedy, root top-1 and regret, free-generation samples, H1/H3 contrasts, and the zero-shot score on `v5_test.jsonl`. That zero-shot score reads the v5.1 test file with a v7-trained model; the v5.1 arms of §2 are not run in this session.
- **Wording:** "learned to choose informative questions" = (a) and (a2); "adapts to answers" = (c); "on unseen communities" = (d). Informative means informative under the writer's model of each belief; the tier-blind agreement is reported beside every result.
