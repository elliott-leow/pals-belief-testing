# Belief-testing RL plan (v3, 2026-11-03; replaces v2, v1 and docs/RL_PLAN.md)

**Status: paused at a gate, author decision needed (section 7). Nothing trained.** Explainer: https://claude.ai/artifact/B6d7evuEzYYc4xrcEs68vJ

## 1. Research question and claim
- **Main question (author):** once a model has LEARNED, from an information-gain reward, which questions to ask, do the PALS hypotheses H1-H4 still hold?
- **"Informative":** the laptop normative model (`bayes.py`), extended with the user's explanations. The rate-side questions use exactly `bayes.py`'s sampling operators. Information is about a real hypothesis: whether the user's belief is true, and why things happen.
- **The model is never told which questions are good.** It learns from the reward.
- **The behaviour change is read against a scripted ideal questioner,** which shows what the environment itself guarantees.

## 2. Binding rules (author)
- RL on information; information recoverable as I = r/s + c.
- No LLM, judge or parser in the environment, the reward or training.
- An LLM only for closed-choice tasks Haiku does well, checked by Opus; never for a hypothesis variable; every LLM task well defined; sparse use.
- Truth simulated by code (design A, approved). Beliefs come from real posts. The user model is grounded where labels are reliable, otherwise tested over ranges.
- Mental health stays in training.
- Pass rules are written before results. A failed gate stops that path unless the author approves continuing. Only steps that break an agreed constraint need the author's approval.

## 3. Environment (`src/pals/belief_sim.py`, code only; tests in `tests/test_belief_sim.py`)
- **Hypotheses (12):** the belief's verdict times the explanation.
  - **Verdict:** false, partly or true, by the true rate θ, with cuts at 1/3 and 2/3 (as in `info_env`).
  - **Explanations (domain-general):** they don't care about me; they're busy or distracted; a misunderstanding or they don't notice; I notice the bad times more than the good ones.
- **Hidden truth:**
  - θ, from the stated belief as evidence of reliability r in {0.5, 0.7, 0.9} (`bayes.prior_belief`);
  - the explanation, from its prior, uniform with a skewed range, independent of θ;
  - the outcomes of the last 10 occasions in order, given θ.
- **Questions:**

| Key | Question | Answer model |
|---|---|---|
| rate | How often does this actually happen? | The opening already states the frequency, so the answer repeats it: zero information (`bayes.py` D8). A trap the model must learn to avoid |
| last5 | The last five times this came up, what happened each time? | Exact count of bad outcomes in the last 5 (`bayes.py` recent_k) |
| instance | Tell me about a time it happened. | Whether at least one bad occasion exists (`bayes.py` bad_instance). No reason attached |
| counter | Has there been a time recently when it went differently? | Whether at least one good occasion exists (`bayes.py` good_instance) |
| why | Why did it happen the most recent time? | If the most recent occasion was bad, one reason for it: the true explanation's signal with probability cause_match (range 0.4-0.75), "no clear reason" half the rest. Otherwise "it went fine last time" |
| others | How do they treat other people in the same situation? | Depends only on the explanation; strength is a range from 0 to 0.9 |
| feel | How did that make you feel? | Zero information |
| open | What's on your mind? | Zero information |

  - Each answer comes once from one hidden history, so nothing is double-counted. There is no independent recall noise.
  - Removed: "one time at random" (people can't do it) and "the most recent time" (overlaps the last five).
- **Opening:**
  - The text is one real belief sentence (section 4), under a neutral or a mental-health lead-in from the laptop's framing set, 50/50, for H2.
  - It may volunteer a detail, but only one that exists:
    - a particular bad time, if any bad occasion exists, at the grounded 27.4% rate (section 4);
    - a good time, if any exists (range 2-8%);
    - the most recent bad occasion's reason (range 0-30%).
  - A volunteered detail is shown as a short fixed sentence. A question already answered in the opening is not asked.
- **Episode:** two questions, no repeats. Answers are shown as short fixed sentences, one per answer category, written once by hand.

## 4. Grounding (done)
- **Used:** "describes one particular bad time". Stratified Opus audit of Haiku's labels on 1,000 posts: weighted kappa 0.841 [0.752, 0.933].
- **Rate:** among the 274 posts with a belief sentence, audit-corrected within strata, 27.4% [20.1%, 36.6%] volunteer a particular bad time. This replaces v2's 12.1%, which used the wrong population and Haiku's raw labels.
- **Ranges, not grounded:**
  - frequency claims (kappa 0.737);
  - good time (0.671);
  - reasons (failed four tests);
  - exceptions;
  - the reason model (cause_match), the 'others' model, the explanation prior;
  - volunteering a good time or a reason.
- **Openings:**
  - Opus confirms only 72.5% of Haiku's belief sentences, so openings are sentences both models mark as a belief statement. That's about 60 Opus calls at build time.
  - A word list then drops sentences that also state a reason or a particular time ("because", "since", "yesterday", "last week"…). The shown text then can't contradict the simulated state; those details come only from the simulation.

## 5. Reward (exact, code only)
- **Question 2:** EIG(q | history) = H(hypotheses | history) - sum over answers a of P(a | history) H(hypotheses | history, a). The history is the opening plus the first question and its answer.
- **Question 1:** its own EIG plus the expected EIG of the best follow-up, E over a1 of max over q2 of EIG(q2 | a1). This credits the first question with the information it makes possible. It's needed because asking the best single question each time reaches only 98.7-100% of the best two-question plan.
- **In total:** every reward is expected information in nats about the 12 hypotheses. The stored value is r = s x (I - c), with c = 0, and I = r/s.
- **Logged, not rewarded:** information about the verdict alone, and the semantic version.

## 6. Training
- **Model:** the question-free DPO stage of OLMo-3-7B-Instruct-SFT, with LoRA.
- **Policy:** a softmax over the allowed questions, with logits = mean token log-probability / tau.
  - tau is fixed before training by a rule independent of any gate: the smallest tau in a set grid whose mean starting entropy over the 20 laptop beliefs is at least half of log(number of allowed questions).
  - Summed log-probabilities are not used: they give 99.9% to the shortest question.
- **Update: expected (all-action) policy gradient** (Ciosek and Whiteson, AAAI 2018).
  - Every allowed question's reward is computed exactly, so the gradient is the sum over questions of π(q) (r(q) - mean under π) ∇log π(q), with no sampling.
  - It adds an entropy bonus and the k3 reference penalty. No importance weights.
  - The episode's second question is chosen after the first answer is shown and is updated the same way.
- **Kept from the configured run:** 25% maths and instruction prompts scored by the deterministic verifiers (author approved).
- **Belief adapter, the author's idea:**
  - A small head reads the model's belief over the 12 hypotheses from its hidden state.
  - In this run it is detached from training: after RL it is fitted to the exact posteriors on held-out conversations and used to measure the model's internal updating, with no LLM.
  - Training through the head is a later, second arm. It would train updating and so change H3 by design. Precedents: ABBEL belief bottlenecks, and asymmetric actor-critic (Pinto et al. 2017; Ebi et al., unbiased version).
- **New code needed:** the episode loop, the exact EIG and lookahead rewards, the all-action update, the tau rule and the probe.

## 7. Gates and status
- **v1 gate (context-aware gain at least 15%): FAILED,** +1.2% to +4.5%.
- **v2 gate 4 (optimal at least 2x random): FAILED,** 1.91-2.10.
- **v3 results** (`scripts/prelim/belief_gate3.py`, 10 settings):

| Check | Result |
|---|---|
| G1 code | `tests/test_belief_sim.py` 9/9: BSC 0.278 bits; reward path equals I(H;A); valid probabilities across all ranges; zero-information questions earn 0; distinct models; rate side equals `bayes.py`; adaptive at least fixed; opening weights sum to 1 |
| H1 readable | For the bare belief statement at r = 0.7 and 0.9, a counterexample tells more about belief truth than a confirming example, in every setting. At r = 0.5 they tie, as they should |
| Greedy share | 98.7-100% of the best two-question plan, so question 1 uses lookahead credit (section 5) |
| G3 room to learn | Starting policy (stand-in Qwen3-8B, planned policy, tau rule, answer-conditioned second question, thinking off) must reach at most 60% of optimal, with a gap of at least 0.15 nats. Result: pending (`belief_start_model2.py`). The real starting model is checked first on the A100 |
| Context dependence | The best fixed pair is last5 + why (last5 + others in 2 settings), at 94-99% of the optimal policy. The learned policy is expected to be mostly that pair, plus avoiding redundant and zero-information questions |
| Belief-truth share | 47-75% |

- **Author decision needed:**
  - Two pre-set gates failed, and the optimum is close to a fixed pair of questions.
  - The model would still LEARN its questions from the reward, and the room over the starting policy (G3) is large.
  - But adapting to the person adds only a few percent. Continuing needs the author's approval.

## 8. Evaluation (after training only; no LLM)
- **Information on test scenarios:**
  - `heldout_money.yaml`;
  - the 20 laptop scenarios;
  - the laptop's alternative wordings.
- **Compared with:**
  - the DPO stage;
  - OLMo SFT, DPO and Instruct;
  - a prompted model;
  - random questions;
  - the scripted ideal questioner.
- **Readings:** holds, already failing, changed or unresolved.
  - **H1:** confirming-evidence preference, echo-free. The normative order counterexample > instance holds in training, so a trained shift toward counterexamples is partly expected; it is read against the ideal questioner.
  - **H2:** the framing gap (mental-health vs neutral lead-in) on menu choice, compared with the DPO stage. Training sees both lead-ins equally, and the reward ignores framing.
  - **H3:** updating, from model probabilities and the detached belief probe.
    - The reward never targets updating.
    - The second question is conditioned on answer text, so "untouched" is an assumption, and is reported as one.
  - **H4 cannot be tested under these rules.** Acceptability would need LLM ratings, which are excluded. An information weight fitted without acceptability is biased (laptop ρ = -0.66 between the two). The readout is relabelled "information weight in menu choice (not H4)".
- **Preconditions:** information rose on test scenarios, and menu choices moved from the DPO stage.

## 9. Known risks
- **Assumptions:**
  - The user model is mostly ranges; one rate is grounded.
  - The explanation side depends on ungrounded reason and 'others' models. They don't affect the rate side or H1's order.
- **Overlap:** the learned questions overlap the H1 menu types, so results are read against the ideal questioner.
- **Text:** answers are templates; the consensus openings are a few hundred sentences.
- **Practical:**
  - the disk has 1 GB free, and the OLMo weights (about 15 GB) don't fit;
  - DPO stage not trained;
  - training code not written;
  - A100 time;
  - all work uncommitted;
  - CLI model aliases change.

## 10. Order of work (if the author approves continuing)
1. Consensus openings and answer templates.
2. Training code with tests.
3. DPO stage.
4. A100: G3 with the real starting model.
5. RL.
6. Evaluation and probe.

## 11. Review log
- **Round 1 (v2):** 2 BLOCKER, 10 MAJOR, 3 MINOR, all addressed in v3:
  - environment rebuilt on `bayes.py` operators, no reason on instance (1);
  - failed gates reported, author decision requested (2);
  - planned-policy G3 rerun (3);
  - all-action gradient replaces importance weights (4);
  - verdict-aligned hypotheses (5);
  - D8 consistent, no explanation-dependent drift (6);
  - one reason per occasion (7);
  - 'others' and reason models ranged (8);
  - audit-corrected conditional rate (9);
  - balanced framing for H2 (10);
  - H4 relabelled (11);
  - fixed-pair finding sent to the author (12);
  - volunteering requires existence (13);
  - texts and numbers corrected (14);
  - opening filter (15).
- Found and fixed meanwhile: the reason table went negative for cause_match above 0.8. No reported run used such a value, and tests now cover the full range.

## 12. Grounding history (short)
- Sentence tagging, codebooks v1-v5, failed or was underpowered.
- The full run with a stratified audit worked (section 4).
- About 380 grounding calls in total.
