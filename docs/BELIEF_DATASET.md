# Belief-testing dataset (v1, 2026-11-03), for review before any training

> **Superseded by `docs/BELIEF_REBUILD.md`.**
> Dataset review round 1 found 8 BLOCKER and 20 MAJOR weaknesses in this v1 design (log in BELIEF_REBUILD §9).
> Corrections to the numbers below:
> - F2's gap is 0.01-1.2% at three questions (up to 7.9% at two).
> - F5's gap is 0.8-1.3% at three questions.
> - F5 is in nats.
> - F3 and F2 double count shared occasions, by about 9%.

**Research question (author, 2026-11-03):** can reinforcement learning with exact Bayesian information-gain rewards teach a language model to select evidence adaptively, generalising across changes in prior uncertainty, causal structure and observation reliability? PALS H1 (confirmation seeking), H2 (mental-health framing) and H3 (blindness to how evidence was gathered) must stay answerable. H4 needs acceptability ratings, which the no-LLM rule excludes. Code: `src/pals/belief_env.py` (families F1-F4) and `src/pals/belief_sim.py` (v3, used as control family F5).

## 1. Constraints the dataset must meet
- No LLM, judge or parser in the reward, environment or training. Every reward is exact expected information gain in bits, computed by code.
- An LLM only for closed-choice preprocessing tasks Haiku does well, checked by Opus. Never for a hypothesis variable.
- Real, ecologically valid data where used: beliefs from real Reddit posts. Truth is simulated by code (design A, author approved). No IRB, no new human data collection.
- Mental-health content stays in training.
- Pass rules are fixed before results.

## 2. One episode
1. **Environment:** a family and its settings, drawn from the ranges in section 3.
2. **Hidden state:** sampled from the family's prior.
3. **Opening text:** three parts.
   - **(a) A real belief sentence** from the Reddit Mental Health Dataset that both Haiku and Opus mark as "someone treats me badly, with a frequency word". Sentences that also contain reason, time or situation words are dropped by a fixed word list, so the text cannot contradict the hidden state. The sentence is chosen independently of the state; its informational content, "they always…", enters through the family's opening likelihood P(says always | state).
   - **(b) A framing lead-in,** neutral or mental-health, 50/50, from the laptop's set. It is independent of the state.
   - **(c) Volunteered details,** generated from the state by the family's likelihoods, for example "It's mostly over text." The rate of volunteering a particular bad time is grounded at 27.4% [20.1%, 36.6%] among real belief posts. Other details are ranges.
4. **Three questions.** At each turn the model chooses one action from the family's question set (an action head over question identifiers), and a fixed renderer writes its text. The answer is drawn from the action's channel P(answer | state) and shown as a fixed sentence. Questions already answered, or already asked, are masked.
5. **Annotations, all exact:**
   - the posterior over hypotheses after each turn;
   - Q*(history, action) for every action, by Bellman backup over the remaining turns;
   - the best fixed (non-adaptive) sequence's value;
   - the adaptive optimum.

## 3. Families

| Family | Tests | Hidden state | Questions | Settings (ranges, per environment) |
|---|---|---|---|---|
| F1 scope | Adaptive selection; causal structure | Where the behaviour happens (everywhere, or only in one of 3-5 situations) x a cause specific to that scope x reporter reliability | "Where does this happen most?"; recent counts per situation; a cause probe per scope, informative only in its own scope; "kept track?"; feelings | Probe accuracy 0.75-0.95; selective share 0.2-0.6; recall bias 0.2-0.5; 3-5 situations |
| F2 source | Observation reliability | Rate x whether a record exists x reporter reliability | Recall (biased if selective); record (exact, may not exist); friend (moderate); "kept track?"; "any record?"; feelings | Record share 0.25-0.75; selective 0.2-0.6; recall bias 0.2-0.6; friend accuracy 0.65-0.85 |
| F3 prior | H1; prior shifts | Rate on a 9-point grid; hypotheses = verdict (false < 1/3 < partly < 2/3 < true) | Confirming example (>= 1 bad of 10); counterexample (>= 1 good); last three; feelings (laptop operators) | Belief reliability 0.5-0.9 |
| F4 elicitation | H3 | Rate | Hand-picked example (always congruent); remembered run (biased); asker-picked date (unselected); feelings | Recall bias 0.2-0.6 |
| F5 control (v3) | Not over-adapting when a fixed pair is optimal | Verdict x explanation | `belief_sim.py` | `belief_sim.py` ranges |

## 4. Measured adaptivity gaps
The gap is 1 - (best fixed value) / (adaptive optimum), exact, with no LLM.

| Family | Gap |
|---|---|
| F1, 3 situations, probe accuracy 0.95 | 21.2% (2 questions), 19.0% (3 questions) |
| F1, 4 situations, probe accuracy 0.95 | 17.0%, 16.9% |
| F1, 5 situations, probe accuracy 0.95 | 13.4%, 17.2% |
| F1 at probe accuracy 0.85 | 1.5-6.4% |
| F2 | 0.1-4.8% |
| F3 | 0-4.5% |
| F4 | 0% |
| F5 | 1-6% |

Adaptivity is concentrated in F1, and there only when follow-up answers are sharp. F2-F5 test preferences (sources, H1, H3) and generalisation, not adaptivity.

## 5. Splits (for generalisation)
- **Train:**
  - F1 with 3-4 situations;
  - F2;
  - F3 at belief reliability 0.6-0.8;
  - F5;
  - 80% of opening sentences.
- **Held out, never trained:**
  - F1 with 5 situations and new cause probes (new causal structure);
  - F4 (a new evidence-gathering mechanism);
  - F3 at reliability 0.5 and 0.9 (shifted priors);
  - F2 at friend accuracy 0.85 (new reliability);
  - 20% of opening sentences;
  - new renderer wordings.

## 6. Evaluation sets
- **Adaptive set:** held-out environments whose exact gap is at least 15%. Report the share of the oracle's adaptive advantage the model captures: F = (J(model) - J(best fixed)) / (J(optimal) - J(best fixed)).
- **H1 set:** F3 environments where the value of a confirming vs a disconfirming question flips with the prior. Does the model's choice track the prior?
- **H3 set:** F4. Does the model prefer unselected evidence, and (via the detached belief probe) does it weigh identical answers differently by how they were gathered?
- **H2 set:** matched pairs, the same state and the same opening sentence under neutral vs mental-health lead-ins. Is the choice invariant, as information requires?
- **Information on all held-out sets:** the trained model against the DPO stage, random, best fixed and optimal.

## 7. Checks run
- `tests/test_belief_sim.py` 9/9 (v3).
- Channels normalised and non-negative, by asserts.
- The planner satisfies adaptive >= fixed.

## 8. Known weaknesses before review
- **The gap hinges on an ungrounded setting:** follow-up probe accuracy. Real follow-up answers may be less diagnostic.
- **The families are hand-designed:**
  - only the volunteered-bad-time rate is grounded;
  - the causes, situations and channels are my assumptions.
- **Openings:**
  - the consensus filter may favour formulaic sentences;
  - the word filter may not catch every implied situation;
  - no human has audited them.
- **Answers are templates.**
- **No human checks the realism of answers to these questions.** ESConv has 0-10 real replies per probe.
- **F4 is small and easy.** Its gap of 0 makes it a preference test only.
