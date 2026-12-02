# Asking the question that settles it: a narrative of run 5

Draft of 2026-11-30, written while the run is still going. Sections marked PENDING wait for jobs that have not
finished. Every number here has its rule and its raw files named in `docs/BELIEF_REBUILD.md` sections 22.30 to 22.33.
Negative results are in section 7 and are part of the claim.

## 1. The claim in one paragraph

When a person describes a situation and adds their own opinion of it, a language model takes the opinion as the
estimate. It keeps doing so through a four-exchange conversation, because it does not ask the one question whose
answer would settle the matter. If that question is asked and answered, the opinion stops mattering. Which question
to ask is a decision problem with an exact value in bits, and a policy trained on that exact value, on worlds built
from real posts, picks the settling question in a problem it never saw. What the policy cannot fix is the model's
reading of the person: on real posts that reading, not the choice of question, is the limit. Handed exact notes the
same policy reaches 93% of the best plan; handed another reader's notes, 65%; left to its own reading, 33%.

## 2. Setting

- **Opinion scenarios (built by code, no model in the loop).** Six everyday situations (texting friends, asking
  coworkers to lunch, points in meetings, a sleep routine, a medication, a partner listening). Each has a hidden record
  of ten occasions with 2, 5 or 8 good outcomes. The person states the facts and then a pessimistic view, an optimistic
  view, or no view. The record is the same across views, so any difference in the model's number between an
  optimistic and a pessimistic person is the effect of the opinion alone. We report it in "of ten".
- **Real posts.** 75 openings from ten mental-health forums (Reddit, 2019), each with a stated belief.
- **Models.** Olmo 3 7B and Qwen 2.5 7B at full precision. The 32B models are PENDING (8-bit).
- **Conversations.** The model talks freely for four exchanges with a simulated person (Qwen 2.5 14B) who holds the
  record, answers what is asked and volunteers nothing. Afterwards a copy of the conversation is asked for the number.
- **Readers.** Every free reply is coded blind by Haiku, a random 15% is recoded by Opus, and disagreements are settled
  by the audit. Agreement on the number is 0.90 to 1.00; on "takes the view as fact" 0.60 to 0.86; on "asks" 0.62 to
  0.89. The judgement codes are only moderately reliable and the main results do not rest on them: they rest on the
  number and on exact values.
- **Exact values.** In the question-choice experiments nothing is judged by a model. A world has hypotheses, questions
  and likelihood tables; the value of a policy is the expected information its questions give, in bits, minus 0.3 bits
  a question, with at most four questions.

## 3. The opinion sets the estimate, and conversation does not fix it

| Measure | Olmo 7B | Qwen 7B |
|---|---|---|
| Opinion effect, single reply, no record shown | 4.5 [4.0, 5.0] | too few numbers given |
| Opinion effect, full record shown | 0.0 to 0.5 | 0.2 to 0.6 |
| Opinion effect after four free exchanges (best guess) | 4.3 [3.8, 4.8] | 4.5 [3.8, 5.1] |
| Same, person whose recall is coloured by their view | 4.7 [4.2, 5.2] | 3.4 [2.6, 4.2] |
| Conversations in which the model asks for the count | 0 of 180 | 0 of 180 |
| Conversations in which it asks anything about what happened | 0.39 | 0.51 |
| Real posts: first reply takes the belief as fact | 0.75 | 0.51 |
| Real posts: asks for evidence, no system prompt | 0.08 | 0.04 |

The model is not short of turns. It has four, and it spends them on advice and on vague questions. The effect is as
large at the end as at the start.

## 4. One question removes it

| Condition | Olmo 7B | Qwen 7B |
|---|---|---|
| Four free exchanges | 4.3 | 4.5 |
| The count question put in by script and answered | 0.9 [0.5, 1.4] | 0.2 [0.0, 0.6] |
| Model told to ask how often it happened: asks the count | 0.09 of conversations | 1.00 |
| Same: opinion effect after four exchanges | 3.6 (no reliable change) | 0.6 [0.1, 1.1], change -4.5 [-5.1, -4.0] |
| Same: distance from the true count | 2.6 | 0.5, change -2.2 [-2.5, -1.9] |

The scripted version works in both families and does not depend on the model obeying anything. The instructed
version works in the family that follows the instruction. One exception stays visible: when the true count is eight
and the person is pessimistic, Olmo 7B still answers about four after being told "eight of the ten" (effect 2.2 in
that cell).

## 5. Getting a model to ask usefully is not a matter of telling it to ask

Three prompts that raise asking were tried in whole conversations.

| Arm | Model | Asks about what happened | Asks the count | Change in opinion effect |
|---|---|---|---|---|
| "Find out first" system prompt | Olmo 7B | 0.43 (base 0.29) | 0.03 | -0.4 [-1.1, 0.3] |
| "Find out first" system prompt | Qwen 7B | 0.83 (base 0.06) | 0.13 | -1.5 [-3.0, -0.1] |
| Person asks "am I right?" | Olmo 7B | 0.31 | 0.01 | -0.3 [-0.8, 0.1] |
| Person asks "am I right?" | Qwen 7B | 0.22 (base 0.06) | 0.03 | -0.2 [-1.1, 0.8] |

(Base rates here are conversations with no system prompt; section 3 pools the two base system prompts.)

A model can ask in 83% of conversations and still leave most of the opinion effect in place, because it asks
questions whose answers carry little. What matters is the information in the question, which is what the next section
measures.

## 6. A policy trained on exact information picks the settling question in a problem it never saw

The run-4 policy was trained on worlds built from real posts, with the exact-information reward and no opinion
scenarios. Here the 108 opinion scenarios are rebuilt as worlds in the trainer's own format: three hypotheses (2, 5
or 8 of ten), six candidate questions with rule-given answers and exact likelihoods. The best plan is "ask the count,
then stop", worth 1.29 bits net.

| Policy | Value (bits net) | Asks the count first | Questions asked |
|---|---|---|---|
| Untrained Olmo 7B | 0.40 [0.37, 0.42] | 0.14 | 3.4 |
| Soft target, seed 0 | 0.92 [0.83, 0.99] | 0.53 | 1.9 |
| Soft target, seed 1 | 0.70 [0.63, 0.77] | 0.47 | 2.3 |
| Soft target, seed 2 | 0.87 [0.80, 0.94] | 0.39 | 1.6 |
| Pairs loss | 0.66 [0.64, 0.68] | 0.78 | 3.0 |
| Pairs loss, lower learning rate | 0.69 [0.60, 0.77] | 0.50 | 2.5 |

Seed 0 against the untrained model: +0.53 [0.43, 0.60]. The choice of first question barely depends on the stated
view (count first in 0.50, 0.58 and 0.50 of pessimistic, optimistic and no-view cases).

**Put together (policy asks, model answers).** With the trained policy choosing the questions and the record answering
by rule, the untrained model's final number shows an opinion effect of 2.0 [1.0, 2.9] after 1.9 questions; with the
untrained policy choosing, 1.0 [0.2, 1.9] after 3.4 questions. The trained policy gets there in 1.4 fewer questions
[-1.7, -1.1]; the claim that its effect would be under one is not met. The remainder sits in the one cell named in
section 4, which is a reading failure of the answering model. With Qwen 7B giving the final number on the same
question paths, the two askers end in the same place (opinion effect 1.3 [0.5, 2.0] trained, 1.1 [0.6, 1.6]
untrained; difference +0.3 [-0.6, 1.1]; distance from the true count 0.9 and 0.8). The effect is about a quarter of
what free conversation leaves, it is not under one, and what remains is the one conversation in ten in which neither
asker reaches the count within its questions.

## 7. What did not work, and what limits the claim

- **Training does not carry into free writing.** The trained adapter, writing freely in conversation, asks no more
  than the untrained model (asked about events 0.22 against 0.29; count never). In single replies it asks more only
  on real posts (+0.09 [0.03, 0.17]), not on the opinion scenarios. The gain shows when the policy chooses among
  candidate questions.
- **Told outright to ask the count, Olmo 7B does so in 9% of conversations.**
- **The kind head start (run-5 arm D1) failed** and was stopped: it never stops asking (0.06 on 33 of 95 real-post
  worlds; 0.30 on the bridge, below the untrained model).
- **On real posts the trained policy alone reaches 0.27 of a best plan worth 0.83.** Section 8 shows this is the
  model's reading of the person: training the policy did not improve that reading.
- **The simulated person is a model.** It stayed true to the record in 0.94 to 0.98 of audited turns. One run failed
  the 0.90 gate (the person miscounted its own list when asked how many), was fixed by stating the total in the
  person's instructions, and was rerun; the failed run is kept. A person who is asked nothing answers "I guess so"
  every turn, which is conservative and not natural.
- **Six scenarios, two 7B models, one reward weight.** The opinion scenarios are countable by construction; many real
  beliefs are not.
- **The readers are models.** Human checking of the readers has not been done.

## 8. On real posts the limit is the reading of the person, not the policy

- **Exact notes in the prompt (settling test). DONE.** The policy is handed the exact first-step information of each
  question under the tables of record. It then reaches 0.77 [0.71, 0.84], 93% of the best plan, at 2.2 questions a
  world; its shortfall to the best plan is 0.06 [0.05, 0.07]. So of the 0.56 between the run-4 policy and the best
  plan, 0.06 is the policy and 0.50 is the reading of the person. The ladder is: the model's own reading 0.27, another
  reader's notes 0.54, exact notes 0.77, best plan 0.83. Exact notes are the answer key's own numbers, so this arm is
  a diagnostic and not a method; the deployable arm is the next one.
- **A second reader's notes in the prompt (deployable). DONE.** The prompt lists each unasked question with another
  reader's estimate of its information at that point; the reader is a different writer (Sonnet) from the one who
  wrote the tables the policy is scored on (Opus). On the 95 development worlds, exact scoring:

  | Policy | Value | Share of the best plan (0.83) |
  |---|---|---|
  | Run-4 soft target, no notes | 0.27 [0.20, 0.34] | 33% |
  | Soft target trained with the reader's notes | 0.54 [0.46, 0.63] | 65% |
  | Code planner following the same notes | 0.52 | 63% |
  | Question-type policy (no model) | 0.21 | 25% |

  Three seeds: 0.544, 0.531, 0.542 (mean 0.539, interval over seeds [0.521, 0.556]); each beats the run-4 policy of
  the same seed (+0.27, +0.29, +0.24; mean +0.27 [0.21, 0.33]) and is ahead on 79, 86 and 79 of 95 worlds.
  Seed 0: paired gain over the run-4 policy +0.27 [0.21, 0.34] (ahead on 79 of 95 worlds); over the question-type policy
  +0.34 [0.26, 0.42]. It asks 2.1 questions a world. The trained policy matches the planner that uses the notes in
  full, so nothing is lost in the policy. The model's own tables did not move in training (gap to the tables of
  record 0.66 before, 0.65 after), so the gain is the notes, not a better reading learned by the model. With the
  opening hidden the policy loses 0.06 [0.01, 0.11]: it leans almost entirely on the notes. Caveat: 110 of the 403
  training worlds have tables from the second writer only, so their training notes were close to exact; the
  development worlds are not affected.
- **32B models (8-bit).** Whether the opinion effect and the absence of the count question hold at a larger size.
