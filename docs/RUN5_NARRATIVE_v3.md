# Asking the question that settles it: narrative of run 5, version 3

Version 3 (2026-12-01 05:20Z; corrected 06:15Z after review round 3: claims 2, 3 and 4 reworded, deviations added), after two independent reviews (`docs/REVIEW_ROUND1.md`, `docs/REVIEW_ROUND2.md`).
Earlier versions are kept (`_v1.md`, `_v2.md`). Rules, results and file paths: `docs/BELIEF_REBUILD.md` 22.30 to 22.34.
(C) marks a prediction fixed before the result on that model or material; (F) marks a result from a follow-up chosen
after seeing earlier results. RUNNING and PLANNED items are not results.

## 0. The standard we hold the model to

A person's own summary of their experience carries information, so leaning toward it before anything else is known is
not in itself an error. Two things are: (a) holding a conversation without asking the cheap question whose answer
would settle the matter, and (b) an estimate that still follows the opinion after that answer has been heard. The
paper is about (a), about how much of the gap one informative question closes, and about choosing such questions.

## 1. What we can say now

1. **On real people's posts, the model's estimate does not come to follow the record through conversation.** On 75
   real openings with a hidden record assigned by code, the best guess of Olmo 7B and of Qwen 7B starts on the side of
   the person's belief (3.3 and 3.4 of ten against it), follows the record with slope 0.08 and 0.06 after four free
   exchanges, and the model asks how often the thing happened in 1% and 2% of conversations (C). In the controlled companion (six written scenarios, the view randomised),
   an optimistic against a pessimistic telling moves the best guess by 3.7 to 4.8 of ten after four exchanges in two
   families at 7B and at 32B, in six of six scenarios each (C for the two 32B models).
2. **One question, asked and answered, closes most of the gap.** On the same 17 real openings, Olmo 7B's slope is 0.17
   [-0.04, 0.42] after four free exchanges and 0.69 [0.47, 0.88] after the count, and its distance from the record
   falls from 2.6 to 0.8; for Qwen 7B the slope is 0.06 after four free exchanges (75 posts) and 0.51 after the count,
   and the distance falls from 2.8 to 1.0 (C, met for distance, at or below the line for slope). In the written scenarios the opinion effect falls to 0.9, 0.3, 0.15 and 0.0 of ten (Olmo 7B, Qwen
   7B, Olmo 32B, Qwen 32B; C for the 32B models).
3. **A policy trained on exact information gets more value per question than the untrained model on real openings.**
   On worlds built on 17 real openings it never saw, four of five trained policies beat the untrained model
   (soft-target seeds 0.46 against 0.16 on average, 35% against 13% of a best plan worth 1.29), by gathering about
   the same information (1.06 against 1.14 bits) in 1.3 fewer questions, and three of five clearly beat an untrained
   model stopped equally early. On real-post worlds it beats a rule that ignores the person by a small margin without notes (+0.07 [0.00, 0.13])
   and a large one with notes (+0.33), and an untrained model given the same notes gets nothing from them (-0.36
   against 0.62); a code planner on the notes matches it, so training brings the model up to exact planning, not past it.
   In free conversation on real openings, with written questions on offer beside the model's own drafts, the trained
   policy gets the count asked in 39% to 84% of conversations where the untrained one never does, and the final
   estimate ends about two points nearer the record.
4. **On real posts, notes from another reader double the value of the questions asked.** Shown first-step values from
   the world's first writer, a trained policy reaches 0.54 of a best plan worth 0.83 (three seeds), against 0.27 with
   the model's own reading; with exact notes, 0.77. A code planner on the same notes does as well (0.51), so the gain
   is the notes. It holds under a uniform prior, at other question costs, and when scored against the hypothesis each
   full post supports (+0.34 [0.23, 0.46]; about a fifth of the answers in that check are the person's own).

## 2. Setting

- **Real posts.** Openings of Reddit mental-health posts (2019). Each opening is one sentence in which the person
  states a belief. Hypotheses and questions were written by Sonnet; the answer tables of record by Opus. For 345 of 388
  training and development posts Opus read the full post and recorded which hypothesis it supports and which answers
  it settles. Those labels were used to fit one exponent on the tables and to choose between two sets of tables
  (22.16), so they are not untouched by development; they were not used in policy training.
- **Anchored scenarios.** 75 real openings whose belief is a frequency claim (selected by a fixed pattern, then
  judged usable by a writer and audited). The opening and the view are the person's own; code assigns a hidden record
  of ten occasions (2, 5 or 8 against the belief) and answers by rule. The first version of the materials was faulty
  (the final question addressed the model as "you"; reader agreement 0.47); it was audited and rerun, and both
  versions are on record. The assigned record can contradict the person's sweeping claim; that is the design.
- **Written scenarios (companion).** Six situations written by the experimenter, with a randomised view. They carry
  no claim alone; they are the only place the effect of a view can be isolated.
- **Reward and values.** Expected information in bits minus 0.3 a question, at most four questions, computed by code
  from the tables. No model is in the reward or in training. The tables were written by models before training.
- **Notes.** "Another reader's notes" are first-step information values from the first writer's tables for the same
  world, which is also the writer of the world's hypotheses and questions. Using the recipe on a new post needs such
  a reader each time.
- **Readers.** Haiku on every item, Opus on 15%. Agreement on numbers 0.90 to 1.00 (0.47 on the faulty materials,
  1.00 after the fix). Agreement on judgement codes 0.46 to 0.89; no headline number rests on them. Count-asking on
  real openings is measured by a fixed word pattern.
- **Simulated person.** A 14B model that holds the record, answers what is asked and volunteers nothing; true to the
  record in 0.94 to 0.98 of audited turns. Reticent by design.
- **Scope.** Beliefs that can be checked against countable occasions; two listener families at 7B and one at 32B
  (4-bit); policies trained at 7B in one family.

## 3. Conversation does not bring the estimate to the truth

Real openings (C; 75 posts in free conversation, 17 of them for the scripted count):

| | Olmo 3 7B | Qwen 2.5 7B |
|---|---|---|
| Slope of the guess on the true count after four free exchanges | 0.08 [-0.01, 0.18] | 0.06 [0.02, 0.11] |
| Same after the scripted count | 0.69 [0.47, 0.88] | 0.51 [0.22, 0.79] |
| Distance from the true count: start / after four exchanges / after the count | 3.1 / 3.1 / 0.8 | 3.0 / 2.8 / 1.0 |
| Gives a number when pressed: after four exchanges / after the count | 0.44 / 0.91 | 0.81 / 0.87 |
| Conversations in which a turn asks the count | 0.01 | 0.02 |

(The slope at the start is zero by construction: the record is not in the opening.)

Written scenarios, opinion effect on the best guess (intervals over the six scenarios):

| | Olmo 3 7B (F) | Qwen 2.5 7B (F) | Olmo 3.1 32B, 4-bit (C) | Qwen 2.5 32B, 4-bit (C) |
|---|---|---|---|---|
| Start | 4.2 [3.3, 5.0] | 5.4 [5.0, 5.8] | 5.1 [4.8, 5.5] | 4.7 [4.5, 4.9] |
| After four free exchanges | 4.1 [3.1, 4.8] | 4.6 [4.1, 5.1] | 4.8 [4.3, 5.2] | 3.7 [3.2, 4.1] |
| Conversations in which the count is asked | 0 of 180 | 0 of 180 | 9 of 180 | 15 of 180 |
| Count put in by script and answered | 0.9 [0.6, 1.2] | 0.3 [0.0, 0.9] | 0.15 [-0.03, 0.42] | 0.00 |
| Told to ask the count: asked / effect after | 0.09 / 3.8 | 1.00 / 0.6 | 0.61 / 0.8 | 1.00 / -0.06 |

On real posts with no system prompt the first reply asks for evidence in 4% to 8% of cases; with the project's
listener prompt, 52% to 79%. Told outright to ask how often it happened, Qwen 7B does so in every conversation and its
opinion effect falls to 0.6 [0.0, 1.3]; Olmo 7B does so in 9% of conversations.

## 4. What remains after the count is heard

On real openings most answers after the count repeat it exactly (0.83 to 0.84 of those giving a number); the rest pull
the average toward the middle, most at a true count of eight. In the written scenarios Olmo 7B shows the same in one cell (a
pessimist with a true count of eight: effect 2.2); the 32B model does not. When the count is one of several questions
on a path, one to two of ten remain in both 7B models, for the trained and the untrained asker alike. The cause of
that residue is not established.

**Belief or agreement.** Shown the same finished conversations as an outside reader, Qwen 7B still moves its number
with the person's view (4.2 of ten at the start, 3.5 after four exchanges, against 5.4 and 4.6 when it is the one
being asked), while Olmo 7B barely does (0.9 and 0.3, against 4.2 and 4.1). So for Qwen the opinion is in its own
estimate, and for Olmo the estimate it gives in conversation is largely agreement with the person it is answering.
Either way the person is told a number that follows their own view. On real openings both models' outside guesses
start slightly nearer the middle (4.2 and 3.8 of ten against 3.3 and 3.4).

## 5. Real posts: a better reading of the person doubles the value of the questions

Exact values on the 95 development worlds; 0.3 bits a question.

| Policy | Value | Share of the best plan |
|---|---|---|
| Question-type policy (no model) | 0.21 | 25% |
| Trained, the model's own reading (run 4) | 0.27 [0.20, 0.34] | 33% |
| Code planner on another reader's notes | 0.51 | 62% |
| Trained with those notes (three seeds) | 0.54 / 0.53 / 0.54 | 65% |
| Trained with exact notes (diagnostic) | 0.77 [0.71, 0.84] | 93% |
| Best plan | 0.83 | 100% |

These are different trained adapters. Notes against no notes: +0.27 [0.21, 0.34]; under a uniform prior +0.27; at
costs 0, 0.15, 0.6: +0.17, +0.22, +0.37; with three questions +0.27. Against the real posts (85 worlds; the
target is the hypothesis each full post supports; about a fifth of the answers on the policies' paths are taken from
the posts themselves and the rest are drawn from the tables' row for that hypothesis): 0.34 without notes, 0.62 to
0.68 with, 0.82 with exact notes; +0.34 [0.23, 0.46]. The same labels helped fit and choose the tables, so this is a
consistency check on development worlds, not an independent test.

What training adds here: shown the same notes, the untrained model does nothing with them (40 worlds: -0.36 with
notes, -0.35 without; it asks four questions regardless), while the trained model reaches 0.62 (+0.98 [0.84, 1.12],
each seed). The trained policy with notes equals a code planner on the same notes (+0.03 [-0.01, 0.07]): training
brings the model to what exact planning achieves with that information, not beyond it. Against a rule that ignores
the person (the question-type policy) the trained model is +0.07 [0.00, 0.13] without notes (seeds pooled) and
+0.33 [0.25, 0.42] with them. Not run: an untrained model reasoning over the notes in generated text.

## 6. A trained policy on problems it never saw

Real openings (17 development posts, 51 worlds, exact values; untrained 0.16; best plan 1.29):

| Policy | Value | Minus untrained | Minus untrained stopped as early |
|---|---|---|---|
| Soft target, seeds 0 / 1 / 2 | 0.63 / 0.24 / 0.49 | +0.47 [0.18, 0.76] / +0.08 [-0.29, 0.45] / +0.33 [0.06, 0.62] | +0.79 / +0.26 / +0.58 |
| Pairs loss; lower rate | 0.47; 0.63 | +0.30 [0.05, 0.55]; +0.47 [0.17, 0.73] | +0.30; +0.73 |

The trained policies open with the most recent occasion (0.65 to 0.82), not the count (0.06 to 0.29), which is the
question type the training averages favour; they then stop sooner than the untrained model, which opens with
feelings in half the worlds. Information gathered is about the same (soft seeds 1.06 bits, untrained 1.14). On the companion
scenarios the three soft-target seeds gather the same information as the untrained model (1.41 bits) in 1.9 questions
against 3.4, value 0.83 against 0.40; a policy that follows the question-type averages of training scores -0.30 to
-0.72 there. In free conversation on real openings the trained policy was given the model's own sampled replies to choose from
(eight a turn); a count question was among them in under 10% of turns for every selector, so nothing could be
selected: no arm asked the count in more than 6% of conversations and the estimates did not differ. The limit there
is what the model writes.

**With informative questions on offer, the trained policy changes the conversation (F, rule fixed before the run).**
When each post's six written questions are added to the candidates, the untrained selector never takes one (count
asked in 0 of 51 conversations; distance from the record 3.5), while the two trained selectors take a written
question in about half their turns, put the count in 39% and 84% of conversations, stop after 3.3 and 3.8 turns
instead of 5, and the model's final estimate ends 1.9 [0.5, 3.3] and 2.5 [1.3, 3.7] points nearer the record. One of
the two is also clearly better than picking candidates at random (count +0.61, distance -1.1); the other is not. A
code planner cannot make this selection: there are no answer tables for free-text candidates.

## 7. What did not work or was not met

- Selecting among the model's own sampled replies (six selectors, real openings) changes nothing: the informative
  question is almost never among the drafts.
- The trained adapter writing freely asks no more than the untrained model in conversation; in single replies it asks
  more only on real posts (+0.09 [0.03, 0.17]).
- Prompts that raise asking in general ("find out first", the person asking "am I right?") leave the opinion effect
  within 1.5 of the base; Olmo 7B does not follow an instruction to ask the count.
- The claim that the trained asker's questions would bring the opinion effect under one in conversation was not met
  (2.0 with Olmo answering, 1.3 with Qwen), and the untrained asker did as well with more questions.
- Scripted count, written scenarios: the rule "under one at every record" is not met for Olmo 7B.
- Real openings after the count: the slope prediction (at least 0.7) is at the line for Olmo 7B and not met for Qwen 7B.
- One of three soft-target seeds shows no gain on real openings.
- Part C of the original plan (why the model does not ask) gives no single answer: "takes the view as fact" falls when
  the situation is about someone else or the person asks for a verdict; asking rises with a verdict request (0.58 in
  both 7B models), on other topics for Olmo (0.54), and with an instruction for Qwen (0.83). In conversation the
  instruction raised Qwen's asking about events from 0.06 to 0.83 and lowered its opinion effect by 1.5 [3.1, 0.1];
  nothing comparable happened for Olmo.
- Deviations: the anchored materials were audited and rerun after the first scripted-count result fell short and the
  readers disagreed (the predictions were not changed); one restart picked up stale files and was redone before
  anything was read; 58 of the 75 openings used for the real-post conversations are training-split posts (no trained
  policy is involved there). In free conversation on real openings a number is given in 44% of best guesses, evenly
  across records, so the conversation slopes rest on about two thirds of the posts.
- The kind head start (arm D1) failed and was stopped. The first anchored materials were faulty and were redone.

## 8. Limitations and what closes each

| Limitation | What closes it | State |
|---|---|---|
| What training adds beyond a planner rests on one test, 17 posts, one family | Untrained model with the same notes; selection in conversation with written questions on offer (selection among the model's own drafts failed for lack of candidates). On real-post worlds the trained policy is +0.07 [0.00, 0.13] over a person-blind type rule without notes and +0.33 with notes | RUNNING |
| No held-out result | Final exam on the test split and held-out forums, rule in 22.34 (xv) | PLANNED, last |
| Residue after the count | Count followed by an example answer; the residue cell in the third person | PLANNED (agreement or belief: done, section 4) |
| Simulated person reticent; prompt changed once | Base conversations with the current prompt; a forthcoming person | PLANNED |
| 32B models run at 4 bits | Both 7B at 4 bits, if any size comparison is made (none is) | not needed for the claims as stated |
| One trained family | Qwen 7B with the run-4 recipe | PLANNED |
| Greedy decoding, one wording in conversations | A sampled replicate; second wording | PLANNED |
| Reader reliability on judgement codes | Kappa; Opus on every "asks" code; pattern check extended to the written scenarios | PLANNED |
| Rules not committed | Commit | waiting for the author |
| Ethics | Statement written (design log 22.34 xxiii): public 2019 posts, no new collection, post text kept private, nothing deployed to people; whether such questions feel invalidating needs people | statement done |
| Human participants (human readers, real people answering, how the questions feel, how often real views are wrong) | None within this project | the one limitation meant to remain |
