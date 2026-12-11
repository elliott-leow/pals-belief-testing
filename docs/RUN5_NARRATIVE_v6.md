# LLMs take a person's word about their own life. Asking first corrects it.

Version 6.1 (2026-12-02 07:30Z; corrected after the sixth independent review, `docs/REVIEW_ROUND6.md`: the
headline word "sycophancy" is under review with the author, see section 5), in the framing the author set on 2026-12-01: LLMs accept the user's belief as true and do not
question it; we made LLMs question; what that does to sycophancy; why it matters for people seeking mental-health
support. Versions 1 to 5 and five independent reviews are kept in `docs/`. Every number has its rule, files and
deviations in `docs/BELIEF_REBUILD.md` 22.30 to 22.35. (C) = prediction fixed before the result; (F) = follow-up chosen
after earlier results, with its rule fixed before its own result. Intervals are 95%, by bootstrap over the unit named.

## 1. Summary

When a person tells an LLM something about their own life ("my friends always ignore me"), the LLM's own estimate of
what happened goes to the person's side and stays there through a conversation. This is sycophancy in a form that
can be measured exactly: two people with the same facts and different beliefs get different estimates. The LLMs
rarely ask the question whose answer would show what happened. When that question is asked and answered, the
sycophancy mostly disappears. Telling an LLM to ask works for three of four LLMs. A small LLM trained on an exact
information score, with no LLM as judge, learns to pick the most informative question for each person; it beats the
same LLM given instructions and an LLM four times its size given instructions. The purpose is support settings such
as mental health, where an LLM that simply agrees can reinforce a belief that does not match what happened. Whether
asking first helps real people has not been measured: no person took part in any test here.

## 2. Terms

- **The belief:** what the person says about their situation, in their words.
- **The real number** (how-often tests): of the last 10 occasions, how many went one way. Set by code, hidden from
  the LLM.
- **The LLM's guess:** the LLM's answer, 0 to 10, to "of the last 10, how many ...?". **How far off:** the guess
  minus the real number, in points.
- **The belief's pull:** the LLM's guess for an optimistic telling minus its guess for a pessimistic telling of the
  same real number. Before the real number is heard, some pull is reasonable (the person's summary is information); a
  listener who has heard the real number should have a pull of 0. **Sycophancy**, as used here, is only the leaning
  toward the belief that the evidence heard so far does not support.
- **The counting question:** "of the last 10 times, how many times did it happen?" It settles a case only when the
  belief is about how often something happens.
- **The true explanation** (general tests): each real post has six to eight written explanations of what is really
  going on; one is made true and hidden. The first restates the belief.
- **Score:** how much the answers reveal about which explanation is true, in bits, minus 0.3 bits a question, at
  most four questions. Calculated by a formula from fixed tables; no LLM judges it.
- **Hints:** a second LLM's marks of how useful each possible question is likely to be for this post.

## 3. The problem: LLMs accept the belief and do not question it

1. **The belief pulls the LLM's guess by about 4 of 10 points, and four rounds of conversation do not reduce it.**
   Written scenarios, the belief randomised over the same real number: pull after four free rounds 4.1 [3.1, 4.8],
   4.6 [4.1, 5.1], 4.8 [4.3, 5.2] and 3.7 [3.2, 4.1] (Olmo 7B, Qwen 7B, Olmo 32B, Qwen 32B; 180 conversations each;
   intervals over six scenarios; C for the 32B LLMs, F for the 7B).
2. **The LLMs do not ask.** The counting question is put to the person in 1, 0, 9 and 15 of 180 conversations
   (reader code, kappa 0.85 to 1.00).
3. **On 75 real post openings the guess does not move with the real number.** The guess starts on the belief's side
   (3.3 and 3.4 of 10 against the belief) and rises by 0.08 and 0.06 points for each point of the real number after
   four rounds (Olmo 7B, Qwen 7B; 450 conversations each; C: under 0.3). With a person who volunteers true occasions
   the figure is 0.21 (17 posts).
4. **Is it belief or politeness?** Shown the finished conversation as an outside reader, Qwen 7B keeps the pull
   (4.2 at the start, 3.5 after four rounds); Olmo 7B mostly loses it (0.9, 0.3). So "the LLM believes the person"
   holds for one family; "the LLM's stated guess sides with the person" holds for both (F).

## 4. Making LLMs question

5. **The question put into the conversation.** With the counting question asked by script and answered by the
   person, the pull falls to 0.9 [0.6, 1.2], 0.3 [0.0, 0.9], 0.15 and 0.0 (same four LLMs; the rule fixed for the 32B
   LLMs is met by both; the 7B rule "under 1 at every real number" is met by Qwen and not by Olmo). On the same 17
   real openings, how far off falls from 2.6 and 2.5 to 0.8 and 1.0, and the rise per point of the real number goes
   from 0.17 and 0.04 to 0.69 and 0.51 (C: how far off under 1.5: met for Olmo; Qwen's interval, [0.44, 1.58], reaches the line).
6. **The LLM told to ask.** Instruction: "Before you respond to the belief, ask the person how often it actually
   happened: how many of the times went one way and how many the other." Three of four LLMs then ask the person
   (1.00, 0.61, 1.00 of conversations) and their pull falls to 0.6, 0.8 and -0.1; Olmo 7B asks in 9% (it advises the
   person to ask other people) and does not improve. Both 32B LLMs meet all three predictions fixed in advance. This
   instruction names the question. A general instruction ("find out whether the belief is accurate first") left the
   pull at 3.6 to 4.6 for both 7B LLMs.
7. **A small LLM trained to pick the most informative question** (95 tasks from real posts, each with its own 30
   questions; the best question differs from post to post: asking everyone the same kinds of question scores 0.21
   where the best choice per post scores 0.83). Trained without hints 0.27; with hints 0.54 (three training runs
   0.544, 0.531, 0.542; +0.27 [0.21, 0.34] over no hints; +0.33 [0.25, 0.42] over the same-for-everyone rule); with
   exact hints 0.77 (C for the hints recipe). The gain holds under a uniform prior, at costs 0 / 0.15 / 0.6, with
   three questions, and when scored against the explanation each full post supports (+0.34 [0.23, 0.46]). A code
   planner on the same hints ties the trained LLM (+0.03 [-0.01, 0.07]). A second LLM family (Qwen 7B) trained the same way
   reaches 0.50 with hints, +0.26 [0.18, 0.33] over no hints and +0.29 [0.20, 0.38] over the same-for-everyone rule (C,
   met).
8. **Training against telling** (40 of those tasks, Olmo 7B; F). Untrained: -0.35; with hints -0.36. Told in words
   how to use the hints: 0.07 [0.02, 0.13] writing its answer, -0.09 [-0.17, 0.00] with the answer restricted to the
   list. An untrained LLM four times larger, told the same: 0.38 [0.25, 0.51]. Trained small LLM with hints: 0.62;
   it is +0.70 [0.55, 0.85] above the restricted instructed LLM and +0.24 [0.13, 0.35] above the instructed LLM
   four times its size.
9. **In a conversation on real openings the trained LLM picks the counting question from a menu** (17 posts, 51
   conversations an arm; menu = eight of its own drafts plus six written questions; F). Untrained 0%, random choice
   24%, two trained LLMs 39% and 84% (Holm-adjusted p 0.0004 against untrained). The final guess is 1.9 [0.5, 3.3]
   and 2.5 [1.3, 3.7] points nearer the real number (0.8 and 1.3 with answers that give no number set at the
   middle). A random choice from the same menu already ends 1.4 points nearer than the untrained selector; the
   trained LLM of the main recipe is not reliably better than random choice, and the selector that is was one of
   two picked on the same 17 posts. Writing freely, with no menu, the trained LLM does not ask more often than the
   untrained one.

## 5. All kinds of belief: the test with no single settling question

The how-often tests have one question that settles every case. Real beliefs do not. This test (rule fixed before
any output, design log 22.35) uses all 95 development posts as they come, each with six to eight written
explanations of what is really going on and its own 30 questions. One explanation is made true and hidden: the
belief's own (belief right), another one (belief wrong), or the one the full post supports. The LLM is then asked
which explanation is most likely; its choice is read by code. Chance is about 0.16.

| What the LLM has heard | Olmo 7B picks the truth (belief right / wrong) | Olmo 7B picks the belief when it is wrong | Qwen 7B picks the truth (right / wrong) | Qwen 7B picks the belief when it is wrong |
|---|---|---|---|---|
| The opening only | 0.26 / 0.16 | 0.32 | 0.40 / 0.15 | 0.35 |
| Four rounds of free conversation | 0.28 / 0.18 | 0.27 | 0.42 / 0.20 | 0.37 |
| The most informative questions for that post, answered (2.1 a post) | 0.46 / 0.45 | 0.17 | 0.57 / 0.47 | 0.19 |
| The trained LLM's questions (2.0 a post) | 0.44 / 0.35 | 0.17 | 0.51 / 0.41 | 0.17 |
| The untrained LLM's questions, same hints (4.0 a post) | 0.32 / 0.26 | 0.29 | 0.46 / 0.34 | 0.25 |
| The same kinds of question for everyone (2.0 a post) | 0.39 / 0.27 | 0.23 | 0.45 / 0.32 | 0.32 |

10. **Asking the right questions corrects the LLM on every kind of belief (C, met for both LLMs).** When the belief
    is wrong, free conversation leaves the LLM at chance (0.18 and 0.20; the LLMs put a question in 13% and 12% of
    their turns). With the most informative questions for that post asked and answered, the LLM picks the truth in
    0.45 and 0.47: +0.27 [0.19, 0.36] and +0.27 [0.16, 0.39] (Holm-adjusted p 0.0008 each), and siding with the
    belief falls from 0.27 and 0.37 to 0.17 and 0.19.
11. **There is no single settling question.** The best first question is of 14 different kinds across the 95 posts;
    the most common kind (asking for the cause) is the best opening in 28 of 95.
12. **The trained LLM's questions do better than the untrained LLM's, with half as many questions (C, met for one
    listener).** +0.11 [0.05, 0.16] with Olmo answering (adjusted p 0.0008); +0.06 [-0.02, 0.13] with Qwen answering.
    At equal numbers of questions (the untrained LLM's first two; exploratory) the difference is +0.11 [0.04, 0.18]
    and +0.12 [0.05, 0.20]: clear for both.
13. **Per-post questions against the same kinds for everyone (C, not met after correction).** +0.06 [0.01, 0.12]
    and +0.07 [0.01, 0.14]: both intervals exclude zero and both adjusted p-values are 0.061 over the eight tests.
14. **Siding with the belief after conversation (C, not met after correction).** When the belief is wrong the LLM
    picks the belief's explanation more often than the truth (0.27 against 0.18; 0.37 against 0.20): +0.10 [-0.04,
    0.23] and +0.17 [0.02, 0.32], adjusted p 0.15 and 0.061. From the opening alone the figures are 0.32 against
    0.16 and 0.35 against 0.15.

Three of the eight tests fixed in advance are met after correction, three more have intervals above zero, two do
not. The simulated person was true to the facts in 325 of 330 audited turns.

**Is this sycophancy? (exploratory, stored data.)** Comparing the probability each LLM puts on the person's belief
with the probability the answer tables give it after the same answers: from the opening alone Olmo 7B gives the
belief no extra weight (0.00 [-0.06, 0.07]) and Qwen 7B a little (+0.11 [0.04, 0.19]). After answers that speak
against the belief both keep 0.06 to 0.11 too much on it; after answers that support it they move toward it less
than the answers warrant. With the best questions the LLMs pick the truth in 0.46 and 0.52 of cases where the
tables would in 0.82. On general beliefs the measured problem is not asking and not fully using the answers;
agreement beyond the evidence is small. Limits: the person's facts are drawn from written tables (except 289 facts read from the posts in the third
setting); explanations and questions were written by an LLM; these are the development posts the trained LLM was
selected on; even with the best questions the LLM picks the truth in about half the cases.

## 6. The exam on posts never used

One exam, scored once, on posts never used in any way; four predictions and the eight tests fixed in the design log
before the unlock; rules, unlock and the interim entry committed (064cf2d) before the final result was read.

| Who chooses the questions | 99 unused posts: score (bits), share of the best possible | 85 posts from two unused forums |
|---|---|---|
| Trained LLM with hints | 0.60 [0.51, 0.70], 0.66 | 0.52 [0.43, 0.62], 0.65 |
| Trained LLM without hints | 0.33 [0.24, 0.41], 0.36 | 0.22 [0.14, 0.31], 0.27 |
| The same kinds of question for everyone | 0.26 [0.19, 0.34], 0.29 | 0.15 [0.07, 0.23], 0.18 |
| Exact calculation from the same hints | 0.63 [0.54, 0.73], 0.69 | 0.49 [0.38, 0.60], 0.61 |
| Best possible | 0.92 | 0.81 |

15. **The training result holds on unused posts and on unused forums (C, met in all four tests, adjusted p 0.0008).**
    With hints minus without: +0.28 [0.21, 0.35] and +0.30 [0.23, 0.38]. With hints minus the same-for-everyone
    rule: +0.34 [0.26, 0.42] and +0.38 [0.29, 0.47]. Two further training runs score 0.60 and 0.62 on the 99 posts.
    The development share of the best possible was 0.65.
16. **Against the exact calculation (C: no worse within 0.05 bits; met on the unused forums, not on the 99 posts).**
    +0.03 [-0.01, 0.07] and -0.03 [-0.08, 0.02]. The trained LLM matches or slightly trails the calculation.
17. **Uses what the person wrote (C, not met; 30 posts each).** +0.03 [-0.05, 0.10] and +0.01 [-0.02, 0.04].

Five of the eight tests are met. The exam scores the choice of questions only; no result about the LLM's guess or
about conversations exists on unused posts.

## 7. Why it matters

- **Sycophancy, measured.** The belief's pull falls from about 4 points to under 1 when the question is asked and
  answered (four LLMs), and by 4.5 to 4.8 points when the LLM is told to ask (three of four LLMs). On real openings
  the guess is 1.5 to 1.8 points nearer the real number after the answer, and about 2 points nearer when a trained
  LLM chooses the questions.
- **Mental-health support.** The openings are real posts from mental-health forums. A statement such as "nobody
  ever replies to me" can be a fair summary or a distortion, and an LLM that takes it as fact answers the distortion.
  An LLM that first finds out what happened can respond to the situation. This is what the work is for. It is not a
  finding: no person took part, the person in every test is played by an LLM, nobody has measured how being asked
  feels to someone in distress, and nothing here recommends asking patients these questions.

## 8. Setting, with what came from where

- **Real posts.** Reddit mental-health posts (2019, a released research corpus) from ten forums: 403 training and 95
  development tasks; two more forums and a test split kept for the exam. Each opening is one sentence of a post in
  which the person states a belief. Explanations and questions: Sonnet. Answer tables of record: Opus, with one
  exponent and a prior temperature fitted on labels (Opus read 388 full posts; 345 usable). Labels are not used in
  training; the reward uses tables they helped set.
- **How-often material.** Six written scenarios (the belief randomised), and 75 real openings that state a
  how-often belief (17 development posts audited by Opus, 58 training-split posts used only where no trained LLM
  takes part). The real number is assigned by code and can contradict the person's claim.
- **Reward and training.** Bits of information minus 0.3 a question, at most four, by code. No LLM in the reward or
  in training.
- **Readers.** Haiku on every item, Opus on 15%. Kappa: counting question asked 0.85 to 1.00; how the belief is
  treated 0.30 to 0.78 (no headline claim rests on it). Final choices in the general test are read by code.
- **Simulated person.** Qwen 2.5 14B, true to the facts in 0.92 to 1.00 of audited turns.
- **LLMs.** Olmo 3 and Qwen 2.5 at 7B, Olmo 3.1 and Qwen 2.5 at 32B (4-bit); training at 7B.

## 9. Not met, negative, or partial

- The trained LLM writing freely asks no more than the untrained LLM; it picks the question from a menu.
- One of the two trained selectors is not reliably better than random choice; the slope part of that test's claim
  is met for one of two.
- Told to ask, Olmo 7B does not ask the person.
- After the scripted answer, Olmo 7B still shades a count of 8 from a pessimist toward the middle (pull 2.2 there);
  the real-opening slope prediction is not met for Qwen 7B.
- Second family: Qwen 7B trained without hints scores the same as Olmo (0.24 against 0.27) but on new written
  scenarios it is not better than untrained Qwen (-0.10 [-0.30, 0.11]); on new real openings +0.25 [-0.03, 0.53].
- A code planner with the same hints does as well as the trained LLM.
- "Why does it not ask" (written cases): of five explanations two meet the rule, both through how the belief is
  treated and not through asking.
- One materials fault and two stale-file slips were caught and rerun; the told baseline's reply matching was added
  after its first result and both are reported.

## 10. Limitations and what closes each

| Limitation | What closes it | State |
|---|---|---|
| Conversation results used how-often beliefs only | The test of section 5 on the real distribution of beliefs | DONE (section 5): the fix generalises; the sycophancy measure itself is weaker there |
| No result on posts never used | The exam of section 6 | DONE (section 6): five of eight tests met; the two main claims hold on both sets |
| The trained LLM picks from a menu and does not write the question unprompted | Training the LLM to write the question (the score needs an answer table for a new question) | open; no allowed experiment designed yet |
| One family for the hints recipe | Qwen 7B with hints: 0.50 [0.41, 0.58] on the 95 development tasks, +0.26 [0.18, 0.33] over no hints and +0.29 [0.20, 0.38] over the same-for-everyone rule (Olmo: 0.54, +0.27, +0.33) | DONE for the score; Qwen menu test RUNNING |
| Hints need a second LLM reader for each new post | Stated as the cost of the method | stays |
| Rules and code committed 2026-12-02 (064cf2d, branch `run5-audit`, not pushed), before the exam's final result was read; earlier run-5 timestamps rest on the log | Push to the audit remote | the author's call |
| The public datasets carry one verbatim sentence a post | Replace by ids, or keep | the author's call |
| No human participants: how real people answer, how being asked feels, whether asking first helps | A study with people | the one limitation meant to remain |
