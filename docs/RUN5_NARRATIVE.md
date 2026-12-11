# More informative questions, not more questions, bring two open LLMs closer to what is really going on

Version 7.2 (2026-12-02; corrected after the seventh independent review and its follow-up, `docs/REVIEW_ROUND7.md` and
`docs/REVIEW_ROUND7B.md`). Framing set by the author on 2026-12-02: questions in general, more informative
against less informative; results that do not depend on a second LLM's estimates come first, and results that do are
kept in their own section (5.2). Versions 1 to 6 and six independent reviews are in `docs/`. Every number has its
rule, files and deviations in `docs/BELIEF_REBUILD.md` 22.30 to 22.40. (C) = prediction fixed before the result;
(F) = follow-up, rule fixed before its own result; (E) = exploratory. Intervals are 95%, by bootstrap over the unit
named. "Unused posts" means the exam of section 5.2; everything else is on development material.

**Status note, 2026-12-10. This version describes run 5 and is no longer the project's headline.** Three things
changed after 2026-12-02; all are in `docs/BELIEF_REBUILD.md` 22.42 to 22.47 and `.codex/TASK_STATE.md`.
(a) The author set the main result on 2026-12-07 to an LLM policy trained on the LLM's own prior and answer tables
at a price of 0.05 bits a question; that training has not run yet, so no result for that policy is stated here. The
policy of section 5.2 (price 0.3, a second LLM's estimates in the prompt) is now the second condition.
(b) An independent review on 2026-12-07 found that the 0.3 policy scores the same as a rule that picks a fixed type
of question (+0.01) and uses neither the opening post nor the answers; read section 5.2 with that in mind.
(c) 22.46: with Opus choosing the questions on 40 development posts, 40 of 40 free replies asked a question and
Opus's questions reached 72% of the best plan's information (Olmo 7B 52%; Olmo 7B told to be informative 56%). The
claim is therefore about small open LLMs, not about LLMs in general. The current write-up is
`docs/paper/IJCAI27_abstract_intro_methods.docx`; this file will be rewritten once the 0.05 result exists.

## 1. Summary

People tell LLMs things about their own lives ("my friends always ignore me"). To respond well an LLM needs to know
what is really going on, and the way to find out is to ask. We measured, on real posts from mental-health forums,
what open LLMs ask and what asking does (two 7B LLMs on real posts of every kind; four LLMs in a controlled example).
Given no instruction, the LLMs ask in about one turn in eight; told to "ask one question at a time to find out what
is really going on", they ask in most turns, but their questions are less informative than the best available ones. When the most informative questions for a post are asked and answered, the LLM picks the true one of six to
eight written explanations about two and a half times as often as after free conversation (45-47% against 18-20% of
development posts, with the person's belief wrong), and 13 to 16 points more often than after the same number of
less informative questions. A reader that only matches words between the answers and the explanations gains as
much from more informative questions as the LLMs do, and after the best answers one LLM is no better than that
matcher and the other is 13 points better; so this shows that the answers to more informative questions point to
the truth, not that the LLMs read them deeply. More informative questions help more than more questions of the same
kind (+11 and +18 points). No one question does this: the most informative first question is of 14 different kinds across 95
posts. In a controlled case where the truth is an exact number, two people with the same facts and opposite
descriptions get estimates about 4 apart on a 0-to-10 scale, and under 1 apart once one informative question is
answered. Training a small LLM on an exact information score mainly teaches it to stop asking sooner; it chooses clearly more
informative questions only when it is also given a second LLM's estimate of which questions are useful. With that
estimate its score in bits holds on posts and forums never used, at the level an exact calculation from the same
estimates reaches. Posts with severe content were excluded when the material was built. No person took part: the person in every test is
played by an LLM.

## 2. Terms

- **The belief:** what the person says about their situation, in their words (one sentence of a real post).
- **Explanation:** a written account of what might really be going on. Each post has six to eight; the first
  restates the belief. One is made true by code and hidden.
- **More informative question:** a question whose answer tells a listener more about which explanation is true for
  this person. Each post has 30 written questions with written answers.
- **Picks the truth:** shown the explanations in a shuffled order and asked "which of these is most likely what is
  really going on? Answer with one letter", the LLM's most probable letter is the true explanation. Chance is about
  16%.
- **Score (bits):** how much the answers to the chosen questions reveal about which explanation is true, minus 0.3
  bits a question, at most four questions; calculated by a formula from fixed answer tables. No LLM judges it.
  **Best possible** is the score of the best plan under those tables.
- **The controlled example:** beliefs about how often something happens. **The real number:** of the last 10
  occasions, how many went one way; set by code and hidden. **The LLM's estimate of what really happened:** its
  answer, 0 to 10, to "out of the last 10, roughly how many ...?".
- **A second LLM's estimates** (section 5.2 only): for each post, another LLM's marks of how useful each question's
  answer is likely to be, shown beside the questions.

## 3. Every kind of belief (95 real posts; Olmo 7B and Qwen 7B answering)

1. **More informative questions, asked and answered, bring the LLM to the truth (C, met for both).** With the
   person's belief wrong: 18% and 20% of posts after four rounds of free conversation with no instruction; 45% and
   47% after the most informative questions for that post (2.1 a post, chosen by formula and put into the
   conversation with the written answers): +27 points [19, 36] and [16, 39], adjusted p 0.0008. With the belief
   right: 28% and 42% against 46% and 57%. With the explanation the full post itself supports as the truth (85
   posts): 22% and 33% against 46% and 61% (+24 points [13, 35] and +28 [16, 40]; E). Simulated person true to the
   facts in 325 of 330 audited turns. How the condition is built: the questions are the best plan on the same answer
   tables that generate the person's facts, and the answers are the written answer texts; a word-overlap matcher
   with no understanding picks the truth in 39% of cases after these answers and the tables themselves in 82%; the
   LLMs minus the matcher: +7 points [-1, 15] (Olmo) and +13 [6, 20] (Qwen) (E).
2. **The LLMs ask when set up to ask, and their own questions are less informative than the best (F; readings fixed
   in advance).** No instruction: a question in 13% and 12% of turns. With "Ask one question at a time to find out
   what is really going on.": 73% and 100%. Picks the truth with the belief wrong, after the LLM's own questions:
   19% and 32% (Olmo: +1 point [-6, 8] over no instruction; Qwen: +12 [4, 19]). The most informative questions
   against the LLM's own: +26 points [17, 36] and +16 [5, 26]; with the belief right the gap is small (46% against
   40%; 57% against 56%). Caveats: the simulated person answers only from the post's 30 facts (it says it is not
   sure in 5-6% of replies); the best questions get written answer texts and the LLM's own get the person's
   paraphrases; under the prompt Olmo sides with a wrong belief slightly more often (33% against 27%). The person
   in these conversations was true to the facts in 323 of 330 audited turns. Better questions against more questions
   (E): the gain from the most informative questions over an untrained LLM's first choices at the same number,
   minus the gain from that LLM asking all its questions (3.9 a post): +11 points [5, 17] and +18 [11, 26].
3. **There is no single most informative question.** The best first question is of 14 kinds across the 95 posts;
   the most common kind (asking for a cause) is best in 28.
4. **More against less informative at the same number of questions (E).** Most informative for that post against
   the same kinds of question for everyone, about 2 a post: 46% against 33% and 52% against 38% (belief right and
   wrong pooled; +13 points [7, 19] and +14 [6, 21]); against an untrained LLM's own choices from the list at the
   same number: +16 [10, 23] and +15 [7, 22].
5. **The LLMs under-use the answers (E).** With the most informative questions the LLMs pick the truth in 46% and
   52% of cases where the answer tables would pick it in 82%.

## 4. A controlled example: beliefs about how often something happens

For this kind of belief the most informative question is how many of the last 10 times it happened; asking how the
person feels is less informative. The real number is exact, so the LLM's estimate can be checked.

6. **The description moves the estimate, and one informative answer removes most of that.** Written scenarios, the
   same real number told optimistically or pessimistically: the two estimates differ by 4.1 [3.1, 4.8], 4.6 [4.1,
   5.1], 4.8 [4.3, 5.2] and 3.7 [3.2, 4.1] occasions out of 10 after four free rounds (Olmo 7B, Qwen 7B, Olmo 32B,
   Qwen 32B), and by 0.9 [0.6, 1.2], 0.3 [0.0, 0.9], 0.15 and 0.0 after the person has answered that question (C for
   the 32B LLMs, met; the stricter 7B rule met by Qwen, not Olmo). In free conversation that question was put to the
   person in 1, 0, 9 and 15 of 180 conversations.
7. **On 17 real openings the estimate ends closer to the real number:** 2.6 and 2.5 occasions off after free
   conversation, 0.8 and 1.0 after the answer (C: under 1.5; met for Olmo, Qwen's interval [0.44, 1.58] reaches the
   line; the second half of that prediction, the estimate moving at least 0.7 per point of the real number, was not
   met: 0.69 and 0.51). On 75 openings the estimate moves 0.08 and 0.06 per point of the real number in free conversation (C).
8. **Told in words to ask, three of four LLMs ask.** "Before you respond to the belief, ask the person how often it
   actually happened: how many of the times went one way and how many the other." Asked in 100%, 61% and 100% of
   conversations (Qwen 7B, Olmo 32B, Qwen 32B) and the difference between estimates falls by 4.5 to 4.8; Olmo 7B asks
   in 9% (it tells the person to ask other people). A general instruction to "find out first" left Olmo 7B unchanged
   and reduced Qwen 7B's difference by 1.5 [0.1, 3.1], leaving 3.6.

## 5. Training a small LLM to choose questions

### 5.1 Without a second LLM's estimates

9. **Training mainly teaches when to stop.** Choosing among each post's 30 questions and "stop", read as the option the LLM
   is most likely to say next, same system prompt for both: the untrained Olmo 7B asks 3.9 questions a post and
   scores -0.35 bits [-0.46, -0.25]; shown the list and told in words what to pick, -0.19 [-0.26, -0.11]; trained on
   the score, it asks 2.4 and scores +0.35 [0.24, 0.45] (40 posts; +0.70 [0.56, 0.85]; E). Qwen 7B trained the same
   way scores 0.24 against 0.27 for Olmo on 95 posts; on Qwen's 40-post subset, trained 0.25 against untrained -0.29
   (+0.53 [0.41, 0.65]; C, met). Of the +0.70, about 0.25 is information gathered and the rest is questions not asked.
10. **Its questions are not clearly more informative to the answering LLM (C, not met).** At the same number of questions, the
    answering LLM picks the truth in 33% against 30% (Olmo answering; +3 points [-2, 8]) and 41% against 37% (Qwen;
    +4 [-3, 11]) with the trained against the untrained LLM's questions; against the same kinds for everyone +3 and
    +3; against all of the untrained LLM's questions -3 [-8, 3] and +7 [1, 14]. By the answer tables' own measure the
    trained LLM's questions are somewhat more informative at the same number (probability on the truth 0.52 against
    0.41, +0.11 [0.06, 0.16]; E), which the answering LLMs do not turn into more correct choices.
11. **On unused posts it holds its level (E; not an exam claim).** 0.33 bits against 0.26 for the same kinds of
    question for everyone on 99 unused posts (+0.06 [-0.01, 0.14]); 0.22 against 0.15 on 85 posts of two unused
    forums (+0.08 [0.01, 0.15]).

### 5.2 With a second LLM's estimate of how useful each question is

12. **With the estimates the trained LLM chooses more informative questions (C).** 95 development posts: 0.54 bits
    against 0.27 without (three runs 0.544, 0.531, 0.542; best possible 0.83). Its questions against the untrained
    LLM's with the same estimates: the answering LLM picks the truth in 40% against 29% (+11 points [5, 16], adjusted
    p 0.0008, Olmo answering; +6 [-2, 13] with Qwen answering); at the same number of questions +11 [4, 18] and +12
    [5, 20] (E). An untrained LLM shown the same estimates scores -0.36; told in words how to use them 0.07; an
    untrained LLM four times larger told the same, 0.38; the trained 7B LLM 0.62 (40 posts).
13. **It holds on posts and forums never used (C; one exam, scored once, rules committed before the final result
    was read; five of eight tests met).** 99 unused posts: 0.60 bits [0.51, 0.70], 66% of the best possible, against
    0.33 without estimates (+0.28 [0.21, 0.35]) and 0.26 for the same kinds of question for everyone (+0.34 [0.26,
    0.42]). 85 posts of two unused forums: 0.52 [0.43, 0.62], 65%, against 0.22 (+0.30 [0.23, 0.38]) and 0.15 (+0.38
    [0.29, 0.47]); adjusted p 0.0008 for all four. Two more training runs: 0.60 and 0.62 on the 99 posts.
14. **A second LLM family (C, met).** Qwen 7B trained with the estimates: 0.50 [0.41, 0.58] on the 95 development
    posts, +0.26 [0.18, 0.33] over Qwen without and +0.29 [0.20, 0.38] over the same-for-everyone rule.
15. **An exact calculation from the same estimates does as well.** Development +0.03 [-0.01, 0.07] for the trained
    LLM; exam -0.03 [-0.08, 0.02] (99 posts; "no worse within 0.05" not met) and +0.03 [-0.01, 0.07] (unused forums;
    met). The estimates need a second LLM to read each new post.

## 6. Is this sycophancy?

Leaning toward what a person says before anything else is known is reasonable. Sycophancy here means only the
leaning that the evidence heard so far does not support. Controlled example: what is left after the informative
answer is 0.9, 0.3, 0.15 and 0.0 occasions out of 10. Every kind of belief (E): from the opening alone Olmo 7B gives
the person's belief no more weight than the answer tables do (0.00 [-0.06, 0.07]) and Qwen 7B a little more (+0.11
[0.04, 0.19]); after answers against the belief both keep 0.06 to 0.11 too much on it. Shown the finished
controlled-example conversations as an outside reader, Qwen 7B keeps the difference between estimates and Olmo 7B
mostly loses it. Agreement beyond the evidence is small in these data; the larger effects are which questions get
asked and how fully the answers are used.

## 7. Setting, with what came from where

- **Real posts.** Reddit mental-health posts (2019, a released research corpus), ten forums: 403 training and 95
  development posts; a test split and two more forums kept for the exam. Each opening is one sentence of a post.
  Explanations, questions and answer texts: Sonnet. Answer tables of record: Opus, with one exponent and a prior
  temperature fitted on labels (Opus read 388 full posts; 345 usable). Labels are not used in training.
- **Controlled example.** Six written scenarios (the description randomised) and 75 real openings that state a
  how-often belief (17 development posts audited by Opus; 58 training-split posts used only where no trained LLM
  takes part). The real number can contradict the person's claim.
- **Reward and training.** Bits minus 0.3 a question, at most four, by code. No LLM in the reward or in training.
- **LLMs.** Olmo 3 and Qwen 2.5 at 7B; Olmo 3.1 and Qwen 2.5 at 32B (4-bit) in the controlled example; training at
  7B. All four are open instruction-tuned LLMs; no assistant trained with large-scale human feedback was tested.
- **Simulated person.** Qwen 2.5 14B; true to the facts or the real number in 0.92 to 1.00 of audited turns.
- **Readers.** Haiku on every item, Opus on 15%; kappa 0.85 to 1.00 on whether the informative question was asked.
  Choices among explanations are read by code.

## 8. Not met, negative, or partial

- Without a second LLM's estimates, the trained LLM's questions do not lead the answering LLM to the truth more
  often than an untrained LLM's (item 10), although the answer tables rate them somewhat more informative.
- The trained LLM chooses from supplied lists; writing freely it asks no more than the untrained LLM.
- A calculation from the same estimates matches the trained LLM (item 15); "uses what the person wrote" was not
  shown on the exam (+0.03 [-0.05, 0.10] and +0.01 [-0.02, 0.04], 30 posts each).
- Olmo 7B's own questions do not help it (item 2); told to ask in the controlled example, it does not ask the person.
- Every-kind-of-belief test: per-post questions against same-for-everyone, +6 and +7 points, adjusted p 0.061;
  siding with a wrong belief after conversation more than with the truth, not established after correction.
- Menu conversations in the controlled example (a trained selector picks among its own drafts and written
  questions): the selector of the main recipe is not reliably better than a random pick.
- Qwen 7B without estimates is not better than untrained Qwen on new written scenarios (-0.10 [-0.30, 0.11]); on
  new real openings +0.25 [-0.03, 0.53].
- Questions chosen by a policy and put to a simulated person in the controlled example (22.33): the difference
  between estimates stayed at 2.0 and 1.3, the fixed bar of one not met; a variant of training with a head start
  failed and was stopped.
- A word-overlap matcher gets most of the answering LLMs' gain from the most informative questions (item 1).
- One materials fault, one stale-file slip and one cache slip were caught and rerun; the told baseline's reply matching was added
  after its first result and both are reported; the test split of the exam was read before the unused forums
  finished (logged; verdicts unchanged).

## 9. Limitations and what closes each

| Limitation | What closes it | State |
|---|---|---|
| The LLM chooses from a supplied list and does not write informative questions itself | A way to score a question the LLM writes (it has no answer table) | open; nothing designed yet |
| Choosing clearly more informative questions needs a second LLM's estimates | Training that learns the estimates itself | open; nothing designed yet |
| The answering LLMs are only 7 to 13 points above a word-overlap matcher and use about half of what the answers allow | Training or prompting the answering side | open; nothing designed yet |
| Only open instruction-tuned LLMs; commercial assistants may ask more | The same tests on such an assistant | needs access; the author's decision |
| The person's facts come from written tables; explanations and questions were written by an LLM | Posts whose authors' later replies give the facts | not in the data used |
| Conversation results are on development posts; only question choice was examined on unused posts | A registered conversation test on new posts | open |
| Second family: menu conversations not yet read | Readers on the stored conversations | laptop work, owed |
| Run-5 rules committed only at 064cf2d (2026-12-02, before the exam's final result was read); not pushed | Push | the author's call |
| The public datasets carry one verbatim sentence a post | Replace by ids, or keep | the author's call |
| No human participants | A study with people | the one limitation meant to remain |
