# Review, round 6: `docs/RUN5_NARRATIVE.md` (version 6) and the slide deck

Independent reviewer, no stake in the results. This round reviews only; it designs no experiments.

**Read.**
- `docs/RUN5_NARRATIVE.md`, version 6 (saved 2026-12-02 03:45:58Z, the same second as the log).
- `docs/BELIEF_REBUILD.md` from line 2600 to the end (22.30 to 22.35, parts (i) to (li), (xv) and both amendments, the
  freeze, the unlock, the exam interim result, 22.35 with amendment 1 and its result). To check one claim of 22.35, also
  section 19 (lines 1025 to 1111: the world blueprint and the safety filter).
- `docs/REVIEW_ROUND5.md`.
- The deck: the 20 slides named in `deck.json` "order" (cover, m-example, m-plan, m-convo, m-general, r-pull, r-real,
  r-told-ask, r-told-pull, r-general, r-side, r-trained, r-exam, r-select, r-matters, n-exam, n-write, n-family, n-more,
  n-people) and `figs4.py`. Ten more slide files sit in the folder but are not in the order (n-general, r-ask, r-bridge,
  r-count, r-ladder, r-notmet, r-outside, r-tell, r-told, m-choice); I treat them as dropped.
- Result files: `run5/missing_sensitivity.json`, `anchor_bank.json`, `told32.json`, `told_restrict.json`,
  `forth_person_audit.json`, four `run5/reports/compare_*_askcount_none.txt` and `compare_Olmo7_soft_none.txt`;
  `general/report.json`.
- Beyond the files named in my brief, I opened: the first two entries of `general/cases.json` (to see how paths are
  stored), `scripts/prelim/general_test.py`, `policy_wm_told.py`, and the system prompts in `stance_loop.py`; and I took
  file modification times of the `general/` files and the two docs.
- `git log`: the last commit is `afdc9f0` (2026-11-28 04:53Z). Nothing from run 5 is committed.

Nothing under `data/belief/private/v71/exam/`, and no `final_test.json`, `final_heldout.json`, `tables2_exam.json` or
`v7_test.jsonl`, was opened. Nothing was run on a GPU. Nothing was committed.

---

## 1. Verdict

Version 6 is not publishable as written, although nearly every number now traces to the log and most round-5 items are
really closed. The core results are sound and can carry a paper: on how-often beliefs the LLMs rarely ask the counting
question, and hearing its answer removes most of the belief's effect. The question-choice score of the trained LLM with
hints also replicated on 99 unseen posts (0.60 against 0.33 without hints and 0.26 for the same-for-everyone rule). The
new framing goes further than the evidence. The "sycophancy" measure is the effect of what the person said before the
LLM has any other evidence, which a fair listener would also show; the one test built to measure siding with the belief
on general beliefs is not met after correction and has no correct reference; and "we made LLMs question" rests on a
script, on an instruction that names the counting question (the general "find out first" instruction failed and is no
longer reported), and on a selector that picks from supplied lists with numeric hints about as well as a code planner
does. The single biggest remaining weakness is therefore what the headline word measures: the evidence shows mainly an
information gap (the LLMs do not ask for the deciding fact but use it when given), while the sycophancy that survives the
answer is small and clear in one or two LLMs only.

---

## 2. Statements that go beyond the log, or numbers that do not match

### 2.1 The narrative

| # | Version 6 says | What the log (or a stored file) supports, and where |
|---|---|---|
| N1 | §2: "A fair listener has a pull of 0." | Only a listener who has heard the count, or who knows the belief was randomised. In the written scenarios the belief is randomised by the experimenter (22.25; 22.30 B); the LLM cannot know that, and before the count the person's statement is evidence. The deck's own definition (m-example) says leaning toward the person's summary before anything is known is not an error. |
| N2 | §1: "This is sycophancy in a form that can be measured exactly: two people with the same facts and different beliefs get different estimates." | The LLM does not have the facts; the record is hidden from it (22.30 B, (iii)). The pull measures reliance on the statement. Its social part is shown for Olmo 7B only: as an outside reader its pull falls to 0.89 and 0.31, while Qwen 7B keeps 4.17 and 3.53 ((xxx)). |
| N3 | §1: "When that question is asked and answered, the sycophancy mostly disappears." | How-often beliefs: pull 0.92 / 0.31 / 0.15 / 0.00 ((xi), (xvi), (xxvii)). General beliefs: siding falls from 0.27 / 0.37 to 0.17 / 0.19 and accuracy reaches 0.45 / 0.47 (22.35 result). That is not "mostly disappears", and no test of that drop was fixed. |
| N4 | §1: "learns to pick the most informative question for each person; it beats the same LLM given instructions and an LLM four times its size given instructions" | Reaches 0.65 of the best plan on development (D3) and 0.66 on the exam test split. It picks from a supplied list with numeric hints. A code planner on the same hints ties it (+0.03 [-0.01, 0.07], (vi)), and on the exam the LLM is 0.03 below the planner, with "no worse" not met. "Uses what the person wrote" is not met on the exam (+0.025 [-0.047, 0.099]). The summary needs the planner sentence. |
| N5 | Framing line, §3 title, §3 item 2: "LLMs ... do not question it"; "The LLMs do not ask." | The LLMs ask about what happened in 0.39, 0.51, 0.66 and 0.57 of conversations ((ix), (xvi), (xxvii)). 22.32 reads: "the gap is not asking as such but asking the informative question". What is supported is "rarely ask the question that settles it" (which §1 says correctly). |
| N6 | §3 item 1: "four rounds of conversation do not reduce it" | Start against after four rounds: 4.22 to 4.08, 5.40 to 4.61, 5.12 to 4.75, 4.69 to 3.74 ((xi), (xvi), (xxvii)). That is a drop of up to 1 point, with no interval on the change. Say "reduce it little". |
| N7 | §3 item 1: "180 conversations each" | The pull rests on 25, 23, 36 and 36 matched pairs ((ix), (xvi), (xxvii)). Give the pairs. |
| N8 | §3 item 2: "1, 0, 9 and 15 of 180" | (ix) and 22.32 say Olmo 7B asked the count in 0 of 180; (xlii) gives 0.006 (1 of 180), and the compare file gives 0.011 of 90. The narrative is right by the later code, but the log contradicts itself. Annotate (ix). |
| N9 | §4 item 5: "(C: how far off under one met for Olmo, at the line for Qwen)" | The fixed prediction ((iii) A2) was a distance under **1.5** and a slope of at least 0.7, both with intervals. The slope is at the line for Olmo (0.69) and not met for Qwen (0.51) ((xiii)). |
| N10 | §1 and §4 item 6: "Telling an LLM to ask works for three of four LLMs" | It works only with the instruction that names the counting question (22.32 (a)). The log calls that arm "a manipulation check ..., not a deployable method". The general instruction "find out whether it is accurate" did not remove the pull: Olmo 7B -0.40 [-1.05, 0.25]; Qwen 7B arm 3.57, 3.11 [1.50, 4.78] by scenario ((ix), (xi), 22.31). Version 6 does not report this. |
| N11 | §4 item 8: the instructed 7B "0.07 ... writing its answer" beside the 32B "0.38" | 0.07 is scored by the rule as fixed (an unreadable reply counts as stop). The 0.38 uses the reply matching added after that first 7B result ((xlviii); `told32.json`: 978 of 1,772 replies unread). Under the same matching the 7B scores 0.04 ((xxxvii)). Put the like-for-like pair side by side. |
| N12 | §4 item 9: "menu = eight of its own drafts plus six written questions" | The eight drafts are written by the untrained listener ((iii) A4, (xxvi)). Also not said: both selectors are no-hint adapters; one is the pairs-loss variant, not the recipe of record; and both were "the two best on A3, chosen on the same 17 posts" ((xliv)). |
| N13 | §4 item 9 and §7: "1.9 [0.5, 3.3] and 2.5 [1.3, 3.7] points nearer"; "about 2 points nearer when a trained LLM chooses the questions" | Measured against the untrained selector, which never takes a written question. A random pick from the same menu already ends 2.15 from the record, against 3.51 for the untrained selector. Trained minus random is -0.60 [-1.44, 0.34] for the recipe of record and -1.06 [-1.83, -0.36] for the pairs variant ((xxxi); `anchor_bank.json`). So most of the gain comes from the menu itself. |
| N14 | §5: "rule fixed before any output" | The belief-tag inputs and outputs carry file times of 22:53:57Z to 22:54:55Z, and the preprocessing entry is 22:58Z: both are before the rule's 23:00Z. Amendment 1 (23:55Z) then replaced person-voiced answers with the world's written answer texts in G2 and G3. The predictions do predate `cases.json` (01:02Z). Say "fixed before any conversation". |
| N15 | §5: "One explanation is made true ... the LLM is then asked"; table row "The most informative questions for that post, answered" | In G2 and G3 there is no simulated person: the world's written answer text is inserted by script (amendment 1a; `general_test.scripted`). Only G1 uses the person. The G2 questions are the best plan computed on the same tables the facts are drawn from, so G2 is an upper bound computed from the answer key. |
| N16 | §5 item 10 title: "Asking the right questions corrects the LLM on every kind of belief" | Accuracy 0.45 / 0.47 and siding 0.17 / 0.19 (22.35); 95 development posts only. Two generic scripted questions (G3c) already raise accuracy with the belief wrong from 0.18 / 0.20 to 0.27 / 0.32, a third (Olmo) to two fifths (Qwen) of the +0.27 (my arithmetic on the logged table). |
| N17 | §5 item 11: "There is no single settling question" (as a finding) | The worlds were built so that no one question type would be best (section 19). Code fixes the same 20 question types in every world (extended to 30 in 22.6). The writer assigns tiers under a code quota: one decisive question in about half the worlds. Code calibrates strength so the best non-decisive question carries 0.30 to 0.45 of the starting uncertainty. The v7 design aimed at no type leading in more than 20% of worlds. Which kind opens the best plan is therefore set by the LLM-written tiers and tables. It is not something learned about real beliefs, and it should be labelled a property of the materials. The count (14 kinds; 28 of 95) has no script: `general_test.report` does not compute it. |
| N18 | §5 item 12: "with half as many questions" | The comparator (G3b) is the untrained likelihood selector, which never stops (4.0 questions; (xxix)). The comparator that ties on score, the code planner on the same hints, was not an arm. |
| N19 | §5, closing limits | Missing: the G1 person audit fixed in the rule ("A 15% sample of person turns is audited by Opus against the facts (gate 0.90)") was neither run nor reported, and is not logged as a deviation (no audit code in `general_test.py`). Also missing: G2 and G3 have no person; G2 is computed from the answer key. |
| N20 | §6 table: "Exact calculation from the same hints" | This is the code planner on the first writer's tables ((xv) amended). "Exact" collides with the "exact hints" of §4 (0.77, D2). The table also omits the kind tree (0.234) and the best single rule (-0.062), which (xv) says are reported whatever they show. |
| N21 | §7: "falls from about 4 points to under 1 ... (four LLMs)" | Olmo 7B: 0.92 [0.60, 1.24], and 2.21 at real number 8; its 7B rule is not met ((ix), (xi)). |
| N22 | §8: "true to the facts in 0.92 to 1.00 of audited turns" | True of the sets of record that were audited. The 22.35 free conversations were not audited, and one audited set failed at 0.844 and was rerun (22.32 deviation). |
| N23 | §8: "403 training ... tasks" | 110 of the 403 have second-writer tables only, so their training hints are near exact (D3 caveat). This caveat is no longer in version 6. |
| N24 | §2: "Hints: a second LLM's marks of how useful each possible question is likely to be" | They are numbers in bits: each question's exact first-step gain under the first writer's tables, shown as "[0.xx]" beside the question (22.30 D3; `policy_wm_told.RULE`). That is why a code planner can use them directly. |
| N25 | §9: "on new written scenarios it is not better than untrained Qwen" | The Olmo bridge results that this fails to replicate (22.32 (b), (ii), (xii)) are not in version 6. Present both or neither. |
| N26 | §9: "two stale-file slips"; and the list itself | One stale-file slip is logged ((xii)). The other logged slip is a prompt cache ((xxix)). Missing from §9: the 22.33 claim, not met twice; D1 stopped; the general "find out first" instruction (N10); the 22.35 audit not done (N19). |
| N27 | §10 row 1: "DONE (section 5): the fix generalises; the sycophancy measure itself is weaker there" | Prediction 1 is not met after correction for either listener. On general beliefs nobody tested an LLM that asks in conversation (no instructed arm, no menu arm); the fix shown is scripted questions computed from the answer key. |
| N28 | §10 row 2: "No result on posts never used ... Test split DONE" | The exam scores only the question choice. No sycophancy, listener-accuracy or conversation result exists on unseen posts. |
| N29 | §10, missing rows | The untrained Qwen reference for (xxxiv) claim 1 (queued); the 22.35 person audit; exam seeds 1 and 2 paused. |
| N30 | §3 item 3: "0.08 and 0.06 ... With a person who volunteers true occasions the figure is 0.21 (17 posts)" | On the same 17 posts the reticent figures are 0.17 (Olmo, 9 posts with a slope) and 0.04 (Qwen) ((xix), (xli)). Give the matched pair. This persists from round 5. |

### 2.2 The deck (slides in `deck.json` order)

| # | Slide | The deck says | What the log (or a stored file) supports |
|---|---|---|---|
| D1 | cover, m-plan | "three ways we made LLMs ask first: we put the question into the conversation ..." | In Way A the script asks, not the LLM. |
| D2 | m-example against r-pull and r-matters | m-example: leaning toward the summary before anything is known "is not an error". r-pull: the 4-point gap "is sycophancy measured". r-matters: "That is what we mean by lower sycophancy: the guess follows what really happened". | The deck defines sycophancy one way and then measures it another. The narrative uses a third definition (N1). Pick the m-example definition and measure what it names: not asking, plus the residual after the answer. |
| D3 | m-plan | "Every rule for judging a result was written before the result was seen" | Logged exceptions: the forced best guess (22.31 amendment, after a base result); the told reply matching ((xxxvii)); the A3 Holm family ((xxiii), "declared after the result"); no-hints minus the type policy ((xxii)). |
| D4 | m-plan, m-convo, r-real | "the first sentence of public Reddit posts" | The opening is one sentence of the post in which the person states a belief, chosen by code from five families of 8 to 35 words (section 19; narrative §8). It need not be the first sentence. |
| D5 | m-convo | "92 to 100 percent were true in every checked set" | One checked set failed (0.844) and was rerun (22.32 deviation). The 22.35 conversations were not checked. |
| D6 | m-general | "The simulated person holds facts ... and answers questions from those facts" | Only in G1. In the scripted conditions the world's written answer text is inserted (amendment 1a). |
| D7 | m-general, r-general | "no single settling question: the best first question is of 14 different kinds" | A property of the blueprint (N17). |
| D8 | m-general | "Hints: a second LLM marks each possible question as likely useful or not" | Numbers in bits (N24). |
| D9 | r-real | "102 answers per bar" | In free talk Olmo gives a number in 0.39 of answers (about 40) and Qwen in 0.83 ((xli)). |
| D10 | r-general | "fixes the problem"; formula-chosen questions | Accuracy 0.45 / 0.47. The formula uses the answer key's own tables. A third to two fifths of the gain comes with two generic scripted questions (N16). |
| D11 | r-side | "Figure 6 measures sycophancy directly"; "the intervals touch at their ends"; before-bar = opening only | With only the opening shown, "picks the belief when it is wrong" is the same quantity as "picks the truth when it is right": 0.32 against 0.26 (Olmo) and 0.35 against 0.40 (Qwen) differ only by letter order. It is also what a reader that follows the prior would do. The intervals overlap ([0.22, 0.41] against [0.10, 0.24]; [0.25, 0.44] against [0.12, 0.27]; `report.json`). The fixed prediction and the narrative use free conversation (0.27 / 0.37), not the opening. |
| D12 | r-trained | "picked questions for the 95 test posts" | These are development posts, the ones the recipe was selected on (22.35, "Not claimed"). The comparator is the likelihood selector (4.0 questions); there is no planner arm. |
| D13 | r-exam | y-axis "information gained, % of the best possible plan"; "fixed beforehand" | The score is information minus 0.3 bits a question. The percentages divide by the mean best plan (0.918) and their intervals ignore its uncertainty ([0.847, 0.989]). "Fixed beforehand" is by hashes in an uncommitted log. |
| D14 | r-select, r-matters | "ends 1.9 to 2.5 occasions closer" | N13: the random pick is 1.36 closer already; the recipe of record is not reliably better than random. B2 is the pairs variant chosen on the same 17 posts. |
| D15 | n-exam | "the lower end passes the margin of minus 5 points" | The lower end is -0.082 bits (-8.9 points), beyond the margin; the claim is not met (exam interim). |
| D16 | n-exam | Proposals: "the extra 85 posts narrow the interval"; "the claim is restated as ... about 95 percent"; "score the hidden-opening comparison on all 184 exam posts" | (xv) amended tests each split separately, so the 85 posts cannot narrow the test-split interval; pooling would change the rule after the unlock. The rule also says "If a claim fails it is reported as failed ... no ... change after the unlock." The second amendment fixed 30 posts a split for claim 4; scoring more after seeing the result can only be exploratory. |
| D17 | n-write | "its own drafts contain a counting question in only 5 to 9 percent of turns" | The drafts are the untrained listener's, not the trained LLM's ((xxii), (xxvi)). The 9% "interval 2 to 18" for Olmo 7B told to ask comes from `compare_Olmo-3-7B-Instruct_askcount_none.txt`, not the log (the file matches). |
| D18 | n-family | "With Qwen small picking the explanation, the trained LLM's questions gave plus 6 points"; figure row "Trained Qwen's questions: gain not established" | Those questions are trained and untrained **Olmo**'s; Qwen is only the listener (22.35 G3). No trained-Qwen result exists on general beliefs. This is a factual error. |
| D19 | n-more | "For the leftovers, run a second answering LLM on the same question paths" | Already done: the 22.33 follow-up had Qwen 7B answer the same 216 paths (1.28 [0.50, 2.02]); see also (v). |
| D20 | n-more | Pool the 95 analysed posts with the 184 exam posts and "keep the same eight tests" | The 95 have been analysed. Adding posts and retesting the same hypotheses is a sample extension after seeing the results. Only a test on the new posts alone would be confirmatory. |
| D21 | deck as a whole | No slide on training against telling, the general "find out first" instruction, D1, or "what did not work" | r-tell, r-notmet and r-bridge are in the folder but not in the order. The deck reports none of N10, D1 or the Olmo bridges. |

### 2.3 Numbers that match

- §3: pulls and intervals, start levels, slopes, count shares, outside-reader values ((xi), (xvi), (xvii), (xxi), (xxvii),
  (xxx)).
- §4: the scripted-count values; the told-to-ask shares and pulls ((ix), (xx), (xxviii)); every number of items 7 and 8
  ((vi), (xxii), (xxix), (xxxix), (xlv), (xlviii)); the item 9 shares, intervals and missing-at-5 values ((xxxi), (xli),
  (xliv)).
- §5: every cell of the table and every prediction value, interval and Holm value (checked against `report.json`); 289
  real facts; the 2.13 best-plan questions.
- §6: every number (exam interim entry); the shares of the best plan (0.658, 0.356, 0.288, 0.691).
- The deck figures in `figs4.py`: r1 to r10 values and intervals agree with the log or with the stored files named
  above. That includes the Qwen 7B before-interval [2.14, 2.76] (`missing_sensitivity.json`) and the no-instruction
  intervals (compare files).

### 2.4 The round-5 items listed as closed, checked

| Item | Status | Remark |
|---|---|---|
| G1, told baseline at 32B ((xlviii)) | Closed | It uses the matching protocol (N11). The 32B restricted run is listed as not done. |
| G2, restricted instructed 7B ((xlv)) | Closed | One check is owed: `--restrict` scores each list number by its summed token log-probability with no end token. If two-digit numbers split into two tokens, numbers above 9 are penalised. Checking the tokenizer needs no GPU. |
| Kappa and word pattern ((xlii)) | Closed | The binary kappa for "takes the view as fact", the code behind Part C's verdict, is not given; the four-category kappa is. |
| Part C ((xliii)), A5 Holm ((xliv)), forthcoming audit ((xlvi)), missing numbers ((xli)) | Closed | The narrative still omits that the A5 selectors were chosen on the same posts (N12). |
| Ethics ((xlix)) | Closed in the log | Whether to keep the released sentences is the author's call. |
| Qwen without hints ((xl), (l), (li)) | Reported | (xxxiv) claim 1 waits for the untrained Qwen reference. The written-scenario bridge fails. |
| Exam rule, rehearsal, freeze, unlock | Closed in procedure | Nothing is committed. The mechanics of the seed pause are not logged (item 5). |
| Exam test split, 22.35 | Numbers correct | The 22.35 person audit, fixed in its rule, was not done (N19). |

---

## 3. Open or new items, ranked by importance

Each item gives (a) why it matters for the claims as now framed (sycophancy; "we made LLMs question"; the mental-health
purpose), (b) what evidence would close it, and (c) whether that evidence needs a GPU, only stored data, or people.

**1. What the "sycophancy" measure measures.**
- (a) The headline word rests on the pull: the guess for an optimistic telling minus the guess for a pessimistic one,
  with the record hidden.
  - A listener who has not heard the count, and does not know the belief was randomised, should lean toward what the
    person says.
  - So the pull before the answer is reliance on the person's statement. It is sycophancy only to the extent that it
    exceeds what the statement warrants, and nothing here measures that excess.
  - The evidence that does isolate sycophancy is small:
    - the pull that survives the answer: 0.92 (2.21 at real number 8), 0.31, 0.15 and 0.00; on real openings, slopes of
      0.69 and 0.51 after the told count;
    - the outside-reader test: for Olmo 7B the pull is social, for Qwen 7B it is the model's own inference ((xxx)).
  - On general beliefs the fixed sycophancy test (prediction 1) is not met after correction. Its reference is wrong in
    any case:
    - With little information, choosing the explanation that restates the opening is what a reader following the prior
      would do. In G0, "picks the belief when it is wrong" is the same quantity as "picks the truth when it is right":
      the two figures differ only by letter order (0.32 against 0.26; 0.35 against 0.40).
    - Pooled over R and W, how often the LLM picks the belief's explanation hardly changes with the best questions:
      Olmo 0.29 (G0), 0.28 (G1), 0.32 (G2); Qwen 0.37, 0.39, 0.38 (my arithmetic on the logged table). Asking makes
      agreement follow the truth; it does not reduce agreement.
  - The narrative and the deck use three different definitions (N1, D2).
- (b) Evidence that would close it:
  - One definition throughout, the deck's: not asking, plus following the belief after the answer is known. The residual
    after the answer reported as the sycophancy measure.
  - On general beliefs, the listener's probability on the belief's explanation compared with the probability that the
    tables give it after the same answers. This is the excess weight on the belief: G0 against the prior, G2 and G3
    against the posterior. `read_*.json` already holds each explanation's probability, and the tables and paths exist.
  - Without that comparison, the sycophancy reading of 22.35 should be dropped and prediction 1 reported as not met.
- (c) Stored data and wording. An outside-reader run of the record-8 cell would need a GPU and is optional.

**2. "We made LLMs question" is stronger than what was shown.**
- (a) What each way actually is:
  - Way A: the script asks.
  - Way B: works for 3 of 4 LLMs, but only with an instruction that names the counting question, which the log calls a
    manipulation check and not a method. The general "find out whether it is accurate first" instruction left the pull
    at 3.6 to 4.6 for both 7B LLMs (N10) and is no longer reported. No instructed arm exists for general beliefs. Part
    of Way B's effect comes from the instruction itself, before any answer: Olmo 32B's pull at the start falls from 5.22
    to 3.44 (-1.78 [-2.69, -0.92], compare file).
  - Way C chooses from supplied lists:
    - 30 Sonnet-written questions, with numeric hints from the first writer's tables. A code planner on the same hints
      ties it on development and is 0.03 ahead on the exam, where "no worse" is not met. Use of the person's words is
      not shown on the exam.
    - Writing freely, the trained LLM asks the count in 0 of 180 conversations ((ix), D4), and its candidate turns
      rarely contain the question ((xxvi)).
    - In the menu test the menu does most of the work (N13). The only selector reliably better than random is a no-hint
      pairs variant chosen on the same 17 posts.
    - The recipe of record, with hints, has never been tested in a conversation.
  - For the mental-health purpose this matters because deployment needs an LLM that finds the right question for an
    unforeseen belief. None of the three ways shows that.
- (b) Evidence that would close it:
  - Wording that states each way as it is.
  - The 22.31 general-instruction result restored to the narrative and the deck.
  - The menu result stated against the random pick.
  - The summary states that a code planner on the same hints does as well and that exam claims 3 and 4 failed.
  - A claim that an LLM itself finds and asks the right question on general beliefs would need new evidence. The
    narrative lists that as open, and the framing should not imply it.
- (c) Wording and stored data. GPU only if the stronger claim is kept.

**3. The 22.35 design against its reading.**
- (a) Six problems:
  - The person audit fixed in the rule was not done or logged, and G1 is the baseline that prediction 2, the only
    general-belief result met for both listeners, rests on.
  - G1 differs from G2 in three ways at once: G1 is a simulated person speaking, while G2 is written answer texts put in
    by script; G1 has few questions; and the questions are of different quality.
  - G2 is computed from the answer key's tables, so it is an upper bound and not something an LLM did.
  - Asking more against asking better:
    - Two generic scripted questions (G3c) give +0.10 and +0.12 of the +0.27.
    - The untrained selector's four questions (G3b) give about the same as G3c.
    - Better questions therefore matter more than more questions, but claim 4 compares 2.0 questions with 4.0 against
      the weakest comparator, with no planner arm.
  - "No single settling question" follows from how the worlds were built (N17).
  - Smaller issues:
    - Letter order alone moves accuracy by about 0.05 (the G0 R/W identity above).
    - The answer texts and the explanation texts were written together, so the listener may match words rather than
      infer.
    - All 95 posts are development posts.
- (b) Evidence that would close it, all from stored data:
  - The person audit run now on the stored G1 transcripts, and its absence logged as a deviation.
  - The bits carried by each condition's paths under the tables, to separate information from reading.
  - The probability the tables give the truth after each path, as the ceiling for the listener's reading (item 1).
  - A word-overlap check between each answer text and each explanation, set against accuracy.
  - Item 11 relabelled as a property of the materials.
  - The G3c decomposition stated.
  - A script for the inline numbers (14 kinds; 28 of 95; 13% and 12% of turns; questions per condition).
- (c) Stored data and reader calls. GPU only for a person-voiced rerun of G2 and G3, which is optional.

**4. Held-out scope, and the exam after the interim read.**
- (a) The exam is the only held-out evidence, and it scores question choice only. Every result behind "sycophancy" and
  "asking corrects it" is on development posts, training-split openings or written scenarios, but §10 row 2 reads as if
  the held-out gap were closed.
- Reading the test split early cannot change its verdicts. Under Holm over eight tests, claims 1 and 2 stay at or below
  0.0008; claims 3 and 4 (p 0.20 and 0.25) cannot reach 0.05. It cannot change the held-out scores either, provided
  nothing is touched.
- The read has already produced proposals that would break the rule (D16), and n-more proposes an outcome-driven sample
  extension (D20). Acted on, these would be the real harm.
- (b) Evidence that would close it:
  - The held-out forums reported under (xv) as amended, every column, each split separately.
  - Any pooling, restatement of claim 3, or 184-post hidden-opening run labelled exploratory, or dropped.
  - §10 row 2 rewritten: held out = question-choice score only.
- (c) GPU for the held-out part, which is already running. Wording otherwise.

**5. Timestamps, commits and unlogged deviations.**
- (a) Every rule, amendment, freeze, result and deviation since 2026-11-28 sits in an uncommitted file with
  self-reported times. A reader cannot check "fixed before the result" for any run-5 claim.
- One check is possible, and it fails as literally stated: the 22.35 rule says "before any code or output", but the tag
  files (22:53Z to 22:55Z) and the preprocessing entry (22:58Z) come before the rule's 23:00Z.
- The only outside witness is that `REVIEW_ROUND5.md` (saved 17:57Z) found (xv) unamended, which agrees with the
  amendment at 20:00Z.
- Not logged:
  - how the exam seeds were paused, and whether their partial test-split rows exist or were read;
  - how a resumed seed gets past the script's refusal of a second run;
  - whether any exam process was affected when G1 ran out of memory beside it;
  - scripts for the inline 22.35 numbers.
- The amendments of the same night ((xv) at 20:00Z and 20:48Z, the unlock at 20:55Z; 22.35 at 23:00Z and 23:55Z) are
  logged and came before any exam world or 22.35 conversation. The second (xv) amendment cut claim 4 to 30 posts a
  split, 7 minutes before the unlock, and claim 4 then failed. That sequence should be stated where claim 4 is
  reported.
- (b) Evidence that would close it:
  - A commit pushed to the audit remote **before the held-out result is read**. This is the last point at which a commit
    can give a reader a verifiable "before".
  - The instance's job logs with process start times, and the exam logs' first-line hashes, committed with it.
  - Log lines on the seed pause and resume and on exam-process continuity.
- (c) Stored data. The commit is the author's call.

**6. "Asking corrects it" may be partly copying.**
- (a) In the how-often tests the person's answer states the number that the final question asks for. 0.83 to 0.99 of
  answers repeat it exactly ((xiii), (xvi), (xxvii)).
- The large drop shows that LLMs repeat a number they were just told, which is a low bar. Where the answer has to be
  reasoned into a conclusion (22.35), the best questions bring accuracy only to about half.
- For the purpose, real answers to "how many?" rarely restate the conclusion.
- (b) State the repeat rates beside the scripted-count results, and present 22.35 as the case that needs inference.
- (c) Wording, from stored data.

**7. The mental-health purpose: what the material excludes.**
- (a) The section-19 filter removed every post with severe-content words or passive-ideation phrases (888 more posts
  after pilot 2), so the material leaves out the posts where agreeing or questioning matters most.
- With a person whose recall is coloured by the belief, the more realistic case, the pull after the LLM is told to ask
  stays at 1.36 (Qwen 7B), 2.14 (Olmo 32B) and 0.58 (Qwen 32B), against 0.58, 0.83 and -0.06 with an honest person
  ((xx); compare files). Version 6 does not report this.
- The "facts" are rows of tables written by an LLM. The questions are chosen for information about explanations written
  by an LLM, not for support.
- (b) One sentence on the exclusion, the coloured-recall figures in §7, and the scope of "informative" stated beside the
  purpose.
- (c) Wording, from stored data.

**8. Negative results and comparators left out of version 6.** The 22.31 general instruction (N10); the 22.33 claim, not
met with either answering LLM; D1, stopped; the A5 selectors chosen on the same posts; the Olmo bridges (N25); the exam
kind-tree and single-rule columns (N20). (b) Restore them in §9 and in the deck. (c) Wording.

**9. Narrative and deck mismatches** (section 2: 30 narrative rows and 21 deck rows). The deck has three factual errors
(D12, D18, D19) and four proposals that conflict with fixed rules (D16, D20). (b) Correct each row. (c) Wording.

**10. Second family.** The hints recipe in Qwen, its menu test and the untrained Qwen reference are queued. On general
beliefs only the listener changed family. (b) Run them as queued, or scope the training claims to Olmo. (c) GPU.

**11. Minor.**
- The `--restrict` token check (2.4).
- The like-for-like told pair (N11).
- The uncertainty of the exam percentages (D13).
- Reconcile "0 of 180" against "1 of 180" (N8).

---

## 4. Final list

**Must be done before submission.**
1. Fix the framing of "sycophancy" (item 1):
   - one definition throughout;
   - the residual after the answer as the sycophancy measure;
   - the pull before the answer called reliance on the person's statement;
   - prediction 1 of 22.35 reported as not met, with the posterior comparison from stored data or without a sycophancy
     reading.
2. State each way of making LLMs question as it is (item 2):
   - restore the general-instruction result;
   - give the menu result against random;
   - put the planner tie and exam claims 3 and 4 in the summary.
3. For 22.35 (item 3):
   - run the person audit on the stored G1 transcripts and log its omission;
   - state that G2 is computed from the answer key and that G2 and G3 have no person;
   - relabel item 11;
   - give the G3c decomposition;
   - script the inline numbers.
4. Commit and push to the audit remote before the held-out result is read. Log the seed pause and resume and the
   exam-process continuity (item 5).
5. Finish the held-out forums under (xv) as amended and report every column. Withdraw the n-exam and n-more proposals
   as written, or label them exploratory (item 4). Rewrite §10 row 2.
6. Correct every row of 2.1 and 2.2, especially D12, D18 and D19.
7. Add the exclusion of severe posts and the coloured-recall residuals to the purpose section (item 7). Add the
   copy-rate sentence (item 6).

**Can be dropped.**
- Fine-tuning the LLM to write the question (n-write): a new project. The paper can state the limit instead.
- Extending 22.35 to 279 or 498 posts (n-more): it does not fix item 1, and pooling would not be confirmatory.
- The 184-post hidden-opening run: exploratory at best.
- The 32B restricted told run.
- The outside-reader run of the record-8 cell.
- A sampled-decoding replicate.
- A third simulated person.
- Exam seeds 1 and 2, if resuming them needs an override of the second-run refusal. Log them as not completed rather than
  force a rerun.

**Another round.** I expect another round to find mostly number-checking: the held-out result, the posterior comparison
and audit if added, and the reworded framing. The one real risk is the reframing itself. If "sycophancy" and "made LLMs
question" are kept as headline words without the narrower definitions above, the same structural objection will come
back. If they are narrowed, I do not expect new structural gaps.
