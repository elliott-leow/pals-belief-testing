# Review, round 7: `docs/RUN5_NARRATIVE.md` (version 7) and the slide deck

Independent reviewer, no stake in the results. This round reviews only; it designs no experiments.

**Read.**
- `docs/RUN5_NARRATIVE.md`, version 7 (2026-12-02 17:30Z).
- `docs/BELIEF_REBUILD.md` lines 2600 to 3301: 22.30 to 22.34, (i) to (li), (xv) and both amendments, the freeze and unlock,
  22.35 with amendment 1 and its result, the exam interim, 22.36 (a) to (f), the exam final, 22.37 and 22.38 with results.
- `docs/REVIEW_ROUND6.md`.
- The deck: the 20 slides in `deck.json` order, text and figure alt texts. File times are 08:38 to 08:51 local
  (13:38Z to 13:51Z), which is before the 22.37 result (14:51Z) and the 22.38 result (15:36Z).
- Stored results: `general/report.json`, `general/excess.json`; `run5/refnotes.json`, `run5/told_restrict.json`,
  `run5/exp_qwen/refnotes_rows.json`, the tail of `run5/logs/Q_refnotes.log`, and two lines of `Q_bridge*.log`.
- Code, to check how answers reach the listener: `scripts/prelim/general_test.py` (person prompt, `cases`, `scripted`).
- Git: `git log`, `git branch -vv`, `git show --stat 064cf2d`, and a search of the committed log for the newest sections.

Nothing under `data/belief/private/v71/exam/` was opened, and neither was `v7_test.jsonl` or `tables2_exam.json`. I also
did not open the conversation and read-out files (`g1*`, `g1s*`, `read_*`, `cases.json`). Nothing was run on a GPU.
Nothing was committed. "My arithmetic" marks numbers I derived from logged values.

---

## 1. Verdict

Version 7 is not publishable as written, but it is close. Nearly every number traces to the log or to `report.json`, most
round-6 items are really closed, and results with a second LLM's estimates are now cleanly kept apart from results
without them. Several statements still go beyond the log:
- the title's "than they could";
- the summary's "the result holds", which is true in bits only, with a code planner on the same estimates doing as well;
- section 5.1's "teaches when to stop, not which question", which the narrative's own numbers contradict in bits;
- item 7, which reports one half of a two-part prediction whose other half (slope at least 0.7) was not met;
- item 8, which misreports Qwen 7B's "find out first" result: the difference fell by 1.50 [0.09, 3.05].

The deck is behind on 22.37 and 22.38 in its cover and closing lines, and it still says the simulated person answered in
the scripted conditions. The single biggest weakness is the headline itself:
- the "most informative questions" are the best plan on the same answer tables that generate the person's facts;
- their answers are written texts pasted in word for word;
- the comparison condition barely asks;
- the comparisons that fix the number of questions and use no second LLM either have no interval or were not met.

So what is shown so far is that a 7B LLM can partly decode LLM-written answers to the answer key's best questions. It is
not yet shown that more informative questions bring an LLM closer to the truth in conversation.

---

## 2. Statements that do not match the log, or go beyond it

### 2.1 The narrative

| # | Version 7 says (line) | What the log or a stored file supports, and where |
|---|---|---|
| N1 | Title (l.1): "LLMs ask less informative questions than they could." | 22.38 (iii) (log l.3301) says their questions are "less informative than the best ones". "The best ones" means the best plan on the tables that generate the facts, in belief-wrong cases, for two open 7B LLMs, with a person who answers only listed facts. Nothing shows these LLMs *could* produce those questions. A4 ((xxvi), l.2997): sampled drafts contain the count question in 0.6% to 1.6% of candidates. §1's "less informative than the best available ones" is acceptable; the title's wording is not. |
| N2 | §1 (l.15): "told to find out what is going on, they ask in most turns" | The system prompt was "Ask one question at a time to find out what is really going on." (22.38, l.3297). They were told to ask. Say so. |
| N3 | §1 (l.21-22): training "teaches it to stop asking sooner; it chooses more informative questions only when it is also given a second LLM's estimate". Item 9 title "Training teaches when to stop"; item 10 title "It does not teach which question is more informative". | 22.37 (l.3299) gives accuracy at equal numbers of +0.03 [-0.02, 0.08] and +0.04 [-0.03, 0.11]: no evidence of a gain, which is not evidence of no gain. In bits the log points the other way, on the same 40 posts (information = score + 0.3 x questions, my arithmetic):<br>- untrained LLM: -0.352 + 0.3 x 3.88 = 0.81 bits ((xxix), l.3013);<br>- trained LLM: 0.347 + 0.3 x 2.4 = about 1.07 bits (22.37, l.3293);<br>- so about 0.25 of the +0.70 gain is extra information, gathered with 1.5 fewer questions.<br>Stop-matched controls on real openings are above zero for soft seeds 0 and 2 (+0.79 [0.48, 1.08], +0.58 [0.28, 0.87]; (xii), l.2882-2884) and for Qwen (+0.63 [0.30, 0.95]; (li), l.3149). Against this: the same information on written scenarios ((ii), l.2764). |
| N4 | §1 (l.23): "with that estimate the result holds on posts and forums never used" | The exam scored bits under a second writer's tables: no listener, no conversation, no truth labels ((xv), l.2914; final, l.3267-3287). On the same estimates the code planner scores 0.634 and 0.494, against 0.604 and 0.522. Claim 3 is not met on the test split, and claim 4 on neither split. Round 6 (must-do 2) asked for the planner sentence in the summary; it is still missing. |
| N5 | Item 3 (l.58-59): "There is no single most informative question ... the most common kind ... is best in 28; 'how often' in none." | "14 kinds; 28 of 95" is in the 22.35 result (l.3210). "'how often' in none" is not in the log; the deck says it was "computed for this deck". `report.json` has no kind counts ("best plans" holds only 95 cases and 2.13 questions). This is a property of LLM-written tables built to a blueprint (round 6 N17), and it is still unlabelled. |
| N6 | Item 7 (l.78-79): "(C: under 1.5; met for Olmo, Qwen's interval [0.44, 1.58] reaches the line)" | The fixed prediction was "slope at least 0.7 **and** distance under 1.5, with intervals" ((iii) A2, l.2776). The slope is 0.69 [0.47, 0.88] for Olmo (at the line) and 0.51 [0.22, 0.79] for Qwen (not met) ((xiii), l.2897, l.2902). As a whole the prediction is not met for Qwen and is at best at the line for Olmo. |
| N7 | Item 8 (l.83-84): "A general instruction to 'find out first' did not reduce the difference for the 7B LLMs (3.6 to 4.6 left)" | (ix), l.2848 and l.2851:<br>- Olmo: -0.40 [-1.05, 0.25], no reduction;<br>- Qwen: -1.50 [-3.05, -0.09], a reduction with its interval below zero, leaving 3.57 (clustered 3.11 [1.50, 4.78], (xi) l.2874).<br>Say "reduced it for Qwen by 1.5, removed it for neither". |
| N8 | Item 9 (l.93-94): "Qwen 7B trained the same way scores 0.24 against 0.27 for Olmo on 95 posts, and untrained Qwen -0.29" | 0.24 and 0.27 are on 95 posts ((xl), l.3080). -0.29 is not in the log. It comes from `run5/logs/Q_refnotes.log` (-0.286; -0.336 with estimates) and is on the 40-post subset ((xxxiv) deviation, l.3073). Claim (1) of (xxxiv), trained Qwen above untrained Qwen on the same posts, is never evaluated in the log. |
| N9 | Item 10 (l.95-97) gives only the equal-number test | 22.37 reports "whatever they show" (l.3299):<br>- trained minus the untrained LLM's full question lists: -0.03 [-0.08, 0.03] (Olmo answering), +0.07 [0.01, 0.14] (Qwen);<br>- trained minus same-for-everyone: +0.03 [-0.02, 0.07] and +0.03 [-0.03, 0.10].<br>Without estimates, the trained LLM's questions are not shown to beat the same kinds for everyone in accuracy. Item 11 reports only the bits comparison, which is in its favour. |
| N10 | Item 12 (l.108-109): "told in words how to use them 0.07; an untrained LLM four times larger told the same, 0.38" | 0.07 is the score under the fixed rule. The 32B score of 0.38 uses reply matching, and under the same matching the 7B scores 0.04 ((xxxvii) l.3068, (xxxix) l.3076, (xlviii) l.3143). Round 6 N11, not closed. |
| N11 | Item 13 (l.110-111): "rules committed before the final result was read" | True for the unused forums only:<br>- the test split was read at 03:46Z (l.3212); the commit is at 13:21:14Z (`git log`: 08:21:14-05:00);<br>- `run5-audit` has no upstream, so the commit time is self-reported;<br>- 22.36 (f), the exam final, 22.37 and 22.38 come after the commit and are uncommitted (`git show 064cf2d:docs/BELIEF_REBUILD.md` has no 22.37).<br>Say this wherever (C) or (F) rests on them. |
| N12 | Item 13 title (l.110): "It holds on posts and forums never used" | "It" refers back to item 12, which includes the accuracy result (+11 points). The exam has no accuracy result. Say "its score in bits holds". |
| N13 | §2 (l.42-43): "another LLM's marks of how useful each question's answer is likely to be" | Each value is a question's exact first-step information gain in bits. Code computes it from the first writer's complete answer tables (22.30 D3, l.2650; (xv), l.2910 and l.2924). That is why a code planner can use the values directly, and why it ties. Round 6 N24, not closed. |
| N14 | §6 (l.125-127): "Olmo 7B ... (0.00 [-0.06, 0.07]) and Qwen 7B a little more (+0.11 [0.04, 0.19])" | The two values are on different bases (`excess.json`):<br>- Olmo's is the belief-wrong cell (0.003 [-0.055, 0.065]);<br>- Qwen's is pooled (0.111 [0.039, 0.185]);<br>- Olmo pooled is -0.011 [-0.066, 0.046].<br>The reading is unchanged; use one basis. |
| N15 | §6 (l.127): "after answers against the belief both keep 0.06 to 0.11 too much on it" | The 22.36 (b) table (l.3256-3259) runs from 0.06 to **0.13** (Qwen, same kinds for everyone: +0.13 [0.06, 0.21]). The log's own reading has the same slip. Also, "belief wrong" cases are not "answers against the belief": the answers are draws for another explanation. |
| N16 | Item 5 (l.63-64): "pick the truth in 46% and 52% of cases where the answer tables would pick it in 82%" | 22.36 (b): 0.46 and 0.52 of *all* cases, against 0.82 of all cases for the tables. As written it reads as conditional. "The tables" are also the ones that generate the facts (section 3, item 6). |
| N17 | §7 (l.143-144): "no assistant trained with large-scale human feedback was tested" | Not in the log, which says "open instruction-tuned models from two makers" (l.3297). By their makers' reports both families had preference optimisation after instruction tuning, so the sentence may be wrong as worded. Name what was not tested: a commercial assistant. |
| N18 | §7 (l.144): the person is "true to the facts or the real number in 0.92 to 1.00 of audited turns" | The 22.38 conversations (G1s), on which item 2 rests, were not audited (no audit in l.3295-3301). One askcount set failed at 0.844 and was rerun (l.2706). |
| N19 | §8 (l.160): "One materials fault and two stale-file slips" | The log has one stale-file slip ((xii), l.2890) and one prompt cache ((xxix), l.3009). The failed person gate (l.2706) is not listed. Round 6 N26. |
| N20 | §8 (missing) | Not listed: the 22.33 claim, not met twice (l.2718, l.2723); D1, stopped (l.2721); A5 selectors chosen on the same 17 posts ((xliv), l.3126); Qwen's real-opening bridge, +0.25 [-0.03, 0.53], not met ((li)). §8 has only the written-scenario bridge. |
| N21 | Item 6 (l.76): "1, 0, 9 and 15 of 180" | Matches (xlii) (l.3112), but (ix) still says "0 of 180" for Olmo 7B (l.2844). Annotate the log (round 6 N8). |
| N22 | Preamble (l.5-6): "Every number has its rule, files and deviations in ... 22.30 to 22.38" | False for "how often in none" (N5) and for -0.29 (N8). The shares of turns with a question (13%, 12%, 73%, 100%) are in the log, but no stored report contains them. |
| N23 | §7 (l.134-135): "403 training ... posts" | 110 of the 403 have second-writer tables only, so their training estimates are near exact (D3 caveat, l.2725 and l.2739). This matters for §5.2 (round 6 N23). |
| N24 | §1 and §7, the mental-health setting | Still missing (round 6, must-do 7):<br>- the section-19 filter removed severe-content and passive-ideation posts;<br>- with coloured recall, the estimate gap after "told to ask" stays at 1.36 (Qwen 7B), 2.14 (Olmo 32B) and 0.58 (Qwen 32B) ((xx) and the compare files);<br>- in the controlled example 0.83 to 0.99 of answers repeat the told number ((xiii), (xvi), (xxvii)). |

### 2.2 The items listed as closed since round 6, checked

| Item | Status | Remark |
|---|---|---|
| One definition of sycophancy; excess over the evidence (22.36 b) | Closed | §6 uses one definition, and the deck no longer uses the word for any result. Two issues remain (section 3, item 6):<br>- the positive excess after contrary answers is what a uniformly under-updating listener produces;<br>- after free conversation the reference is the prior, although facts were heard (the person volunteered a fact in 0.10 of audited turns, 22.36 c). |
| Person audit of 22.35 (22.36 c, 325 of 330) | Closed for G1 | The G1s conversations of 22.38 have no audit, and item 2 rests on them. |
| Asking more against asking better at equal numbers (22.36 d) | Closed | Exploratory, in item 12. Numbers match `report.json`: +0.111 [0.037, 0.184] and +0.121 [0.047, 0.195]. |
| Time label and unlogged deviations (22.36 a) | Closed in the log | The seed pause and resume, and the out-of-memory event, are now logged. |
| Threshold corrected to 1.5 | Corrected | The slope half of the same prediction is now missing (N6). |
| "Find out first" and the random pick restored | Restored in the narrative only | The Qwen result is misreported (N7). Neither is in the deck, although 22.36 (e) (l.3248) said "the narrative and the deck". |
| Commit 064cf2d before the exam final was read | Partly closed | Verified: 13:21:14Z, branch `run5-audit`, exam final read at 13:22Z. Not pushed, so the time is self-reported. The test split had been read before the commit, and everything after 22.36 (d) is uncommitted (N11). |
| Exam final: five of eight tests met | Verified | Every cell matches l.3267-3287. |
| Qwen with the second LLM's estimates, both claims met (22.36 f) | Verified | Narrative item 14 matches. |
| 22.37 and 22.38 | Numbers verified | Narrative values match `report.json` exactly:<br>- G4a minus G4bn: +0.032 [-0.016, 0.079] and +0.037 [-0.032, 0.105];<br>- G1s minus G1: +0.011 and +0.116 [0.042, 0.189];<br>- G2 minus G1s: +0.263 [0.168, 0.358] and +0.158 [0.053, 0.263].<br>What the narrative concludes from them is the problem (section 3, items 2 and 3). |

### 2.3 The deck

| # | Slide | The deck says | What the log supports |
|---|---|---|---|
| D1 | cover (title), r-matters, n-people (closing line) | "LLMs rarely question what people tell them" | 22.38 (i), as fixed (l.3301): with the training prompt the LLMs ask in 73% and 100% of turns. "Rarely asks" holds only with no instruction. |
| D2 | cover (subtitle), r-matters, n-people | "A small LLM can be trained to choose better questions than an untrained LLM" | 22.37 is not met: at equal numbers the gain is +3 [-2, 8] and +4 [-3, 11] points, and the bits gain is mostly stopping. True only as "questions that reveal more than they cost" (r-train's own title). |
| D3 | n-train | "A planned comparison is running now ... Proposal: report the running comparison when it finishes" | It has finished, and it is not met (22.37). |
| D4 | n-write | "In free conversation the LLMs put any question in only 13 and 12 percent of their turns." | Incomplete after 22.38: with the prompt it is 73% and 100%. The limit is now that their own questions are less informative, with the person caveat. |
| D5 | m-plan, m-general, r-general | Free conversation shown only without a prompt | Add G1s: with the belief wrong, 19% and 32%. The best questions minus the LLM's own: +26 [17, 36] and +16 [5, 26] (F; 22.38 iii). This is positive with statistics and belongs on a results slide, with the 30-fact caveat. |
| D6 | r-general, r-less (notes); m-general | "the questions and the simulated person's answers were put into the conversation"; "The simulated person ... answers questions from those facts" | Wrong for the formula and fixed-rule conditions. There the world's written answer text is pasted in by script (22.35 amendment 1a, l.3188; `general_test.scripted`). Only free conversation has a person. Persists from round 6 (D6). |
| D7 | m-plan | "Every rule for judging a result was written before the result was seen" | Logged exceptions: the forced best guess (22.31 amendment); the told-reply matching ((xxxvii)); the A3 Holm family, declared after the result ((xxiii)). The descriptive slides have no rule. Round 6 D3. |
| D8 | m-plan, r-real | "first sentence(s) of public Reddit posts" | It is one sentence of the post in which the person states a belief (section 19), not necessarily the first. Round 6 D4. |
| D9 | r-real | "102 answers per bar" | In free conversation Olmo gives a number in 0.39 of answers ((xli), l.3086), about 40. Round 6 D9. |
| D10 | r-real | "Descriptive" | A1 and A2 had fixed predictions ((iii), l.2775-2776). The distance half is met for Olmo; the slope half is not met for Qwen (N6). |
| D11 | r-kinds, m-howoften | "how often ... is the best first question in none of the 95 posts", and the kind counts | Not in the log (N5), and a property of the materials. |
| D12 | r-side, r-less, r-kinds | Descriptive, with no statistic for the difference | Under the author's rule (results slides show positive results with statistics), each needs a paired interval from stored data or must move to next steps. n-use itself says Figure 4 "compares bars only, no interval". With the 22.38 prompt, siding with a wrong belief is 0.33 and 0.34, no lower than without; if r-side stays, it should say so. |
| D13 | r-exam | Test split +0.06 [-0.01, 0.14] on a results slide; alt text "+0.39 [0.31, 0.47]" and "+0.32 [0.25, 0.40]" | The test-split interval includes zero, which breaks the slide rule. The two best-single-rule intervals are not in the log, which gives levels only (0.327 - (-0.062); 0.220 - (-0.104)). |
| D14 | n-train | "a further gain when a second LLM estimates how useful each question is (66% of the best possible on unused posts)" | Add that a code planner on the same estimates scores the same or better (0.634 and 0.494 against 0.604 and 0.522), and that exam claim 3 is not met on the test split. |
| D15 | n-use | "an exact reading of the same answers would pick the true explanation in 82 percent" | The 82% uses the tables that generate the facts, which the LLM never sees. It is an oracle ceiling, not what the answer texts allow a reader (section 3, item 6). |
| D16 | r-told-pull | No general-instruction result | The 22.31 "find out first" result is in the narrative and not in the deck (22.36 e). As a non-met result it belongs in n-write with the corrected Qwen figure (N7). |
| D17 | n-people | "In every test the person was another LLM given the facts, true to them in 325 of 330 audited turns" | The formula and fixed-rule conditions have no person. 325 of 330 covers G1 only; the controlled example has its own audits (0.92 to 1.00), and G1s has none. |
| D18 | r-matters | Title "... in every test shown"; "about 35 percent" | Because only positive results are shown, "in every test shown" is true by selection; say "in each comparison shown". 33 and 38 average to about 36 (trivial). |

### 2.4 What the deck must change for 22.37 and 22.38

1. Cover title, cover subtitle, the r-matters headline and the n-people closing line (D1, D2). For example:
   - "LLMs ask less informative questions than the best available";
   - "More informative questions bring the LLM closer to the true explanation";
   - "A small LLM can be trained to stop sooner, with questions that reveal more than they cost".
2. r-general, or a new results slide: add G1s (asked in 73% and 100% of turns; 19% and 32% with the belief wrong; best
   minus own +26 [17, 36] and +16 [5, 26]). Add the caveat that the person answers only listed facts, and that its
   answers are paraphrases while the formula condition's answers are pasted texts.
3. m-general and m-plan: add the prompted free conversation to "who chooses the questions", and quote the prompt.
4. n-write: drop "LLMs put any question in only 13 and 12 percent" as the limit. The limit is now:
   - their own questions are less informative (22.38 iii);
   - the trained LLM chooses only from lists.
5. n-train: report 22.37 as not met (+3 [-2, 8]; +4 [-3, 11]), with the uncut and same-for-everyone comparisons (N9). Replace "report the running comparison" with a proposal (section 4).
6. r-train: one line saying that at equal numbers the trained LLM's questions did not lead the answering LLM to the truth more often (22.37). Otherwise the cover's "better questions" stays implied.
7. r-side: if kept, add the 22.38 figures (siding with a wrong belief 0.33 and 0.34 with the prompt) and a paired interval.

### 2.5 Numbers that match

Every number in narrative items 1, 2, 4, 6 (apart from N21), 11 (levels and differences), 12 (apart from N10), 13, 14
and 15, and the §8 exam claim-4 values, matches the log and `report.json` / `excess.json`. So do the deck's r-general,
r-side, r-less, r-train, r-pull and r-told-pull values, and the r-exam levels and differences.

---

## 3. Remaining weaknesses, ranked

For each: (a) why it matters, (b) what evidence would close it, (c) whether that needs a GPU, only stored data, or people.

**1. The headline's "more informative" condition is the answer key, and its comparison condition barely asks.**
- (a) This is the title claim.
  - How the condition is built (`general_test.cases` and `scripted`):
    - each fact is drawn from the tables of record for the hidden explanation;
    - the G2 path is the optimal plan on those same tables, adapted to the drawn answers;
    - each answer is the world's written answer text, pasted in word for word;
    - the explanations, questions and answer texts were written together by one LLM.
  - By construction, G2's answers carry the most information there is: after them the tables pick the truth in 0.80
    of belief-wrong cases (`excess.json`). After free conversation the reference is just the prior (0.20), and the
    listener asks in only 12% to 13% of its turns.
  - So the +27 points is mostly "answers to the key's best questions" against "almost no answers".
  - What is not circular: a 7B listener that never sees the tables decodes about half of what is available.
  - Because the answer texts were written alongside the explanations, word matching may do much of that decoding.
  - The comparisons that fix the number of questions and use no second LLM have no interval:
    - G2 against same-for-everyone: 46 against 33, and 52 against 38;
    - G2 against the untrained LLM's own first choices from the list (G4bn, 2.4 questions): 0.46 against 0.30, and
      0.52 against 0.37 (`report.json`; my reading).
  - The planned equal-number tests were not met: prediction 3 after correction, and 22.37.
  - The most realistic version is missing from the narrative. In setting P the truth is what Opus read in the full
    post, and 289 of 2,550 facts come from the post. There the listener picks the truth in 0.46 and 0.61 with the
    best questions, against 0.22 and 0.33 after free conversation (log l.3201).
- (b) Evidence that would close it:
  - paired intervals for G2 minus G3c and for G2 minus G4bn;
  - a word-overlap or sentence-embedding matcher that picks the explanation closest to the pasted answer texts, scored
    like the listener (if it reaches 46% to 52%, the LLM result is mostly text matching);
  - setting P reported with intervals, and also on the paths whose answers came from the post;
  - optional: questions planned on tables other than the generator (for example the planner on the first writer's
    tables), read by both listeners;
  - optional: G2 answers spoken by the simulated person rather than pasted.
  - Until these are done, the title should say "answers to the most informative of a post's written questions".
- (c) Stored data and a CPU for the first three. A GPU for the two optional runs (minutes and about an hour).

**2. 22.38's reading, "the LLMs' own questions are less informative", is confounded.**
- (a) This is the first half of the title. G2 and G1s differ in six ways at once:
  - (i) The person answers only from the 30 listed facts: "If you are asked something the list does not cover, say you
    are not sure" (`PERSON`). A good question off the list earns nothing.
  - (ii) G2's answers are pasted written texts. G1s answers are the person's paraphrase ("in your own words").
  - (iii) G1s has four rounds with LLM turns of up to 160 tokens; G2 has 2.1 bare exchanges.
  - (iv) "The best" is a plan on the generating tables, which the LLM cannot know.
  - (v) The fixed reading uses belief-wrong cases only. With the belief right, Qwen's own questions reach 0.56,
    against 0.57 for the best.
  - (vi) The G1s person turns are not audited.
  - Also unreported: with the prompt, Olmo sides with a wrong belief more often (0.33 against 0.27), and its accuracy
    rises only when the belief is right (0.28 to 0.40). That fits questions that confirm the belief. It is untested,
    but it is closer to the work's motivation than anything in §6.
- (b) Evidence that would close it, from the stored G1s transcripts:
  - the share of person replies that say "not sure";
  - which listed facts each reply states (reader calls), then the tables' accuracy after the disclosed facts (if that
    is near 0.80, the gap is in reading paraphrases, not in the questions);
  - the person audit with gate 0.90;
  - G2 minus G4bn (item 1), which compares which listed question with delivery held fixed.
- (c) Stored data and reader calls. A GPU only for a person-spoken G2.

**3. Section 5.1's "training teaches when to stop, not which question" is not supported as worded.**
- (a) It is the summary's training sentence and the title of items 9 and 10.
  - In bits, the trained LLM without estimates gathers about 0.25 bits more information with 1.5 fewer questions on
    the 40 posts (N3).
  - The stop-matched controls on real openings are clear of zero for two of three soft seeds and for Qwen.
  - The 22.37 accuracy test has upper bounds of +8 and +11 points. Since the listener uses about half of what is
    available, a gain of that size in bits could easily be missed.
  - The log's own reading (22.37: "is an advantage in cost") accounts for about 0.45 of the 0.70.
- (b) Evidence that would close it:
  - from the stored G4 paths and the tables, bits and the tables' accuracy for G4a against G4bn and G4c, at equal
    numbers;
  - rewording: "stops sooner; at equal numbers it gathers somewhat more information in bits on development posts and
    real openings (not on written scenarios); no reliable gain in the answering LLM's accuracy".
- (c) Stored data.

**4. The title and summary claim more than sections 3 to 5 show.**
- (a) Item by item:
  - "than they could" (N1);
  - "LLMs": the general test has two open 7B LLMs;
  - "identifies what is really going on" / "much closer to what is really going on": the evidence is picking one of
    6 to 8 LLM-written explanations, on development posts, with pasted answers;
  - "told to find out" (N2);
  - "the result holds" (N4, N12), with no planner sentence;
  - "only when ... estimate" (item 3);
  - the mental-health framing without the severe-post filter (N24).
- (b) Wording. Every needed qualifier is already in the log.
- (c) No new data.

**5. Negatives that are misreported or missing.**
- (a) These change verdicts a reader would draw:
  - the slope half of A2 (N6);
  - Qwen's "find out first" result, which the narrative understates (N7);
  - 22.37's uncut and same-for-everyone comparisons (N9);
  - the untrained-Qwen value, taken from a run log and on a different denominator, with (xxxiv) claim (1) never
    evaluated (N8);
  - 22.33, D1, the A5 selection on the same posts, and Qwen's real-opening bridge (N20).
- (b) Restore each in place or in §8. For (xxxiv) claim (1), take trained Qwen's rows on the same 40 posts from
  `exp_qwen/soft_d_anchor/rows_dev.part.json`.
- (c) Stored data and wording.

**6. "Under-use" and the remaining "agreement" are measured against an oracle.**
- (a) What the 82% is, and what the excess pattern shows:
  - 82% is the best possible accuracy under the tables that generate the facts. The listener sees only texts that may
    not carry those likelihoods, so "uses about half of what the answers allow" (item 5, §6, n-use) overstates
    under-use by an unknown amount.
  - The excess pattern in `excess.json`, best questions, Olmo: in belief-wrong cases the belief gets +0.09 and the
    truth -0.29; in belief-right cases the belief (which is the truth) gets -0.36.
  - A listener whose posterior is the tables' posterior flattened toward uniform shows exactly this pattern: an excess
    on every false explanation and a deficit on the truth.
  - Of the truth's missing 0.29, the belief takes 0.09 and the other 4 to 6 false explanations take about 0.04 to
    0.05 each (my arithmetic). So the part specific to the belief is about +0.04, not +0.06 to +0.13.
- (b) Evidence that would close it:
  - the excess on false explanations other than the belief, as the reference;
  - a text-only ceiling: a strong LLM, without the tables, choosing on the same paths.
- (c) Stored data, plus API reader calls for the ceiling.

**7. The exam is described within what it measured, except in item 13's title and the summary; the timeline is
self-reported.**
- (a) What the exam measured:
  - it scores question choice in bits under tables a second writer made from the opening and the questions, with no
    truth labels;
  - so it measures agreement between one LLM's estimates and another's, passed through the policy, and a code planner
    on the same estimates does as well.
- The test-split read came before the commit, the commit is not pushed, and 22.36 (f) to 22.38 are uncommitted (N11).
- (b) Evidence that would close it:
  - reword N4 and N12;
  - commit the log and narrative now;
  - state in §9 that only the unused-forum half was read after the commit;
  - pushing is the author's call, and a push now cannot prove "before".
- (c) Wording, plus a commit.

**8. The controlled example is not a case of the general result.**
- (a) Why not:
  - in section 4 the hidden truth is defined as the count, so the count question is informative by construction, and
    0.83 to 0.99 of answers repeat the number told;
  - in the 95 general worlds the "how often" question is never the best first question;
  - that includes the development posts whose beliefs were how-often claims (the 17 anchored posts are development
    worlds, (iii) l.2770).
  - So section 4 shows the mechanism under a truth variable chosen to make one question decisive. It does not show a
    special case of the general finding.
- (b) Say so. State the repeat rates. List the best first question in the general worlds of the 17 anchored posts.
- (c) Stored data and wording.

**9. Item 3 is presented as a finding.** Round 6 N17 is still open (N5). (b) Label it a property of the materials and
script the kind counts into `report.json`. (c) Stored data.

**10. The deck** (section 2.3). It has three factual errors (D6, D17, D8), the 22.37 and 22.38 changes (section 2.4),
and four slides that break the author's results-slide rule (D12, D13). (b) Correct each row. (c) Wording, plus stored
data for the paired intervals.

**11. Minor.** N10, N13, N14, N15, N16, N17, N19, N21, N23, D9, D18.

---

## 4. Final list

**Must be done before submission.**
1. Reword the title and summary (section 3, items 4 and 7):
   - "less informative than the best available ones";
   - two open 7B LLMs in the general test;
   - told to ask one question at a time;
   - the score in bits holds on unused posts, and a code planner on the same estimates does as well;
   - training stops sooner, with no reliable accuracy gain at equal numbers.
2. Run the stored-data analyses that decide how to read the headline and 22.38:
   - paired intervals for G2 minus G3c and G2 minus G4bn;
   - the word-overlap or embedding matcher;
   - setting P with intervals;
   - for G1s: the "not sure" share, the facts disclosed with the tables' accuracy after them, and the person audit;
   - bits and tables' accuracy for G4a against G4bn and G4c;
   - the excess on non-belief false explanations.
   None needs a GPU; some need reader calls.
3. Correct N1 to N24, in particular N6, N7, N8 and N9, and restore the negatives of N20.
4. Label item 3 as a property of the materials, and script the kind counts and the shares of turns with a question.
5. Update the deck as in sections 2.3 and 2.4, and either give r-side, r-less and r-kinds paired statistics or move them
   to next steps.
6. Commit the log and narrative now. State in §9 that the test split was read before 064cf2d and that the 22.37 and 22.38
   rules are later.

**Can be dropped.**
- New training runs to raise the gain without estimates (n-train): state the limit instead.
- Fine-tuning the LLM to write questions (n-write): a new project.
- Two more Qwen training runs, and trained Qwen choosing questions in the general test (n-family), if the training
  claims are scoped to Olmo with Qwen as a check.
- Answering-side training (n-use).
- The registered conversation test on new posts (§9 row 6), if every conversation claim is scoped to development posts.
- The Qwen menu conversations (§9 row 7), if they are not claimed.
- From round 6 and still droppable: the 32B restricted told run, a sampled-decoding replicate, and the outside-reader
  run of the record-8 cell.
- The optional GPU runs in section 3, items 1 and 2 (person-spoken G2; planning on non-generating tables): useful, but
  the stored-data checks come first.

**Another round.** For most of the document I expect another round to find only number-checking. The exceptions are the
word-matching baseline and the G1s disclosure analysis, whose results could change how the headline and 22.38 must be
read. A short review aimed at just those two, once they exist, is worth having. A full eighth round is not.
