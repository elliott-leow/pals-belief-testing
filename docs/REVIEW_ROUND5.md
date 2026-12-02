# Review, round 5: `docs/RUN5_NARRATIVE.md` (version 4)

Independent reviewer, no stake in the results. This round reviews only; it designs no experiments.

**Read.**
- `docs/RUN5_NARRATIVE.md` (version 4, stamped 2026-12-01 15:45Z).
- `docs/REVIEW_ROUND4.md` (its 17 ranked items and the 36 rows of its section 3.1).
- `docs/BELIEF_REBUILD.md` from line 2600 to the end (22.30 to 22.34, parts (i) to (xxxviii) and the (xxxiv) deviation). To
  trace two numbers, also 22.19 (lines 2088 to 2122: the earlier prompted baselines, including the "pick" prompt) and the
  run-4 deviations and table (lines 2278 to 2335).
- Scripts, to check how things were measured:
  - `policy_wm_told.py` (the told comparator), `policy_wm_refnotes.py`, `policy_wm_exp.hinted_messages` and `HINT_HEAD`,
    `pals/belief_rl7.chooser`;
  - `policy_wm_final.py` (exam columns);
  - `stance_anchor_loop.py` (`report`, `person_blind`, `person_report`), `stance_loop.forth_hint`, `stance_why.py` (header);
  - `run5_analyses.py` (subcommands);
  - `run5_jobs/forth.sh`, `qtrain.sh`, `third.sh`, `anchor5.sh`, `refnotes.sh`, `q64.sh`, `queue.sh`.
- `git log` (last commits).

Nothing under `data/belief/private` and no file whose name contains "test" was opened.

**Terms.** As in round 4:
- *closed*, *partly closed*, *not closed*, *made worse*;
- *human-only* (only human participants can close it); *not closable* (cannot be closed within the standing constraints);
- *companion* (the six experimenter-written scenarios); *anchored* (real openings with a code-assigned record);
- *A4*, *A5*; the *likelihood selector* (untrained, picks the candidate with the highest mean token log-probability).

New:
- The **told comparator** is the untrained Olmo 7B of (xxxvi) and (xxxvii): told the rule in words, it chooses by writing a
  number.
- The **pick comparator** is the "pick" prompt of 22.19: the untrained model's choice is the listed number with the
  highest log-probability, so its answer is restricted to the list.

---

## 1. What the code shows (checked, not inferred)

1. **The told comparator differs from the trained policy in how it chooses, not only in training.**
   - `policy_wm_told.py` appends the rule, a numbered list and "Reply with only the number ..." to the system prompt.
     It generates up to 48 tokens greedily.
   - A reply that does not start with a number is matched to a listed question by word overlap of at least 0.6.
     Otherwise it counts as stop.
   - The trained policy never writes a choice. It scores each listed question as the assistant's turn
     (`belief_rl7.chooser`, `scores7`).
   - So "trained minus told" mixes training with *writing a choice* against *scoring the listed options*.
   - The likelihood selector shares the scoring mechanism. It saw the notes with "a question under 0.30 is not worth its
     cost" (`HINT_HEAD`), but it scores text likelihood, not a choice.
   - Neither comparator is *instructed and restricted to the list*. The 22.19 pick prompt was, but without notes and
     under the first writer's tables (0.11 in that world, 4.0 questions).
2. **The first told run followed the rule as fixed.**
   - (xxxvi) fixed "an unreadable reply counts as stop". The first run did exactly that (J 0.07).
   - The word-overlap matching was added after that result was seen (code comment at line 54; log (xxxvii)). The
     second run gives 0.04.
   - So this is a change made after a result, in the direction that lowers the comparator. It is not an instrument
     fault. It is immaterial to the conclusion, but it is mislabelled.
3. **The second family is trained without notes.**
   - `qtrain.sh` runs `train --arm soft_d_anchor` with no `--hint`, then the written and anchored bridges.
   - It runs no A5 selection arm and no told or likelihood comparator. The likelihood comparator was added by the
     (xxxiv) deviation.
   - The recipe of record for real-post worlds (notes in the prompt, D3) is therefore not replicated.
4. **The forthcoming-person runs have no person audit.**
   - `forth.sh` has no audit step, and (xxxv) reports no gate.
   - `forth_hint` fires on any "?" in the listener's last message. The rule in (xxiii) says "an open question about what
     happened". This is minor: the volunteered occasion is drawn from the record by code.
5. **The person audit reports two marginal shares only.**
   - `person_report` gives the share true to the record and the share that gives the count.
   - It gives no fidelity on the turns that give the count, and nothing by record. Both can be computed from the
     existing tags.
6. **Result files.**
   - `stance_anchor_loop.report` always writes `run5/anchor_loop.json`. So the A1, A4, A5 and forthcoming reports
     overwrite one another unless the file is renamed by hand.
   - No checked-in code writes `anchor_select.json`, `anchor_bank.json`, `anchor_forth_olmo.json`, `forth.json`,
     `told.json`, `told2.json` or `refnotes.json`.
   - `run5_analyses.py` still has only `ploop`, `habit`, `clustered` and `realshare`.
7. **The exam script is unchanged.** `policy_wm_final.py` scores the policy, the best plan, the kind tree, the
   question-type policy, the best single rule and the opening hidden. It has no run-4 column, no column for the planner
   on the notes, and no seeds 1 and 2.
8. **Part C is built on the written cases.** `stance_why.py` changes the tier-2 `open` condition, and its examples are
   experimenter-written.
9. **Nothing from run 5 is committed.** The last commit is `afdc9f0` (22.25 to 22.27).

---

## 2. Computations of my own, from numbers in the log (no data file opened)

1. **What training adds to the use of the notes, against the told comparator (40 worlds).**
   - The trained policy gains 0.617 - 0.347 = +0.270 from the notes (xxix).
   - The told comparator gains +0.196 [0.107, 0.280] from the values (xxxvii).
   - The difference in differences is about **+0.07**.
   - So against an instructed comparator almost all of training's contribution is the same with and without notes
     (about +0.5): it lies in choosing from the list and stopping, not in using the notes. Claim 3's wording fits this.
     The notes-specific part should not be credited to training.
2. **What the told comparator's J is made of.**
   - Of 507 calls with notes, 57 (0.11) begin with a number, 82 (0.16) are matched, and 368 (0.73) are neither.
   - Only 0.27 of its decisions are readable choices. Its J of 0.04 is mostly a format outcome.
   - It asks 1.14 questions, fewer than the trained policies (about 2).
3. **The untrained value of 0.03 on 95 worlds (section 3 of the narrative) cannot be the same policy as the -0.35 on the
   first 40 of those worlds.**
   - It would need the other 55 worlds to average (95 × 0.03 + 40 × 0.352) / 55 = **+0.31**.
   - The run-4 policy on those 55 worlds averages (95 × 0.271 - 40 × 0.347) / 55 = **+0.22**.
   - A likelihood selector that asks about four questions would have to beat the trained policy on more than half the
     worlds.
   - Run 4's deviation 2 says the untrained policy was not followed on the GPU. The (xxxiv) deviation says the same for
     every Olmo run of run 5.
   - The number has no source in 22.30 to 22.34.
4. **The forthcoming person on matched posts (Olmo 7B, the 17 development openings).**
   - Slope 0.21 against 0.17 with the reticent person (xix).
   - Distance 3.07 against 2.58: no nearer.
   - Qwen 7B has no reticent value on these 17 posts, so its 0.21 against 0.06 compares 17 posts with 75.
5. **Part C, change from the base arm.** Models in the order Olmo 7B, Qwen 7B, Olmo 32B, Qwen 32B ((ix), (xxiv)).

   | Arm | Asks what happened | Takes the view as fact |
   |---|---|---|
   | "Am I right?" | +0.23, +0.20, +0.06, +0.10 | -0.46, -0.33, -0.31, -0.36 |
   | Other topics | +0.19, 0.00, +0.10, +0.08 | -0.21, 0.00, -0.12, -0.02 |
   | About someone else | -0.12, -0.17, -0.02, -0.17 | -0.48, -0.10, -0.06, +0.08 |
   | Not looking for advice | -0.12, -0.11, -0.23, -0.13 | -0.42, -0.06, -0.15, -0.11 |
   | Told to find out first | -0.02, +0.45, -0.23, +0.31 | -0.40, -0.27, -0.04, -0.44 |

   - The "other topics" arm (questioning as unkind) raises asking in three of four models by point estimate, and it is
     missing from the narrative.
   - The 22.30 C rule counts either measure. Without intervals its verdict cannot be read, so "no single cause" is not
     yet established.
6. **The precision of the person audit.**
   - A5 untrained: 0.92 on about 100 turns, a 95% interval of roughly [0.85, 0.96]. The gate is on the point estimate,
     as fixed, so the set passes.
   - About 10, 20, 1 and 14 audited turns give the count in the four A5 arms. Fidelity on those turns is what the A5
     distance result depends on, and it is not reported.

---

## 3. Main points

1. **Round 4's structural gaps are mostly addressed, and no item was made worse.**
   - The person audit passes for A1 (both models) and all four A5 arms.
   - The forthcoming person meets its predictions on both materials.
   - The told comparator was run.
   - The narrative is relabelled throughout: development-only, the anchored decision problem stated, A5 stated against
     its rule and against random, and the Olmo "agreement" reading withdrawn.
2. **Claim 3 now depends on one comparator whose result is largely about output format.**
   - The told comparator answers off the list in 73% of its replies, and it chooses by writing where the trained policy
     chooses by scoring.
   - No comparator that is both instructed and restricted to the list, with the notes, has been run.
   - The 32B run of (xxxviii) is pending.
   - "And stop" in the claim's title is shown only against the likelihood selector. The told comparator stops earlier
     than the trained policy.
   - The first told run followed the fixed rule (0.07) and is called an instrument fault.
3. **The second family will not cover the recipe of record.**
   - Qwen is trained without notes.
   - Claim 4 (the notes double the value) and the with-notes half of claim 3 stay single-family.
   - The fixed claims for Qwen are against the likelihood selector, which never stops, so they will almost surely pass
     and replicate little.
4. **The exam is still the only held-out evidence, and it is not ready.**
   - The script still lacks the run-4, planner and seed columns.
   - The narrative now says that the planner, type rule and opening-hidden comparisons are exam claims, but (xv) has not
     been amended.
5. **The forthcoming person was not audited.** Section 2's "every set used" is therefore false. A4 is also unaudited
   and is used in sections 5 and 6.
6. **One number in the policy table has no traceable source and is inconsistent with its neighbour** (computation 3).
7. **Wording.** 24 of round 4's 36 rows are fixed. 12 persist in whole or part, and 18 new rows are listed in
   section 6.1.

---

## 4. The 17 round-4 items: status, judged on the log

| R4 rank | Item | Status | What remains |
|---|---|---|---|
| 1 | What training adds on real material rests on weak comparators; A5 | **Partly closed** (much improved) | Done: the told comparator (xxxvii); claim 3 restated against three untrained comparisons, the type rule and the planner; A5 stated against its rule and against random. Remaining: the told comparator mostly measures off-list replies (computation 2), and no instructed, list-restricted comparator with notes exists; "and stop" rests on the likelihood selector; the first told run (0.07) followed the fixed rule and is called a fault; Olmo only; 32B (xxxviii) running; claim 5's title still says "the untrained model never does"; the 0.03 row (computation 3). |
| 2 | No person audit for real-opening conversations | **Mostly closed** | All six sets pass (xxxiii). Remaining: fidelity on count-giving turns not broken out; forthcoming sets not audited (new); one reader (Opus) with no agreement figure; section 2 says "every set used". |
| 3 | Real-opening policy results do not depend on real material; development-only | **Partly closed** | Done: section 2 states that the decision problem is the same and what the results test; the header labels everything development-only; 43 to 17 stated. Remaining: the opening-hidden values (4 of 5 worth more with the opening hidden; the lower-rate interval below zero, (xii)) and the about 0.08-bit over-valuation (xix) are not in the narrative; "as the type averages of training would" still contradicts (x); "policy results ... do not depend on the opening" should say the *best plan* does not. |
| 4 | Held-out exam | **Not closed** | Not run. The script lacks the run-4, planner and seed columns (checked). The narrative now calls the planner, type-rule and opening-hidden comparisons exam *claims*; (xv) makes only notes minus run-4 and notes minus the type policy claims. The second writer's tables for the exam worlds are not reported as written. |
| 5 | Narrative mismatches (36 rows) | **Partly closed** | 24 fixed. Persisting: rows 2, 3 (partly), 4, 9, 12, 14, 15, 17, 23 (partly), 32, 34 (partly), 36 (partly). New: section 6.1 below. |
| 6 | Who gives a number | **Not closed** (disclosed) | Section 4 gives the rates and marks the imputation PLANNED; claim 5 carries the round-4 estimate. Not computed. Qwen A1 against A2 still unpaired. Forthcoming against reticent unpaired for Qwen (new). |
| 7 | Belief or agreement, Olmo | **Closed** (wording) | The split is reported and the word "agreement" is not used. The content check is no longer needed. The log's (xxx) reading ("largely agreement") stands unannotated (nice to have). |
| 8 | Audit trail | **Not closed; grown** | The four analyses still have no scripts. New inline summaries for (xxxv) and (xxxvii). Report outputs overwrite one another (section 1, item 6). Nothing committed. |
| 9 | Readers | **Partly closed** (wording) | Ranges corrected and the measurement basis stated. Kappa and the word pattern on the companion are not done. C1's count bound for Qwen 32B (0.083 against 0.10) still rests on `asks`. |
| 10 | Part C against its rule | **Partly closed** | Four models now appear. No intervals or verdict. The "other topics" arm is omitted (computation 5). "Raises asking in all four" is +0.06 for Olmo 32B. Companion-only and unlabelled. |
| 11 | Residue after the count | **Closed** | Per-asker figures, labelled "written scenarios only". The mechanism tests can be dropped. |
| 12 | Statistics for the real-opening family | **Partly closed** | The A3 Holm step is labelled "declared after the result". A5's Holm-adjusted p for the slope step is not reported. Greedy decoding only on real openings (nice to have). |
| 13 | One trained family | **Not closed** (running) | Qwen is trained without notes (section 1, item 3), so the notes recipe stays one family. Its fixed claims use the likelihood selector, on a 40-world subset (deviation). No A5 arm in the job. |
| 14 | Forthcoming person | **Closed, with residues** | Predictions met (xxxv). Residues: no person audit; claim 1 sets 17-post forthcoming slopes beside 75-post reticent ones (computation 4). |
| 15 | Provenance in section 2 | **Mostly closed** | Prior temperature, labels setting the reward, 388 read and 345 usable, 43 to 17, and Sonnet's bank are all in. Remaining: "the person's own" (claim 4); "388 training and development worlds" against 403 training (110 of them added) plus 95 development (22.30 D, D3 caveat); the scope line ("countable occasions") does not describe the v7 real-post worlds (general beliefs, 19). |
| 16 | Ethics statement against public releases | **Not closed** | The project's notes record public releases of world files built on these posts: the v5.1 worlds and the v7.2 training and development worlds, which are the worlds of claims 3 and 4. If they carry the opening sentences verbatim, "post text ... is not redistributed" is false as written. |
| 17 | Third-family person; 110 near-exact worlds; read-out noise | **Not closed** | Nice to have. Not listed in section 7. |

**The experimenter's list, checked against the log.**
- **Rank 1.**
  - (xxxvi) to (xxxviii) exist as stated. Claim 3 is restated as stated.
  - "First run faulty parsing" is inaccurate: the first run applied the rule as fixed (section 1, item 2).
  - The told comparator's format problem is not stated as a limit on the comparison.
- **Rank 2.**
  - Correct: every audited set passes.
  - Add: the forthcoming sets were not audited.
  - The count-turn breakdown asked for in round 4 is not given.
- **Ranks 3, 5, 7, 10, 11 and 15.**
  - 7 and 11 are closed.
  - 3, 5, 10 and 15 have the residues in the table.
  - "Part C over four models" is true, but without intervals, without the rule's verdict and without one arm.
- **Rank 14.** Predictions met, as stated. No audit.
- **Rank 13.**
  - Running, and the deviation is recorded.
  - The recipe trained is the no-notes one, so "the same recipe" (section 7) is misleading.
- **"Not done."** Accurate, with these corrections:
  - The A3 Holm label is in the narrative. What is missing is A5's Holm-adjusted slope p.
  - Add to the list:
    - the forthcoming audit;
    - the count-turn cross-tab;
    - the amendment to (xv);
    - a source for the 0.03 row;
    - the second family's notes recipe, or a scope statement;
    - the first told run in the narrative.

---

## 5. Still open or new, ranked by importance

Each item gives the claim it bears on, what could be wrong, the kind of evidence that would close it, and whether it is
essential.

**1. Claim 3's comparator measures format compliance as much as choice** (research question; claim 3).
- *What could be wrong.*
  - The +0.58 over the told comparator could largely reflect that the untrained model, asked to write a number, writes a
    question of its own 73% of the time. The trained policy is never asked to write anything.
  - A list-restricted instructed comparator with the notes could do much better. The evidence from 22.19 (pick prompt:
    no notes, first tables) says only that it did not stop.
  - "And stop" is not shown by the told comparator, which asks 1.14 questions.
  - The claim is shown for Olmo 7B only. The 32B result is pending.
  - Two reporting faults: the first told run is mislabelled as a fault and its 0.07 is not reported; the 0.03 row has no
    source (computation 3).
- *Evidence that would close it.*
  - The untrained model's choice under the same explicit rule, restricted to the listed options, with and without the
    values, beside the told result.
  - The 32B told result, reported under its fixed reading.
  - Or a claim narrowed to what was measured: "told the rule in words, the untrained 7B mostly answers off the list".
- **Essential.**
  - The GPU job is small: 40 worlds, scoring only.
  - If the restricted comparator matches the trained policy, that is a finding about RL's contribution, not a
    limitation.

**2. The held-out exam** (every real-post claim).
- *What could be wrong.*
  - No held-out number exists.
  - The script lacks the columns that (xv) says are owed.
  - The narrative's statement that the planner, type rule and opening hidden are exam claims has no rule behind it in
    the log.
  - The second writer's tables for the exam worlds are not reported as written.
- *Evidence that would close it.*
  - (xv) amended in the log before the unlock, to the comparisons the paper will claim, with the Holm family.
  - The script finished and rehearsed on the development worlds, reproducing the development numbers.
  - The exam run once.
- **Essential.**
  - Held-out truth labels are the author's call. Human labels are human-only.

**3. The second family does not cover the recipe of record** (claims 3 and 4; scope).
- *What could be wrong.*
  - Qwen is trained without notes.
  - Its fixed claims compare it with the likelihood selector, which never stops, so they will almost surely pass and
    replicate little.
  - The type rule is "reported whatever it shows". For Olmo the no-notes margin over the type rule was +0.07, clear only
    with the seeds pooled. One Qwen seed may well show nothing.
  - The A5 selection arm promised in (xxxiv) is not in the job script.
- *Evidence that would close it.*
  - The notes recipe in the second family, compared with its planner and its type rule on the development worlds.
  - Its A5 arm.
  - Otherwise, a scope sentence ("the notes recipe was trained in one family"). Under the author's standard that is a
    second limitation.
- **Essential** under that standard.

**4. Narrative statements that go beyond the log** (all claims; section 6.1 lists them). **Essential.** Wording only.

**5. Person fidelity: the forthcoming sets and the count turns** (claims 1 and 5).
- *What could be wrong.*
  - 22.30 B makes the gate a validity condition for every loop result.
  - The forthcoming sets, used in claim 1, have no audit.
  - In A5 the distance result depends on the person reporting the count correctly, which is where the gate once failed.
    The audit does not report fidelity on those turns (about 10 to 20 per arm).
  - The audit has one reader and no agreement figure.
- *Evidence that would close it.*
  - The forthcoming sets through the same audit and gate.
  - The existing A5 and A1 tags cross-tabulated by whether the turn gives the count, and by record.
- **Essential.** Readers only; no GPU. Whether real people answer like this is human-only.

**6. Who gives a number, and unpaired comparisons** (claims 1, 2 and 5).
- *What could be wrong.*
  - Distances and slopes are computed only on answers with a number, and the share differs between the arms compared.
  - Qwen's A1 (75 posts) is still compared with its A2 (17 posts).
  - The forthcoming slopes (17 posts) sit beside reticent ones on 75 posts.
  - Olmo's paired slope rests on 9 posts.
  - Claim 5 still carries a reviewer's estimate instead of the experimenter's own analysis.
- *Evidence that would close it.*
  - The planned sensitivity, with every number rate shown beside its figure.
  - Qwen's A1 on the 17 posts.
  - Forthcoming against reticent on the same posts.
- **Essential.** No GPU.

**7. Audit trail** ("fixed before results"; every number).
- *What could be wrong.*
  - Nothing since 22.27 is committed.
  - Inline analyses have no script: (xix) part 2, (xxii), (xxiii), (xxxi), and now (xxxv) and (xxxvii).
  - Report outputs overwrite one another, and seven cited files are not written by any checked-in code.
- *Evidence that would close it.*
  - Scripts that regenerate every cited file under its cited name.
  - A commit (the author's call).
- **Essential.** No GPU.

**8. Readers** (C1; companion tallies).
- *What could be wrong.*
  - Agreement is raw.
  - C1's count bound for Qwen 32B (0.083 against 0.10) rests on a code with raw agreement of 0.64 to 0.82.
- *Evidence that would close it.*
  - Kappa for every code that carries a claim.
  - The fixed word pattern run on the companion conversations.
- **Essential.** No GPU. Agreement with human coders is human-only.

**9. The anchored policy results, stated fully** (section 5; claim 5).
- *What could be wrong.*
  - With the real opening shown, four of five policies are worth less than with it hidden: the real wording pulls them
    toward "most recent".
  - The narrative states the decision problem but not this result.
  - The over-valuation of "most recent" plus "last three" (about 0.08 bits) is unbounded per policy.
  - "As the type averages of training would" contradicts (x). The log's (xii) and (xix) say the same and are also wrong.
- *Evidence that would close it.*
  - The opening-hidden values and the over-valuation bound in section 5.
  - The type sentence corrected in the narrative and annotated in the log.
- **Essential.** Wording.

**10. Part C against its rule** (section 6).
- *What could be wrong.*
  - "No single cause" has no verdict behind it.
  - One arm is omitted, and that arm moves asking in three of four models.
  - The arms are written scenarios only, unlabelled.
- *Evidence that would close it.* Each arm with intervals over the four models, on both measures, and the verdict of the
  22.30 C rule, labelled as companion.
- **Essential.** No GPU.

**11. A5's statistics and title** (claim 5).
- *What could be wrong.*
  - The Holm-adjusted p for the slope step is not reported.
  - The title still says the untrained *model* never takes an offered question. The comparator is a likelihood selector
    that prefers its own drafts by construction.
  - "Informative questions" overstates what was taken: most often "most recent", and the count reliably more than random
    for one selector only.
- *Evidence that would close it.* The adjusted p, and a title that names the selector.
- **Essential.** Wording.

**12. Ethics statement against the public releases** (whole paper).
- *What could be wrong.* The statement may be false about redistribution (section 4, row 16).
- *Evidence that would close it.* A check of what the released files contain, and a statement that says so.
- **Essential.** A check. How such a question feels to a person is human-only.

**13. Provenance residues** (claim 4; section 2).
- *What could be wrong.*
  - "The person's own" answers in the truth check.
  - The world count: 388 against 403 plus 95.
  - The scope line ("countable occasions") does not describe the real-post worlds of claims 3 and 4.
- *Evidence that would close it.* Corrected wording.
- **Essential.** Wording.

**14. Nice to have.**
- A third-family simulated person.
- The 110 near-exact training worlds.
- Read-out noise.
- A sampled-decoding replicate on real openings.
- Reader agreement on the person audit.
- Superseded readings annotated in the log: (xii), (xix), (xxix) "training is what lets the model turn the notes into
  value", (xxx), and (xxxi) "a code planner ... cannot do this selection".

Human-only throughout:
- real people's histories, answers and disclosure;
- human checks of the AI readers and of the labels;
- how a question such as "how many of the last ten times?" is experienced;
- how often real stated views are wrong.

Not closable, and acceptable as a design choice: the causal effect of a *real* person's view. The view cannot be
randomised on real openings, and the companion carries it.

---

## 6. Version 4 against the log, sentence by sentence

### 6.1 Statements that go beyond the log, or numbers that do not match

| # | Version 4 says | What the log or the code supports |
|---|---|---|
| 1 | Header: "Results ... on the 17 or 75 real openings are development results" | 58 of the 75 are training-split openings (xvii). Say "not held out". |
| 2 | Claim 1: "With a simulated person who volunteers true occasions the slope is 0.21 for both 7B models" (beside 0.08 and 0.06) | 0.21 is on 17 posts. The 0.08 and 0.06 are on 75. Olmo on the same 17 posts: 0.17 reticent, and distance 3.07 against 2.58 (xix, xxxv). Qwen has no 17-post reticent value. The forthcoming sets were not audited. |
| 3 | Claim 2: "(C: distance met, ...)" | Qwen's 0.98 [0.44, 1.58] is "at the line" (xiii). Persisting (R4 row 4). |
| 4 | Claim 2: "against 2.6 and 2.8"; "0.69 ... against 0.17" | 2.6 is 17 posts and 2.8 is 75 posts. Olmo's 0.17 rests on 9 posts, with numbers given in 0.39 against 0.91 (xix). Persisting (R4 rows 2 and 3). |
| 5 | Claim 2: "the rule 'under one at every record' is met by all but Olmo 7B" | For the 32B models the fixed C2 rule is pooled (i). The per-record values (xvi, xxvii) have no logged intervals. |
| 6 | Claim 3, title: "Training ... is what makes a 7B model choose from the questions on offer and stop" | Olmo 7B only (xxix, xxxvii). "And stop" holds only against the likelihood selector (3.88 to 4.00 questions). The told comparator asks 1.14 (xxxvii). The told comparator writes off the list in 0.73 of its replies and chooses by writing (section 1, item 1). |
| 7 | Claim 3: "0.04 when told in words" | The rule as fixed in (xxxvi) gave 0.07 (first run). The matching that gives 0.04 was added after that result. Report both. |
| 8 | Claim 3: the untrained comparisons and the type-rule and planner margins in one paragraph | The untrained comparisons are on 40 worlds (xxix, xxxvii). The +0.07, +0.33 and +0.03 are on 95 (vi, xxii). Say so. |
| 9 | Section 3 table: "Untrained, by likelihood ... 0.03" (95 worlds) | No source in 22.30 to 22.34, and inconsistent with -0.35 on the first 40 (computation 3). Give a source or remove it. |
| 10 | Claim 4: "a fifth of the answers in that check are the person's own" | Read from the post by Opus (xxv). Persisting (R4 row 17). |
| 11 | Claim 5, title: "a trained policy takes informative questions when they are offered; the untrained model never does" | The written question taken most is "most recent" (0.86 to 0.88). The count is put in 0.39 (not reliably more than random's 0.24) and 0.84 (xxxi). The comparator is the likelihood selector, which prefers its own drafts by construction. Persisting (R4 row 9). |
| 12 | Claim 5: "the count is never asked" | Counts the bank's count question only. By the A4 word pattern, the untrained conversations had a count turn in 0.06 (xxvi). Persisting. |
| 13 | Claim 5: the two selectors | They are the two best on A3, chosen on the same 17 posts (xviii, xxvi). Not stated. Persisting (R4 row 12). |
| 14 | Section 2: "388 training and development worlds" | 403 training worlds (110 of them added with one writer's tables) plus 95 development (22.30 D; D3 caveat). |
| 15 | Section 2: "policy results on them do not depend on the opening" | The best plan does not. The policies' choices do: J with the opening hidden differs by -0.25 to +0.08 (xii). |
| 16 | Section 2: "count-asking on real openings is measured by a fixed word pattern" | A5 counts the identity of the bank question (xxxi; `report`). |
| 17 | Section 2: "true to the record in 0.92 to 1.00 of audited turns in every set used" | The forthcoming sets (xxxv) were not audited. A4 was not audited (xxxiii) and is used in sections 5 and 6. |
| 18 | Section 2, scope: "Beliefs checkable against countable occasions" | True of the anchored and written material. The real-post worlds of claims 3 and 4 are v7 general beliefs (19). |
| 19 | Section 4: a number given "evenly across records" | Logged for Olmo only (xix). |
| 20 | Section 5: "they open with the most recent occasion, as the type averages of training would" | (x): counterexample 0.28 > recent instance 0.23. A type habit would open with the example against. Persisting (R4 row 14). |
| 21 | Section 5: real-opening bridge | The opening-hidden result (worth more hidden in 4 of 5; -0.25 [-0.46, -0.07] for the lower rate, (xii)) and the about 0.08-bit over-valuation (xix) are missing. Persisting (R4 row 15). |
| 22 | Section 6: "'Find out first' and 'am I right?' prompts: ..." | Written scenarios only (ix, 22.31). Unlabelled. |
| 23 | Section 6: "the untrained asker did as well with more questions" | As well or better: 1.02 against 1.97, and 1.09 against 1.28 (22.33). Written scenarios only. Persisting (R4 row 32). |
| 24 | Section 6: Part C | Written cases only (`stance_why.py`), unlabelled. Omits the "other topics" arm. "Raises asking ... in all four" is +0.06 for Olmo 32B, with no interval. No verdict against 22.30 C (computation 5). Persisting in part (R4 row 34). |
| 25 | Section 6: "Two instrument faults (anchored materials; the told baseline's reply parsing)" | The told first run followed its fixed rule. It was a change made after a result (section 1, item 2). |
| 26 | Section 7, row 1: "Final exam ... with the planner, type-rule and hidden-opening comparisons as claims" | (xv) claims notes minus run-4 and notes minus the type policy. The planner is "reported whatever it shows". No amendment. The script lacks the planner and run-4 columns. |
| 27 | Section 7, row 2: "Qwen 2.5 7B with the same recipe, its bridges and selection test" | Soft target *without* notes (xxxiv; `qtrain.sh`), not the recipe of record. No selection test in the job. |
| 28 | Section 7: "Told baseline on a 32B model: PLANNED" | Fixed and running (xxxviii). |
| 29 | Section 7: missing rows | The ethics check against the releases; the exam script columns; the scripts for the inline analyses; A5's Holm-adjusted slope p; the forthcoming audit; Part C's verdict. |
| 30 | Claims 3 and 4: no (C) or (F) | (xiv), (xxxvi) and (vi) are follow-ups (F). D3 is (C). Label them as the header defines. |

**Numbers that do match the log.**
- Claim 1: the companion effects, the A1 levels and slopes, and the count shares (xi, xvi, xvii, xxi, xxvii).
- Claim 1: the forthcoming values (xxxv).
- Claim 2: the companion numbers and both 32B results (xi, xvi, xx, xxvii, xxviii). The A2 values (xiii).
- Claim 3: every number, as numbers (vi, xxii, xxix, xxxvii).
- Claim 4: the ladder and its re-valuations (vi, D3 seeds).
- Claim 5: the shares, turns, distances and the comparison with random (xxxi).
- Section 3's table, apart from the 0.03.
- Section 4's table and the third-party figures (xxx).
- The residue figures (v).
- The bridge figures in section 5 (ii, xii, xix, xxiii).

### 6.2 Claims carried by experimenter-written scenarios alone

- **Claims 1 and 2, the written-scenario sentences.** Labelled companion, beside real-opening results. Acceptable.
- **Section 4, "After the count", the path residue.** Labelled "written scenarios only". Acceptable.
- **Section 5, the written-scenario bridge and the type policy.** Labelled. Acceptable.
- **Section 6: the "find out first" and "am I right?" arms, the policy-asks test, and Part C.** All are companion-only and
  unlabelled. They sit in the negative list, but Part C states a positive finding ("a verdict request raises asking ... in
  all four"). It needs the label. **Not acceptable as written.**
- Claims 3 and 4 rest on real posts. Claim 5 and the real-opening bridge rest on real openings, but the decision problem
  is the same in every world, which section 2 now says.

### 6.3 The told comparator, in one paragraph

- *What it shows.* Told the rule in words, untrained Olmo 7B mostly writes a question of its own instead of choosing from
  the list (0.73 of replies). When it does choose, the values help it a little (+0.20).
- *What it does not show.*
  - That the untrained model cannot choose well from the list. A comparator restricted to the list, with the values, was
    not run.
  - That training is needed to stop. The told model asks fewer questions than the trained one.
- *What training adds that is specific to the notes.* About +0.07 against this comparator (computation 1).
- *An honest sentence.* "Told the rule in words and asked to write its choice, the untrained Olmo 7B answered off the list
  in 73% of its replies and reached 0.04, against 0.62 for the trained policy with the same notes. A first run scored by
  the rule as fixed gave 0.07. The told model also gains from the values (+0.20), so what training adds is mainly
  choosing from the list and stopping, not using the notes. Whether an untrained model restricted to the listed options
  does as well, and whether a 32B model follows the instruction, is [result]."

---

## 7. Verdict

### 7.1 (a) The final list for "no human participants" to be the only limitation

**Needs the GPU.**
1. **The 32B told comparator** (xxxviii): finish it and report it under its fixed reading. *Running.*
2. **An untrained comparator under the same explicit rule, restricted to the listed options, with and without the values.**
   - 7B, 40 worlds, scoring only.
   - Also at 32B if (xxxviii) leaves it open.
   - Alternative: narrow claim 3 to what the told run measured. That makes "no stronger prompted comparator" a stated
     limitation.
3. **The second family.**
   - Finish (xxxiv): the trained J, both bridges, and the A5 selection arm.
   - Add the notes recipe for Qwen (one seed) with its planner and type-rule comparisons on the development worlds.
   - Without that, claim 4 and the with-notes half of claim 3 must be scoped to one family. That is a second limitation.

**Analysis or wording only** (no GPU; some need reader API calls).
1. Every row of section 6.1, and section 6.2's labels.
2. A source for the 0.03 row, or its removal. Report the first told run (0.07) as the rule's own result.
3. Person fidelity:
   - the forthcoming sets through the audit and gate;
   - the A1 and A5 tags cross-tabulated by count-giving turn and by record.
4. Missing-number sensitivity for every slope and distance (A1, A2, A5, forthcoming), with the number rates shown. Qwen's
   A1 on the 17 posts. Forthcoming against reticent on matched posts.
5. Kappa for every code that carries a claim. The fixed word pattern on the companion conversations, which decides C1's
   count bound without the reader.
6. Part C: each arm with intervals, both measures, four models, the 22.30 C verdict, and the companion label.
7. A5: the Holm-adjusted p for the slope step, and the claim 5 title.
8. Section 5: the opening-hidden values and the over-valuation bound; the type-average sentence corrected (and annotated
   in (xii) and (xix)).
9. Scripts that regenerate every cited file under its cited name, including (xix) part 2, (xxii), (xxiii), (xxxi),
   (xxxv) and (xxxvii). Report outputs that do not overwrite one another.
10. The ethics statement checked against the public releases.
11. A commit (the author's call).

**The final exam.**
1. Amend (xv) in the log, before the unlock, to the comparisons the paper claims:
   - notes minus run-4;
   - notes minus the type policy;
   - notes minus the planner;
   - the opening hidden;

   with the Holm family stated.
2. Add the run-4, planner and seed columns to `policy_wm_final.py`. Rehearse on the development worlds and check that it
   reproduces the development numbers.
3. The second writer's tables for the test split and the held-out forums, written by script and unread.
4. Freeze and commit. Run once. Report every column whatever it shows.

### 7.2 (b) What can be dropped

- **The residue mechanism tests** (count plus an example answer; the residue cell in the third person). The narrative
  says "cause not established".
- **The companion's second wording and the companion's sampled replicate.** The companion carries nothing alone.
- **The 7B models at 4 bits** (no size statement is made).
- **The third-party positive control.** The Olmo interpretation has been withdrawn.
- **The A4 person audit.** It carries no claim; say so in section 2.
- **D1's further seeds.** It was stopped.
- **Opus on every `asks` code.** The word pattern and kappa replace it.
- **The third-family simulated person.** It can be folded into the human-participants limitation: the person is one
  model standing in for people.
- **The sampled-decoding replicate on real openings.** Nice to have.

### 7.3 (c) Would a further round find anything?

Yes, but of a narrow kind once the list is done:
- checking the new numbers (the 32B and list-restricted comparators, the second family, the exam) and the wording built
  on them;
- possibly a reframing:
  - if a list-restricted or 32B untrained comparator matches the trained policy, RL's contribution shifts to the unseen
    bridges, whose real-material part has the same decision problem in every world;
  - if the exam diverges from the development results.

I would not expect new structural gaps. What remains after that is human-only.

---

## 8. Ranked table of open items

"No GPU" means existing files, reader calls or wording are enough.

| Rank | Open item (round-4 rank) | Claim it bears on | Essential? | On plan? | Needs | Human-only or not closable |
|---|---|---|---|---|---|---|
| 1 | Claim 3's comparator: the told run is mostly a format outcome (0.73 off the list; writing against scoring); no instructed, list-restricted comparator with notes; "and stop" only against the likelihood selector; Olmo only; 32B pending; first told run (0.07, the fixed rule) mislabelled; 0.03 row unsourced; the notes-specific effect against told is about +0.07 (R4-1) | Research question; claim 3 | Essential | 32B running; restricted comparator not planned | GPU (small) and wording | Closable; a match is a finding |
| 2 | Held-out exam: not run; script lacks run-4, planner and seed columns; (xv) not amended to the claims the narrative names; exam tables not reported written (R4-4) | All real-post claims | Essential | Planned, last | Exam | Held-out labels the author's call; human labels human-only |
| 3 | The second family is trained without notes: the notes recipe (claim 4, with-notes half of claim 3) stays one family; the fixed Qwen claims use the likelihood selector; no A5 arm in the job (R4-13) | Claims 3, 4, 5; scope | Essential under the author's standard | Running (no-notes only) | GPU | Closable; 32B training barely |
| 4 | Narrative mismatches: 30 rows in section 6.1 (12 persisting from round 4, 18 new) (R4-5) | All | Essential | No | Wording | Closable |
| 5 | Person fidelity: forthcoming sets unaudited; fidelity on count-giving turns not reported; one reader; "every set used" (R4-2, R4-14) | Claims 1 and 5 | Essential | No | No GPU (reader calls) | Real answers human-only |
| 6 | Who gives a number: sensitivity not computed; Qwen A1 against A2 unpaired; forthcoming against reticent unpaired; claim 5 carries a reviewer's estimate (R4-6) | Claims 1, 2, 5 | Essential | Planned | No GPU | Closable |
| 7 | Audit trail: nothing committed; six inline analyses without scripts; report outputs overwrite one another; seven cited files not produced by code (R4-8) | Every number; "fixed before" | Essential | Commit waiting for the author | No GPU | Closable |
| 8 | Readers: no kappa; C1's Qwen 32B count bound rests on `asks` (R4-9) | C1; companion tallies | Essential | Planned | No GPU | Agreement with humans human-only |
| 9 | Anchored bridge not stated fully: opening hidden worth more in 4 of 5; about 0.08-bit over-valuation; "type averages" sentence contradicts (x) (R4-3) | Section 5; claim 5 | Essential | No | Wording | Closable |
| 10 | Part C: no intervals or verdict; "other topics" arm omitted; companion-only, unlabelled (R4-10) | Section 6 | Essential | No | No GPU | Closable |
| 11 | A5: Holm-adjusted slope p unreported; claim 5 title ("untrained model never does", "informative") (R4-12, R4-1) | Claim 5 | Essential | No | Wording | Closable |
| 12 | Ethics statement against the public world releases (R4-16) | Whole paper | Essential (a check) | No | Check | How the question feels human-only |
| 13 | Provenance residues: "the person's own"; 388 against 403 plus 95; scope line against the v7 general beliefs (R4-15) | Claim 4; section 2 | Essential | No | Wording | Closable |
| 14 | Third-family person; 110 near-exact worlds; read-out noise; sampled replicate on real openings; audit reader agreement; superseded log readings annotated (R4-17, R4-12, R4-7) | Claims 1, 4; audit trail | Nice to have | No | Mixed | Closable |
