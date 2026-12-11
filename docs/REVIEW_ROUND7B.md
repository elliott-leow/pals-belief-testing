# Review, round 7b: the responses to round 7 (22.39) and narrative version 7.1

Independent reviewer. This round reviews only; it designs no experiments.

**Read:**
- `docs/REVIEW_ROUND7.md`;
- `docs/BELIEF_REBUILD.md`: 22.39 to the end (l.3303-3316), plus l.2776, l.2902 and l.3250-3261 to check facts;
- `general/round7.json` and `general/report.json`;
- `scripts/prelim/general_test.py`: searched and diffed only;
- `docs/RUN5_NARRATIVE.md`, version 7.1.

**Not opened:** anything under `private/v71/exam/`, and the transcripts and read-outs (`g1*`, `read_*`, `cases.json`). I used no GPU and committed nothing. "My arithmetic" marks numbers I worked out from stored values.

## 1. Round 7's top five

| # | Item | Status | What closed it, and what is left |
|---|---|---|---|
| 1 | The headline condition is the answer key | Partly closed | **Added:** paired intervals at equal numbers (+13/+14 against same-for-everyone, +16/+15 against the untrained model's own questions; every belief-wrong interval is above zero); the comparison with the LLMs' own prompted questions (+16/+8); setting P with intervals (+24/+28); the matcher; the tables' ceiling. Item 1 now says how the condition is built. **Left:** the plan is still made on the tables that generate the facts, and its answers are still pasted texts. P is not restricted to answers that came from the post. |
| 2 | 22.38 is confounded | Partly closed | **Added:** the "not sure" share (0.06/0.05), siding with the belief, belief-right accuracy, a person audit (323 of 330 turns true, 0.979) and G2 minus G4bn. **Left:** which listed facts the person's replies gave away, and the tables' accuracy after them. Pasted versus paraphrased answers is still confounded, and the matcher result makes this confound matter more. |
| 3 | §5.1, "when to stop, not which question" | Closed in §5.1; open elsewhere | Items 9-10 now say "mainly", split the 0.70 (0.25 information) and give the tables' +0.11 [0.06, 0.16]. §8 bullet 1 still says training without estimates "does not make the LLM choose more informative questions"; §9 row 2 implies the same. |
| 4 | Title and summary | Mostly closed | Now: "told to ask" (quoted), "best available", two 7B LLMs, "score in bits holds ... at the level an exact calculation reaches", and the severe-post filter. The new title adds a claim that has not been tested (section 3). |
| 5 | Negatives misreported or missing | Mostly closed | N6, N7 and N9 are fixed; 22.33, D1 and Qwen's real-opening bridge are restored. **Left:** -0.29 is labelled but is still not in the log; (xxxiv) claim (1) has not been evaluated; the A5 selection on the same 17 posts is not in §8. |

## 2. The word-overlap matcher

**What is right.**
- Every 22.39 (a-iii) number matches `round7.json`: 0.389 [0.321, 0.458]; 0.379 with the belief wrong; 0.342, 0.305, 0.272 and 0.242 for the other conditions; the tables 0.821.
- The log's reading is fair: most of what the listeners get can be had by matching words, so this is not evidence of deep reading. It sits between the two branches the rule fixed in advance.
- "39% against 46% and 52%" is on one basis (pooled) in the log and in §9. Item 1 puts the pooled 39% beside the belief-wrong 45% and 47%; the belief-wrong matcher figure is 38%. This is trivial.

**What is missing.**
- **No paired interval for listener minus matcher.** Olmo's 7 points rest on intervals that overlap ([0.38, 0.53] against [0.32, 0.46]). So it is not shown that either listener does better than the matcher.
- **At equal numbers, the matcher's own advantage is as large as the listeners'** (my arithmetic, no intervals):

  | | vs G3c | vs G4bn |
  |---|---|---|
  | Matcher, pooled | +15 | +12 |
  | Matcher, belief wrong | +15 | +21 |
  | Listeners, pooled | +13/+14 | +16/+15 |

  For that comparison the matcher gets about all of the gain, not "most".
- **The summary's "gets most of that gain" mixes readers.** The matcher was never run on the free conversations (G1/G1s). The sentence compares the matcher after the best answers with the LLMs after free conversation. State the levels instead.
- **The same-writer qualifier is missing.** "Point to the truth" is shown only for answer and explanation texts written by the same LLM. The log says so; item 1 and the summary do not.
- **No script for `round7.json` is saved.** I searched `scripts/` for the file name, its keys and `TfidfVectorizer`. The only hits are older ESConv pilots. So the tie rule ("by order") cannot be checked. If that order puts the belief first, ties favour it when the belief is right. The pooled 0.389 against 0.379 with the belief wrong suggests this effect is small.

## 3. Corrected statements against the log

- **Item 7, second half.** The numbers match (0.69 [0.47, 0.88] and 0.51 [0.22, 0.79], l.2902). The log calls Olmo's slope "at the line"; the narrative says "not met". The narrative is the stricter of the two; make them agree.
- **Item 8.** Matches (ix) and (xi): Qwen's gap fell by 1.5 [0.1, 3.1], leaving 3.6; Olmo -0.40 [-1.05, 0.25].
- **§5.1.** Matches 22.39 (c). The rule named two measures and gave neither priority. One was met (probability +0.11 [0.06, 0.16]) and one was not (accuracy +0.08 [-0.01, 0.17]), so "somewhat" is the right word.
- **Item 2.** It does not cite the G1s audit. The narrative was saved at 18:00:35Z and the audit outputs at 18:02-18:03Z.
- **Title: "which questions get asked matters more than whether".**
  - This is not in the log and was not tested as a comparison.
  - Olmo shows it in the raw numbers: G1s minus G1 is +1 [-6, 8]; G2 minus G1s is +26 [17, 36].
  - For Qwen the two effects are of similar size (+12 [4, 19] and +16 [5, 26]), and the second is confounded with pasted versus paraphrased answers.
  - With answers pasted in both, asking more of the untrained model's questions adds +6 and -4 points (G4b minus G4bn), while better questions add +16 and +15 (G2 minus G4bn). This supports the claim, but it is my arithmetic with no intervals.
- **Summary, "clearly more informative ... only when given estimates".** This holds in bits (+0.28 [0.21, 0.35] on unused posts). It does not hold by the tables at equal numbers, where the two cases are not separated: +0.13 [0.04, 0.21] with estimates; +0.08 [-0.01, 0.17] (accuracy) and +0.11 [0.06, 0.16] (probability on the truth) without. Say that "clearly" refers to bits.

## 4. Numbers in 7.1 that still do not match

- **Preamble:** cites "22.30 to 22.38", but items 1, 2, 4, 10 and §9 now rely on 22.39.
- **Item 3:** "'how often' in none" is not in the log or `report.json` (N5).
- **Item 9:** -0.29 is in neither the log nor a stored report (N8).
- **Item 12:** 0.38 uses reply matching; the 7B scores 0.04 under the same matching (N10).
- **§6:** Qwen's +0.11 [0.04, 0.19] is pooled, beside Olmo's belief-wrong 0.00. Qwen's belief-wrong cell is +0.09 [0.01, 0.18] (N14).
- **§6:** "0.06 to 0.11" should be 0.06 to 0.13; the table at l.3256-3259 runs to 0.13, and the log's own reading has the same slip (N15).
- **Item 5:** still reads as conditional (N16).
- **§8:** "two stale-file slips" should be one slip and one prompt cache (N19).

Every other number that 22.39 touched matches `round7.json` or `report.json`.

**Not a number, but still open:**
- Nothing since 064cf2d is committed.
- File times cannot show that the 22.39 rules came before its numbers: review 17:58:42Z, `round7.json` 17:59:48Z, narrative 18:00:35Z.
- §9 still omits that the test split was read before the commit.

## 5. Limitations other than "no human participants" that an allowed experiment could close

| # | Limitation | Evidence that would close it | Needs |
|---|---|---|---|
| a | 22.38: own questions versus best ones, mixed with paraphrased versus pasted answers | Which listed facts each G1s reply states, the tables' accuracy after them, and the matcher on the G1/G1s transcripts | Stored data; CPU, plus API reader calls or a code matcher. No GPU |
| b | The "most informative" questions are planned on the generating tables, and their pasted texts share words with the explanations | (i) The best plan made on another writer's tables. (ii) The same questions answered by the simulated person in its own words | Tables and matcher on CPU. Listener read-outs: a 7B GPU for minutes, or the laptop MLX back end. (ii): GPU, about an hour |
| c | Listener against matcher; "uses about half" measured against an oracle | Paired intervals; the excess on non-belief explanations; a text-only ceiling (a strong reader without the tables) | CPU, plus API reader calls. No GPU |
| d | Facts come from written tables, not the post | Setting P restricted to the answers taken from the post (289 of 2,550 facts) | Stored read-outs; CPU |
| e | Conversation results only on development posts | A registered replication of items 1-2 on training-split posts that have tables of record, with no trained model taking part (as with the 58 openings already used) | GPU; about the size of 22.35 plus 22.38 |
| f | The title's comparison | A fixed test with intervals of (G2-G1s) against (G1s-G1), and of (G2-G4bn) against (G4b-G4bn) | Stored read-outs; CPU |
| g | Trained against untrained Qwen ((xxxiv) claim 1) | The same 40 posts, from stored rows | CPU |
| h | Second family's menu conversations | Readers on the stored conversations | API; no GPU (already owed) |
| i | The LLM's own written questions are not scored | Map the G1s questions to the 30 listed ones and score them in bits under the tables (evaluation only) | API readers; no GPU |

**Within the rules, but new training runs on a GPU that round 7 already marked droppable:** a question writer trained on a reward that has no LLM in it; a policy that learns the estimates; training the answering side.

**Not closable by an experiment here:** a commercial assistant (needs access; the author's call; API, not GPU); the push; the verbatim sentences.
