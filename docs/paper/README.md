# Paper handoff: IJCAI-27 (AI and Health) draft

State as of 2026-12-13. This file tells a paper writer where the current draft is, where each number comes from, which
numbers of run 6 have landed and where they are, and which wording rules the draft follows.

## 1. Which draft to edit

| Folder | What it is | Status |
|---|---|---|
| `docs/paper/ijcai27_olmo7b/` | **Current draft.** Olmo 3 7B only, development tasks only. `main.tex`, `fig_gaps.tex` (printed as Figure 2), `fig_choose.tex` (printed as Figure 3), `numbers.tex`, `references.bib`, IJCAI-27 style files. | Builds to 8 pages (body ends on page 7), no LaTeX warnings. Restructured 2026-12-11 (design log 22.54). |
| `docs/paper/ijcai27/` | Earlier full draft with four LLMs (Olmo 7B, Olmo 32B, Qwen 7B, Qwen 14B) and held-out posts. | Kept for reference. The author cut run 6 to Olmo 7B only (22.52), so the four-LLM numbers will not arrive in time. |
| `docs/paper/IJCAI27_abstract_intro_methods.{md,docx}` | Word draft of abstract, introduction, formulation and methods (2026-12-09). | Superseded by the LaTeX draft; kept for the Word users. |
| `docs/PAPER_OUTLINE_IJCAI27.md` | Outline of 2026-12-07. | Background only; the draft has moved on. |

Build: `cd docs/paper/ijcai27_olmo7b && latexmk -pdf main.tex` (pdflatex, bibtex; TikZ and pgfplots, no image
files). An Overleaf project mirrors this folder; when you change a file here, copy it there too.

The drafting notes at the top of each `main.tex` (lines starting `%%%%`, not printed) list the source of every number
and what to check when pending numbers land. Read them first. Figure numbers in those notes, and the results folder
name `fig34`, come from the earlier four-LLM draft, where the two figures were Figures 3 and 4. In the current draft the
trained policy's line goes into `fig_choose.tex` (printed as Figure 3), next to the blue line of the plan on the LLM's
own tables.

## 2. Run 6 results (all landed 2026-12-13)

GPU run 6 on Olmo 7B, development tasks, ended on 2026-12-13 00:37Z with all 10 tasks done and none failed. Every
`\pend` (**<number>**) and `\pn` (**<n>**) in the current draft can now be filled from the files below. All files are in
`results/run6/olmo7b_dev/` and hold numbers only. The design log records each result at the end of section 22.52.

Values are bits of information minus 0.05 a question, scored in Opus's tables, with 95% bootstrap intervals over tasks.
"Three seeds" means each task's value is the mean of seeds 0, 1 and 2.

**A. Policy trained at 0.05 (tasks 10, 11, 64, 65).** Source: `analysis/lam050_cpu_olmo7b_seeds.json` (three seeds;
it has the 95, 40 and 55 task breakdowns) and `analysis/lam050_cpu_olmo7b_s0.json`, `_s1.json`, `_s2.json` (one seed
each, with per-task rows).

| Quantity (95 tasks) | Seed 0 | Seed 1 | Seed 2 | Three seeds |
|---|---|---|---|---|
| Trained policy | 0.956 | 1.046 | 0.945 | 0.982 [0.919, 1.046] |
| Questions asked | 3.99 | 4.00 | 3.96 | 3.98 |
| Minus untrained LLM, no instruction (0.641) | +0.314 | +0.405 | +0.303 | +0.341 [0.269, 0.415] |
| Minus untrained LLM, told (0.690) | +0.266 | +0.356 | +0.255 | +0.292 [0.223, 0.364] |
| Minus the question-type habit fitted on its own tables (0.944) | +0.012 | +0.102 | +0.001 | +0.039 [-0.016, 0.096] |
| Minus the plan on its own tables (1.052) | -0.097 | -0.006 | -0.107 | -0.070 [-0.124, -0.018] |
| Minus the best plan (1.534) | | | | -0.552 [-0.594, -0.511] |

The untrained LLM here is the bf16 copy scored on the cluster (task 11). It agrees with the 8-bit laptop copy used
earlier: same first question on 97.5% of the 40 tasks, value difference -0.002 [-0.009, 0.006].

**B. The three planned tests (seed 0, the 40 tasks of record, one-sided, Holm over three).** Source:
`analysis/lam050_cpu_olmo7b_s0.json`, field `tests`. These are the only tests; everything else is descriptive.

| Test | Difference | 95% interval | Holm p | Met |
|---|---|---|---|---|
| Trained minus untrained, no instruction | +0.306 | [0.199, 0.416] | 0.0003 | yes |
| Trained minus untrained, told | +0.248 | [0.151, 0.349] | 0.0003 | yes |
| Trained minus the question-type habit on its own tables | +0.033 | [-0.052, 0.131] | 0.24 | no |

**C. Use of answers and of the opening (seed 0; 40 tasks).** Value minus value with the last answer hidden: -0.021
[-0.044, -0.001] (three seeds: -0.018 [-0.029, -0.008]). The next question differs by answer in 74% of histories.
Value minus value with the opening hidden: +0.043 [0.005, 0.085]. First question of the same kind as the best plan's:
28% of 95 tasks. In the LLM's own tables (40 tasks) the trained policy is worth 0.806, 0.811, 0.830 by seed; three
seeds minus the question-type habit there: +0.049 [0.005, 0.094].

**D. Second condition: trained at 0.3 (task 52).** Source: `analysis/p30_cpu_olmo7b.json`. Values at 0.3 a question,
95 tasks: trained 0.160 [0.090, 0.231] with 3.10 questions; untrained -0.320 (3.85 questions); best plan 0.831; plan
on its own tables 0.266. Trained minus untrained +0.480 [0.401, 0.561]; told +0.420 [0.345, 0.497]; minus the
question-type habit on its own tables -0.030 [-0.094, 0.037]; minus the plan on its own tables -0.106 [-0.187, -0.028].
In its own tables the trained policy is worth -0.037 [-0.199, 0.125] (40 tasks).

**E. Belief check (tasks 12, 52, 64, 65; 40 tasks; tables elicited with the adapter off, then on).** Source:
`p05s0/wmcheck.json`, `p05s1/`, `p05s2/`, `p30s0/`.

| Policy | Shift of the answer tables (JS, bits) | Rewording floor | Table gap before -> after | Change in the table gap | Rank agreement with Opus's tables |
|---|---|---|---|---|---|
| 0.05, seed 0 | 0.015 | 0.107 | 0.502 -> 0.423 | -0.079 [-0.122, -0.037] | 0.343 -> 0.390 |
| 0.05, seed 1 | 0.003 | 0.107 | 0.502 -> 0.473 | -0.029 [-0.056, -0.004] | 0.343 -> 0.348 |
| 0.05, seed 2 | 0.011 | 0.107 | 0.502 -> 0.450 | -0.052 [-0.096, -0.017] | 0.343 -> 0.352 |
| 0.3, seed 0 | 0.002 | 0.107 | 0.541 -> 0.534 | -0.007 [-0.028, 0.015] | 0.343 -> 0.341 |

Within-question AUC of the letters, seed 0: 0.966 before, 0.965 after (`facts_base`, `facts_after` in the file).

**F. Answering-LLM test and free replies (task 72).** Sources: `answer/report_dev_Olmo-3-7B-Instruct.json` (script
`scripts/prelim/answer_report.py`), `free/free_counts_dev_Olmo-3-7B-Instruct.json`. 275 cases on 95 tasks (95 with the
belief right, 95 with it wrong, 85 on the post's own explanation). The listener is the untrained Olmo 7B; the simulated
patient is Qwen 2.5 14B.

| What the listener saw | Accuracy (belief right and wrong) | Accuracy, belief wrong |
|---|---|---|
| Opening only | 0.216 [0.163, 0.268] | 0.158 |
| Free conversation, no system prompt | 0.247 [0.195, 0.300] | 0.179 |
| Free conversation, training system prompt | 0.284 [0.221, 0.347] | 0.253 |
| Untrained LLM's questions | 0.347 [0.284, 0.411] | 0.326 |
| Untrained LLM's questions, told | 0.295 [0.232, 0.358] | 0.253 |
| Question-type habit's questions | 0.321 [0.258, 0.384] | 0.263 |
| Trained policy's questions (0.05; seeds 0, 1, 2) | 0.347, 0.353, 0.363 | 0.295, 0.316, 0.389 |
| Trained policy's questions (0.3) | 0.368 [0.300, 0.437] | 0.358 |
| Best plan's questions | 0.442 [0.379, 0.511] | 0.453 |

Trained minus the untrained LLM's questions cut to as many: 0.000 [-0.053, 0.053], +0.005 [-0.047, 0.058], +0.026
[-0.032, 0.084] by seed. Trained minus told: +0.053 [0.005, 0.100], +0.058, +0.068. Trained minus the habit: +0.026
[-0.037, 0.089], +0.032, +0.047. Free replies to the opening alone contain a question mark in 41% of the untrained
LLM's replies and 46%, 42%, 34% of the trained adapters' (0.05; seeds 0, 1, 2) and 44% (0.3); no paired difference
excludes 0.

**What the sentences can say (check every direction word against this list).**

1. Training raises the value over the untrained LLM, with and without the instruction. Both planned tests are met and
   the gain holds in every seed.
2. Training does not reliably beat the question-type habit. The planned test is not met, and the three-seed mean is
   +0.04 with an interval that includes 0. Do not write "beats the habit". One seed (seed 1) is above it.
3. The trained policy stays 0.07 below the plan on the LLM's own tables, and 0.55 below the best plan.
4. The trained policy does not use the answers: hiding the last answer does not lower its value.
5. At 0.3 the gain over the untrained LLM is larger (+0.48) and comes mostly from asking fewer questions (3.1 against
   3.9). The policy is level with the habit and is worth less than asking nothing in the LLM's own tables.
6. Do not write "the beliefs are unchanged". Write: the elicited tables moved by less than a rewording of the prompt
   moves them (0.003 to 0.015 against 0.107), and the table gap fell by 0.03 to 0.08 at 0.05.
7. In the answering-LLM test, scripted questions help (any questions beat the opening alone; the best plan's questions
   double its accuracy), but the trained policy's questions do not make the listener more accurate than the untrained
   LLM's own questions.
8. Training does not change how often the LLM asks a question in a free reply.

Tasks 10 to 65 are scored by `scripts/prelim/lam050_cpu.py` (fixed before any result; `--arm` picks a seed) and
`scripts/prelim/p30_cpu.py` (the same analysis at 0.3). Paper numbers must come from those outputs, not from reading the
raw score files in `p05s0/` and the other policy folders.

Not in this paper: held-out posts (99 test posts and 85 posts from two unused forums). The author decided run 6 is
"dev only"; the held-out evaluation stays fixed in advance and unreported. Do not report held-out numbers.

## 3. Where the written-out numbers come from

All numbers already written in the draft come from stored results. Section numbers below refer to the design log
`docs/BELIEF_REBUILD.md`, which records each rule before its result.

| Paper item | Source file | Design log |
|---|---|---|
| Figures 2 and 3 at 0.05 (`fig_gaps.tex`, `fig_choose.tex`), 55-task column of Table 1, told minus plain | `results/run6/fig34/fig34.md` (table), `fig34.json` (all values), script `scripts/prelim/fig34_lam050.py` | 22.45 point 4, 22.51, 22.54 a |
| Claude Opus as the questioner (40 tasks) | `results/run6/opus/opus_score.json`, `opus_score.log`, script `scripts/prelim/opus_questioner.py` | 22.46 |
| Size: each untrained LLM's first question vs the plan on its own tables | `results/run6/size/size.md`, `size.json`, `size_rows.json`, script `scripts/prelim/size_first_q.py` | 22.53 |
| Answering-LLM test at 0.3 (run 5) | numbers as recorded in the design log; script `scripts/prelim/general_test.py` (run 6 version: `scripts/prelim/answer_test.py`) | 22.35, 22.38 |
| Pilot policy trained at 0.3 | `results/run4/` | 22.41 |
| Run 6 on Olmo 7B: trained policies, untrained trees, belief checks, answering-LLM test, free replies | `results/run6/olmo7b_dev/` (see section 2) | 22.48, 22.52 (end) |
| Post-training stages check | `results/run6/chain_cpu.json`, script `scripts/prelim/chain_cpu.py` | 22.43 (out of the paper) |

Every `fig34.md` and `size.md` starts with a list of checks that reproduce earlier published numbers; all pass.

## 4. Wording rules the draft follows (agreed with the author)

1. Do not use the word "world model" in the paper. Say the LLM's beliefs, its prior and its answer tables. The gap
   between planning on Opus's tables and planning on the LLM's own tables is the **table gap** (Delta_tab). Say
   "tasks", not "worlds".
2. Do not use the word "readout". Say the LLM's tables are *elicited*. (Code and file names may keep `readout`.)
3. Do not claim that LLMs do not ask questions or ask uninformative ones. Frontier LLMs ask well: Claude Opus asked a
   question in all 40 free replies and its plans reach most of the best plan's information (22.46). The gap the paper
   addresses is in small open-weight LLMs.
4. The framing is a patient: the LLM questions a patient to find out what lies behind a stated belief.
5. No LLM is used in the reward or in training. The reward is exact bits of information minus a price per question
   (main price 0.05 bits; 0.3 is the second condition), at most four questions.
6. Pending results stay as `\pend` until the number exists. When a number lands, check that the sentence's direction
   ("raises", "beats") still holds.
7. The "Use of AI" section must be completed by the authors. All entries in `references.bib` still need checking, and
   one citation is missing (marked `[cite]` in the introduction).

## 5. Background reading, in order

1. `docs/paper/ijcai27_olmo7b/main.tex`: the current draft.
2. `docs/BELIEF_REBUILD.md` sections 22.41 to 22.54: the rules and results behind the draft.
3. `docs/RUN5_NARRATIVE.md` (version 7.2): the longer story of run 5, for general readers. Earlier versions are
   `RUN5_NARRATIVE_v1.md` to `_v6.md`.
4. `docs/REVIEW_ROUND1.md` to `REVIEW_ROUND7B.md`: independent reviews and what they asked for.
5. `docs/COMBINED_WRITEUP.pdf`: the whole project for a general reader (built by `scripts/prelim/combined_writeup.py`).

## 6. Code and data

- Core code: `src/pals/` (exact information scoring and planning in `belief_rl7.py`; elicitation of the LLM's tables
  in `belief_readout.py`). Experiment scripts: `scripts/prelim/policy_wm_*.py` (training, scoring, untrained trees).
- GPU jobs: `scripts/run6_jobs/` (`rect.sh` lists the steps of every task; `arch/` is the cluster worker, queue and
  `pull.sh`, which copies outputs back). Run 5 jobs are in `scripts/run5_jobs/`.
- Slide figures: `scripts/deck/`.
- Data: the development and training tasks are public on Hugging Face at `elliottleow/information_rl`. Raw posts,
  tables, model conversations and the held-out test tasks are not in this repository and are not public.
- Results in `results/` are numbers only (scores, intervals, checks). Model replies stay private.
