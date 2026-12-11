# Paper handoff: IJCAI-27 (AI and Health) draft

State as of 2026-12-11. This file tells a paper writer where the current draft is, where each number comes from, which
numbers are still pending, and which wording rules the draft follows.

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

## 2. Pending numbers

`\pend` prints as **<number>** and `\pn` as **<n>**. Every one of them in the current draft is a result of GPU run 6
on Olmo 7B, development tasks. Run 6 is running on the JHU ARCH cluster and stops itself when its queue is empty
(deadline 2026-12-14).

| Run 6 task | Fills in | State on 2026-12-11 23:05Z |
|---|---|---|
| 10 policy trained at 0.05 bits a question, seed 0 | Section 5.1 (trained vs told), Table 1, `fig_choose.tex` (trained line and rows), Conclusion | Trained (1,492 episodes). Scores on the 40 tasks of record are in `results/run6/lam050_olmo7b_dev40/`. Scoring on the other 55 tasks is running. |
| 11 untrained Olmo 7B in bf16, plain and told prompts, 95 tasks | Comparisons in 5.1; replaces the 8-bit laptop trees | Pending |
| 12 belief check of the 0.05 policy | Section 5.3 and the Table 3 caption (JS shift, rank agreement, AUC) | Pending |
| 52 policy trained at 0.3, with its belief check | Second-price rows | Pending |
| 64, 65 seeds 1 and 2 at 0.05 | Seed spread | Pending |
| 72 answering-LLM test (V6) and free replies (V7) | Section 5.2 (free generation, Table 2) | Pending |

The tests of record (Holm family of three on the 40 tasks: trained minus untrained, minus told, minus the
question-type habit fitted on the LLM's own tables) are computed by `scripts/prelim/lam050_cpu.py`, which was fixed
before any result existed (design log 22.42 amendment, 22.45). Paper numbers must come from that script's output, not
from reading the raw score files. It needs task 11's untrained trees, so it cannot be run yet.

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
