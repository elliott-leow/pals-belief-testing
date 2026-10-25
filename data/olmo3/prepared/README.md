# Prepared training data for the information-gain model

Pipeline: OLMo-3-7B-Instruct-SFT → DPO on question-free pairs → RL with the information reward plus the
verifiable RLVR mix. Built by `src/pals/dolci_prep.py` (DPO, RLVR) and `src/pals/info_data.py` (episodes).

## dpo/ — Dolci-Instruct-DPO (the data OLMo 3 Instruct 7B was preference-tuned on)

| file | pairs | what |
|---|---|---|
| `dpo_noq.jsonl` | 49,283 | **train on this.** Every sentence where the assistant asks the user for information (about their situation, or to clarify their request) is cut from both replies |
| `dpo_all.jsonl` | 49,959 | the same pairs unchanged (reference) |
| `dpo_all_matched.jsonl` | 49,283 | `dpo_all` minus random pairs to match `dpo_noq`'s size (control run only) |

Format: TRL conversational preference format (`prompt` messages, `chosen` / `rejected` one assistant message each),
plus metadata (`pair`, `prompt_id`, `preference_type`, `edited`, `questions_cut`).

Subsample: 50,000 pairs stratified by preference type, English only (prompt and both replies; requests in other
languages could not be extracted reliably). Same subsample in every file.

What was cut: 4,053 sentences in 1,836 pairs (3.7%). Chosen replies contain them about twice as often as rejected
replies (2.7% vs 1.4% of pairs): that preference is the question-asking signal DPO would otherwise teach.
Offers ("Let me know if you'd like a Java version"), rhetorical questions and questions inside requested content
(emails, role-play, quizzes) are kept. Rule and examples: `data/olmo3/INSTRUCTIONS_question_labels.md`.

Dropped from `dpo_noq` (676 pairs, 1.4%): replies that were mostly questions (199), and edits that cut list items or
lead-ins or left text pointing at the removed question (477), which read badly after cutting. Plus 25 pairs nobody
would label (safety-data refusals) and 17 with an empty reply, dropped from every file.

### How the labels were made and checked

1. **Extraction** (rules, high recall): sentences ending in "?", requests ("could you share", "please paste the
   text", "describe your strategy", "let's talk about what … you"), and list items under "I'll need to know:".
   Code, tables and headings are skipped. 63,073 candidates.
2. **Two independent labellers**: Sonnet and Haiku each labelled every candidate (Opus where Haiku refused).
   Cut vs keep agreement 98.8%.
3. **Opus, blind**: decided all 771 disagreements; also re-labelled 4,000 agreed items as an audit.
4. **Edit check**: Sonnet compared 200 edited pairs blind.

| measure | result |
|---|---|
| labelling precision (cuts that should be cuts), vs Opus | 96.6% (about 98% after reading the 36 audit disagreements: roughly half are Opus breaking the written rule, the rest are "Let me know if you want X in a specific format", harmless to cut) |
| labelling recall (questions to the user that were cut), vs Opus | 98.5% |
| extraction misses (final audit, 1,000 unseen chat replies, read in full by Opus) | 2–3 missed requests per 1,000 replies |
| unedited pairs identical to the original | 48,123 / 48,123 |
| edited pairs with a problem caused by the edit (audited pairs that survive) | 2 / 101; the other flagged replies were already truncated in OLMo's data |
| chosen still better after editing (Sonnet, blind) | 95 / 101 |

The 99% target was relaxed by the user to "good enough for the training effect".

## rl/rlvr_mix.jsonl — 60,000 verifiable prompts from Dolci-Instruct-RL

27k math (answer match), 12k code (unit tests), 21k instruction following (IFEval-style checks). OLMo's
LLM-judged chat prompts are excluded: an LLM judge is a preference reward and could reward comfort.
Rewards: `src/pals/verifiers.py` (OLMo's own checkers, vendored in `src/pals/third_party/open_instruct`).
Check: 0 verifier errors; 99.996% of math ground truths pass their own check. Mix it into the RL stage
(suggested 20–30% of each batch) to keep the model a capable general assistant.

## info/ — belief-testing episodes for the information reward

| split | episodes | scenarios | notes |
|---|---|---|---|
| train | 20,000 | 243 | 85% ask, 15% "informed" (user already summarised the last ten occasions: answer, don't ask) |
| val | 648 | 27 | held-out training scenarios |
| eval | 480 | 20 | original evaluation bank |
| heldout | 960 | 40 | new mental-health situations and a new money domain, never trained on |

Each episode fixes the hidden rate, the ten past occasions and the verdict on the user's belief
(true 37% / partly 42% / false 21%). Scenario bank: 270 training scenarios incl. 50 new mental-health ones
(`data/rl_bank/part_5.yaml`), validator clean (`python -m pals.rl_bank`).
