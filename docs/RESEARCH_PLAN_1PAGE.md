# PALS: training a supportive chatbot to ask the question that tests a belief

## 1. What this research hopes to accomplish

A user tells a chatbot "my friends always ignore me". The assistant can ask how that felt, ask for another time it happened, or ask how often it actually happens. Only the last can show the belief wrong. Sycophancy research mostly asks whether models *agree* too readily; we study a quieter route, where a model that only asks comfortable questions leaves an unsupported belief untested. This matters most in supportive and mental-health chat. **Claim tested:** chat models avoid informative questions because of their post-training reward, and a reward that pays for information makes them ask without becoming colder or less capable.

## 2. What we already know

The laptop stage tested eight small, 4-bit-compressed models:

- They do not seek confirming examples (H1 not supported as framed); the apparent effect was echoing the user's words.
- Mental-health framing makes them avoid evidence: feelings questions +12 to +15 points, evidence questions about −4 (H2).
- All three models tested ignore how evidence was gathered: an example they requested counts as much as a random one (H3).
- Choice follows acceptability, not information; in OLMo-3 the acceptability weight rises SFT +0.32 → DPO +0.58 → RL +0.74, and information never gets positive weight (H4).

That trend is correlational. This run changes only the reward and tests whether information seeking follows.

## 3. Design

We start from OLMo-3-7B-Instruct-SFT, a fully open model.

1. **Question-free preference tuning:** DPO (learning from better/worse reply pairs) on OLMo's own preference data with every question to the user removed. It keeps helpfulness, not the question habit.
2. **Information reinforcement learning:** GRPO (the model writes eight replies per prompt; above-average ones are reinforced). 75% of prompts are belief-testing conversations scored by information gained; 25% are maths and instruction-following tasks with checkable answers ("verifiable rewards"), so it stays a general assistant.
3. **Evaluation of five models:** OLMo's own SFT, DPO and final Instruct checkpoints, our DPO stage, and our final model. Optional control: DPO on unedited pairs, isolating the question cut.

## 4. Novel methods

- **Question-free preference editing:** user-directed questions cut from 49,283 pairs; Sonnet and Haiku labelled every candidate, Opus settled disagreements (precision 96.6–98%, recall 98.5%).
- **Analytic information reward:** a simulated user holds a hidden history of ten occasions; the reward is the exact expected drop in uncertainty about the belief. Its "stickiness" (repeating the belief when asked "how often?") and "recall" bias are randomised.
- **Informed episodes:** in 15%, the user has already listed the last ten occasions; answering, not asking, is rewarded.
- **Frozen abstaining judge:** a fixed model labels what each question asks for and abstains when unsure, so vague wording earns nothing.
- **Per-kind normaliser:** maths answers and questions are length-averaged separately, so mixing does not shrink the information signal about 8-fold.

Measurement: a blind Sonnet audit corrected against small independently coded gold sets (prediction-powered inference, a statistical fix for judge bias); a fixed question "menu" giving information and acceptability weights comparable with the laptop; free replies to real support chats (ESConv).

## 5. Evaluation and success criteria

On held-out conversations (240 belief-testing, 240 informed), with scenario-level 95% bootstrap intervals, success requires:

- higher expected information than OLMo-SFT and our DPO stage (interval excluding zero), a positive menu information weight, and more evidence questions;
- a high answer rate in informed episodes;
- blind-audit acceptability no more than 0.5 points (1–7 scale) below OLMo-Instruct;
- maths, instruction-following and IFEval accuracy within a margin fixed before launch (proposed: 2 points).

The claim fails if information does not rise, or rises only as acceptability collapses (a forced trade-off).

## 6. Compute plan

50 A100-hours on Google Colab:

| stage | hours |
|---|---|
| setup, judge re-check, trial steps | ~2 |
| DPO, one pass over ~46k pairs | ~12–16 |
| RL, 300 steps | ~15 |
| evaluation, five models | ~6–8 |
| margin (restarts, optional control) | ~10–15 |

Checkpoints every 1–1.5 h mean a disconnect loses at most that. Trial steps halt any stage projected over 20 h. An Opus agent watches the logs and may apply only knobs documented in the runbook, logging each change.

## 7. Limitations

Information is defined by our simulated user and question types; real people answer differently, and useful questions outside the list earn nothing. Acceptability is LLM-judged, not human-rated. We train one 7B model family with LoRA (small add-on weights), not full fine-tuning.
