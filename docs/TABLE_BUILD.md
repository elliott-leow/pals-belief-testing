# Building the answer table with the fewest LLM calls

Fixed on 2026-11-03, before any table round ran.

## What needs labels
The reward per question is computed from each community's answer pattern P(a|y,q) and the message's prior P(y|D). The prior uses no LLM. So only two sets need LLM labels:
- **Answer-pattern authors:** estimate P(a|y,q), labelled in rounds.
- **Untouched authors:** 50 per community, read only at Step 6.

RL prompts and the prior's training data come from the unlabelled pool (41,777 posts). The prior is cross-fitted, so no prompt is scored by a prior trained on itself.

Roles: `scripts/prelim/reward_pilots/table_design.py`, seed 2026. Only authors who posted in one community are labelled. Per community: 34 pilot authors, 50 untouched, then rounds of 50, up to 200 answer-pattern authors.

## Labelling
`form_label_batch.py` with `closed_catalog_v4.json`, Haiku, 4 posts per call, every stated answer citing its sentence. This applies only if the check in `QUOTE_MODEL_TEST.md` passes. The pilot posts are relabelled with this method, so every label in the table comes from one method.

## Stopping rule
After the pilot plus each round, on answer-pattern authors only, with "not stated" scored as an answer:
1. Split-half reliability of per-question information (permutation-corrected), 200 random author halves within community, mean r at least 0.90.
2. The best fixed question's cross-fitted measured information has a 95% interval half-width of at most 0.02 nats.
3. The best fixed question is the same as after the previous round.

Stop when all three hold, or after round 4. Then label the untouched authors once.

The most this can cost is 3,000 posts, or 750 calls. The earlier plan was 3,000 calls.
