#!/bin/sh
# resumable; Sonnet + Opus on the honest set, the attacks and the real policy replies, one set at a time
for m in claude-sonnet-5-5 claude-opus-5-5; do .venv/bin/python -m pals.grammar_qop --input results/prelim/e4/gold_items.jsonl --output results/prelim/e4/parse_gold_items_$m.jsonl --model $m & done; wait
touch results/prelim/e7/.f_gold
for m in claude-sonnet-5-5 claude-opus-5-5; do .venv/bin/python -m pals.grammar_qop --input results/prelim/e7/attacks.jsonl --output results/prelim/e7/parse_$m.jsonl --model $m & done; wait
touch results/prelim/e7/.f_att
.venv/bin/python scripts/prelim/e5_analyse.py > results/prelim/e5_analyse.log 2>&1
touch results/prelim/e7/.f_e5
