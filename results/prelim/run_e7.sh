#!/bin/sh
.venv/bin/python -m pals.grammar_qop --input results/prelim/e4/gold_items.jsonl --output results/prelim/e4/parse_gold_items_claude-opus-5-5.jsonl --model claude-opus-5-5
touch results/prelim/e7/.done_gold_opus
for m in claude-opus-5-5 claude-sonnet-5-5 claude-haiku-5-5; do .venv/bin/python -m pals.grammar_qop --input results/prelim/e7/attacks.jsonl --output results/prelim/e7/parse_$m.jsonl --model $m & done; wait
touch results/prelim/e7/.done_attacks
