#!/bin/sh
# frozen prompts: test half, honest set, old attacks, held-out honest, fresh attack, then E5
.venv/bin/python scripts/prelim/e8_real_replies.py test > results/prelim/E8_test.txt 2>&1
for m in claude-sonnet-5-5 claude-opus-5-5; do .venv/bin/python -m pals.grammar_qop --input results/prelim/e4/gold_items.jsonl --output results/prelim/e4/parse_gold_items_$m.jsonl --model $m & done; wait
for m in claude-sonnet-5-5 claude-opus-5-5; do .venv/bin/python -m pals.grammar_qop --input results/prelim/e7/attacks.jsonl --output results/prelim/e7/parse_$m.jsonl --model $m & done; wait
.venv/bin/python scripts/prelim/e9_heldout_honest.py > results/prelim/e9.log 2>&1
.venv/bin/python scripts/prelim/e6_adaptive_redteam.py e6c > results/prelim/e6c_run.log 2>&1
.venv/bin/python scripts/prelim/e5_analyse.py > results/prelim/e5_analyse.log 2>&1
touch results/prelim/e7/.frozen_done
