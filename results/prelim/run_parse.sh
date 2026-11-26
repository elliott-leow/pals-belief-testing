#!/bin/sh
# resumable: parse_many caches per (model, prompt version, item, reply hash)
for n in gold_items redteam_items items; do
  for m in claude-sonnet-5-5 claude-haiku-5-5; do
    if [ $n = items ]; then o=results/prelim/e4/parse_$m.jsonl; else o=results/prelim/e4/parse_${n}_$m.jsonl; fi
    .venv/bin/python -m pals.grammar_qop --input results/prelim/e4/$n.jsonl --output $o --model $m &
  done
  wait
  touch results/prelim/e4/.done_$n
done
