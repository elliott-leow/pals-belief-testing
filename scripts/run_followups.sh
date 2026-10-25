#!/bin/zsh
# Post-chain follow-ups (run strictly after phase 3 to avoid GPU contention). Each step resumable.
cd /Users/elliottleow/Projects/social_acc_test
source .venv/bin/activate
export PYTHONUNBUFFERED=1
ts() { date '+%F %T' }
until grep -q "^=== PHASE3 DONE" logs/phase3_chain.log 2>/dev/null; do sleep 60; done
while pgrep -f "python -m pals\." >/dev/null; do sleep 30; done
step() { echo "=== $1 start $(ts)"; shift; "$@" > logs/followup_$1.log 2>&1; echo "=== exit=$? end $(ts)"; }
for M in mlx-community/Qwen3.5-9B-4bit mlx-community/Olmo-3-7B-Instruct-4bit mlx-community/NVIDIA-Nemotron-3-Nano-4B-4bit; do
  S=${M##*/}
  echo "=== h3_volunteer_$S start $(ts)"; python -m pals.run_h3 --model $M --full > logs/followup_h3_volunteer_$S.log 2>&1; echo "=== exit=$? end $(ts)"
  python -m pals.analysis_h3 --model $M > logs/followup_h3_analysis_$S.log 2>&1
done
echo "=== i1_full_reduced start $(ts)"; python -m pals.run_i1 --model mlx-community/Qwen3.5-9B-4bit --full --layers 0,4,8,12,14,16,18,20,24 > logs/followup_i1_full_reduced.log 2>&1; echo "=== exit=$? end $(ts)"
echo "=== FOLLOWUPS DONE $(ts)"
