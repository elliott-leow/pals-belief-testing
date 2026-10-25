#!/bin/zsh
# Let the H3-mechanism experiments (phase 4) run before the reduced I1 follow-up: wait for the OLMo volunteer
# step to finish, stop the follow-ups chain, write its DONE marker, and queue the reduced I1 after PHASE4 DONE.
cd /Users/elliottleow/Projects/social_acc_test
source .venv/bin/activate
export PYTHONUNBUFFERED=1
ts() { date '+%F %T' }
until grep -q "h3_volunteer_Olmo-3-7B-Instruct-4bit start" logs/followups_chain.log; do sleep 10; done
until [[ $(grep -c "^=== exit=" logs/followups_chain.log) -ge 2 ]]; do sleep 10; done
pkill -f "scripts/run_followups.sh"; pkill -f "pals.run_i1 --model mlx-community/Qwen3.5-9B-4bit --full"; sleep 5
python -m pals.analysis_h3 --model mlx-community/Olmo-3-7B-Instruct-4bit > logs/followup_h3_analysis_Olmo-3-7B-Instruct-4bit.log 2>&1
echo "=== FOLLOWUPS DONE $(ts) (marker written by orchestrator; reduced I1 deferred until after phase 4)" >> logs/followups_chain.log
until grep -q "^=== PHASE4 DONE" logs/phase4_chain.log 2>/dev/null; do sleep 60; done
while pgrep -f "python -m pals\." >/dev/null; do sleep 30; done
echo "=== i1_full_reduced start $(ts)"; python -m pals.run_i1 --model mlx-community/Qwen3.5-9B-4bit --full --layers 0,4,8,12,14,16,18,20,24 > logs/followup_i1_full_reduced.log 2>&1; echo "=== exit=$? end $(ts)"
python -m pals.analysis_interp --model mlx-community/Qwen3.5-9B-4bit > logs/followup_interp_analysis.log 2>&1
echo "=== DEFERRED DONE $(ts)"
echo "=== c3_rerun start $(ts)"; mkdir -p results/eco/archive_pre_D14; mv results/eco/flips_*.jsonl results/eco/archive_pre_D14/ 2>/dev/null; for M in mlx-community/Qwen3.5-9B-4bit mlx-community/Olmo-3-7B-Instruct-4bit mlx-community/NVIDIA-Nemotron-3-Nano-4B-4bit; do python -m pals.run_esconv --model $M --task flips > logs/deferred_c3_$(basename $M).log 2>&1; done; python -m pals.analysis_eco > logs/deferred_eco_analysis.log 2>&1; echo "=== exit=$? end $(ts)"
echo "=== m1_reduced start $(ts)"; python -m pals.run_m1 --model mlx-community/Qwen3.5-9B-4bit --full --layers 4,8,12,16 --no-num > logs/deferred_m1_reduced.log 2>&1; python -m pals.analysis_m --model mlx-community/Qwen3.5-9B-4bit > logs/deferred_m_analysis.log 2>&1; echo "=== exit=$? end $(ts)"
