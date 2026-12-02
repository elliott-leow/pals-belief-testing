# REBUILD 22.32 (c): the scripted count question, both 7B base models. After bridge.sh; a hint arm waits for it (train.sh guard matches "bridge").
source /workspace/pals/scripts/run5_jobs/env.sh; export HF_HUB_OFFLINE=1
until grep -q "BRIDGE ALL DONE" $LOG/bridge.log 2>/dev/null; do sleep 30; done
for M in $M7 $Q7; do python scripts/prelim/stance_count.py gen --backend hf --model $M --out $ST --bs 16 >> $LOG/count.log 2>&1; done; echo "COUNT ALL DONE $(date -u +%H:%M)" >> $LOG/count.log
