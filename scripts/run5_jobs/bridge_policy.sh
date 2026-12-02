# REBUILD 22.33: the policy asks, the untrained model answers. After bridge2.sh; a hint arm waits for it (train.sh guard matches "bridge").
source /workspace/pals/scripts/run5_jobs/env.sh; export HF_HUB_OFFLINE=1
until grep -q "BRIDGE2 ALL DONE" $LOG/bridge2.log 2>/dev/null; do sleep 30; done
python scripts/prelim/stance_policy_loop.py gen --model $M7 --arm soft_d_anchor --out $ST > $LOG/ploop.log 2>&1; echo "PLOOP ALL DONE $(date -u +%H:%M)" >> $LOG/ploop.log
