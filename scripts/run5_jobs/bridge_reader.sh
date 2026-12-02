# REBUILD 22.33 follow-up: the same question paths, final answer by untrained Qwen 7B. Runs between hint S and hint B (hint B's train.sh waits for "bridge" scripts).
source /workspace/pals/scripts/run5_jobs/env.sh; export HF_HUB_OFFLINE=1
until grep -q "STAGE 2 DONE" $LOG/q64.log; do sleep 30; done
python scripts/prelim/stance_policy_loop.py reader --model $M7 --arm soft_d_anchor --reader $Q7 --out $ST > $LOG/ploop_reader.log 2>&1; echo "READER ALL DONE $(date -u +%H:%M)" >> $LOG/ploop_reader.log
