#!/bin/bash
# REBUILD 22.37: general-belief test without hints. Waits for the Qwen untrained reference to finish (memory), then paths and read-outs.
source /workspace/pals/scripts/run5_jobs/env.sh; export HF_HUB_OFFLINE=1; cd /workspace/pals
until grep -q "REFNOTES DONE" $LOG/Q_refnotes.log 2>/dev/null || ! pgrep -f policy_wm_refnotes > /dev/null; do sleep 60; done
python scripts/prelim/general_test.py paths --model $M7 --arm soft_d_anchor > $LOG/gen4_paths.log 2>&1 || { echo "G4 PATHS FAILED" >> $LOG/general.log; exit 1; }
for M in $M7 $Q7; do python scripts/prelim/general_test.py read --model $M > $LOG/gen4_read_$(basename $M).log 2>&1; done; echo "G4 DONE $(date -u +%H:%M)" >> $LOG/general.log
