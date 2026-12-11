#!/bin/bash
# REBUILD 22.38: free conversations with the listener system prompt; starts when the 22.37 job is done
source /workspace/pals/scripts/run5_jobs/env.sh; export HF_HUB_OFFLINE=1; cd /workspace/pals; G="python scripts/prelim/general_test.py"
until grep -q "G4 DONE\|G4 PATHS FAILED" $LOG/general.log; do sleep 30; done
for M in $M7 $Q7; do
  for i in 1 2 3 4; do $G talk --sys --model $M --who listener --bs 16 && $G talk --sys --model $M --who person --sim $SIM --bs 8 || break; done >> $LOG/gen_talks_$(basename $M).log 2>&1
  $G read --model $M > $LOG/gen_reads_$(basename $M).log 2>&1; echo "G1S DONE $(basename $M) $(date -u +%H:%M)" >> $LOG/general.log
done
