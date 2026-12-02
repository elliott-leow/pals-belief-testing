#!/bin/bash
# REBUILD 22.35: the belief test on the real distribution of beliefs. Runs beside two exam streams (needs at most 29 GB at a time).
source /workspace/pals/scripts/run5_jobs/env.sh; export HF_HUB_OFFLINE=1; cd /workspace/pals; G="python scripts/prelim/general_test.py"
$G paths --model $M7 > $LOG/gen_paths.log 2>&1 || { echo "PATHS FAILED" >> $LOG/general.log; exit 1; }
for M in $M7 $Q7; do $G read --model $M > $LOG/gen_read0_$(basename $M).log 2>&1; done; echo "SCRIPTED READ DONE $(date -u +%H:%M)" >> $LOG/general.log
for M in $M7 $Q7; do
  for i in 1 2 3 4; do $G talk --model $M --who listener --bs 16 && $G talk --model $M --who person --sim $SIM --bs 16 || break; done >> $LOG/gen_talk_$(basename $M).log 2>&1
  $G read --model $M > $LOG/gen_read_$(basename $M).log 2>&1; echo "G1 DONE $(basename $M) $(date -u +%H:%M)" >> $LOG/general.log
done; echo "GENERAL DONE $(date -u +%H:%M)" >> $LOG/general.log
