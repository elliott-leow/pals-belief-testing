#!/bin/bash
# G1 (free conversations) for Olmo only, person batch 4 (the first attempt ran out of memory beside the exam)
source /workspace/pals/scripts/run5_jobs/env.sh; export HF_HUB_OFFLINE=1; cd /workspace/pals; G="python scripts/prelim/general_test.py"; M=$M7
for i in 1 2 3 4; do $G talk --model $M --who listener --bs 16 && $G talk --model $M --who person --sim $SIM --bs 4 || break; done >> $LOG/gen_talk2_$(basename $M).log 2>&1
$G read --model $M > $LOG/gen_read_$(basename $M).log 2>&1; echo "G1 RERUN DONE $(basename $M) $(date -u +%H:%M)" >> $LOG/general.log
