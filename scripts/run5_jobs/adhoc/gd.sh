#!/bin/bash
source /workspace/pals/scripts/run5_jobs/env.sh; export HF_HUB_OFFLINE=1; cd /workspace/pals
for M in $M7 $Q7; do python scripts/prelim/general_test.py read --model $M > $LOG/gen_read_d_$(basename $M).log 2>&1; done; echo "GENERAL D DONE $(date -u +%H:%M)" >> $LOG/general.log
