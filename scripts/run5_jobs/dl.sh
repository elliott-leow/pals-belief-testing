# every model of the run (about 190 GB); one log line per model when it is on disk
source /workspace/pals/scripts/run5_jobs/env.sh
for m in $M7 $Q7 $SIM $M32 $Q32; do HF_XET_HIGH_PERFORMANCE=1 hf download $m > $LOG/dl_$(basename $m).log 2>&1 && echo "DL DONE $m $(date -u +%H:%M)" >> $LOG/dl.log; done
