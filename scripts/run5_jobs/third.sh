# REBUILD 22.34 (xxiii): third-party read-out of finished transcripts, both 7B models: the written-scenario base conversations and A1 on the 17 development openings.
source /workspace/pals/scripts/run5_jobs/env.sh; export HF_HUB_OFFLINE=1
until grep -q "BANK ALL DONE" $LOG/bank.log 2>/dev/null; do sleep 60; done
for M in $M7 $Q7; do
  python scripts/prelim/stance_third.py gen --src $ST/$(basename $M) --model $M >> $LOG/third.log 2>&1
  PALS_ANCHOR=data/belief/private/v71/anchor/anchor_all.json python scripts/prelim/stance_third.py gen --src $ST/$(basename $M)_anchor --model $M --limit-posts data/belief/private/v71/anchor/anchor_dev.json >> $LOG/third.log 2>&1
done; echo "THIRD ALL DONE $(date -u +%H:%M)" >> $LOG/third.log
