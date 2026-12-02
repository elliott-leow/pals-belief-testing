# REBUILD 22.34 (xiv): the untrained model with the reader's notes, 40 development worlds. 7B, scoring only; starts when the A4 selection arms are done.
source /workspace/pals/scripts/run5_jobs/env.sh; export HF_HUB_OFFLINE=1
until grep -q "SELECT ALL DONE" $LOG/select.log 2>/dev/null; do sleep 60; done
python scripts/prelim/policy_wm_refnotes.py --model $M7 --run v71_letters_c73t --n 40 > $LOG/refnotes.log 2>&1; echo "REFNOTES ALL DONE $(date -u +%H:%M)" >> $LOG/refnotes.log
