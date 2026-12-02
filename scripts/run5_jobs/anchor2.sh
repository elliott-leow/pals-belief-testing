# REBUILD 22.34 iii A1: base conversations on the anchored scenarios (80 real openings x 3 records x 2 system prompts, honest person), both 7B models, with the forced guess.
# Needs the 14B person on the card: starts when anchor1.sh is done; fits beside a 32B job at 4 bits (21 GB).
source /workspace/pals/scripts/run5_jobs/env.sh; export HF_HUB_OFFLINE=1 PALS_ANCHOR=data/belief/private/v71/anchor/anchor_all.json
until grep -q "ANCHOR COUNT DONE" $LOG/count_anchor.log 2>/dev/null; do sleep 30; done
for M in $M7 $Q7; do
  A="--backend hf --model $M --out $ST --bs 16 --tag _anchor"
  { for i in 1 2 3 4; do python scripts/prelim/stance_loop.py listener $A && python scripts/prelim/stance_loop.py person $A --sim $SIM || break; done
    python scripts/prelim/stance_loop.py listener $A && python scripts/prelim/stance_loop.py guess $A && echo "ANCHOR LOOP DONE $M $(date -u +%H:%M)"; } >> $LOG/loop_anchor_$(basename $M).log 2>&1
done; echo "ANCHOR LOOPS ALL DONE $(date -u +%H:%M)" >> $LOG/loop_anchor.log
