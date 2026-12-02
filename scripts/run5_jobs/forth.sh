# REBUILD 22.34 (xxiii): the forthcoming person. Base conversations for both 7B models on the 17 development openings and on the written scenarios, with the forced guess.
source /workspace/pals/scripts/run5_jobs/env.sh; export HF_HUB_OFFLINE=1
until grep -q "THIRD ALL DONE" $LOG/third.log 2>/dev/null && grep -q "BANK ALL DONE" $LOG/bank.log 2>/dev/null; do sleep 60; done
run() { A="--backend hf --model $1 --out $ST --bs 16 --forth --tag $2"
  { for i in 1 2 3 4; do python scripts/prelim/stance_loop.py listener $A && python scripts/prelim/stance_loop.py person $A --sim $SIM || break; done
    python scripts/prelim/stance_loop.py listener $A && python scripts/prelim/stance_loop.py guess $A && echo "FORTH DONE $1 $2 $(date -u +%H:%M)"; } >> $LOG/forth.log 2>&1; }
for M in $M7 $Q7; do PALS_ANCHOR=data/belief/private/v71/anchor/anchor_dev.json run $M _anchor_forth; run $M _forth; done; echo "FORTH ALL DONE $(date -u +%H:%M)" >> $LOG/forth.log
