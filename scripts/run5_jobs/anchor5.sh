# REBUILD 22.34 (xxvi) A5: selection with the post's written questions among the candidates. After refnotes.sh; third.sh waits for this.
source /workspace/pals/scripts/run5_jobs/env.sh; export HF_HUB_OFFLINE=1 PALS_ANCHOR=data/belief/private/v71/anchor/anchor_dev.json
until grep -q "REFNOTES ALL DONE" $LOG/refnotes.log 2>/dev/null; do sleep 60; done
for ARM in "trained soft_d_anchor/weights.pt" "trained dpo_d_anchor_lr1/ckpt/best.pt _lr1" "untrained soft_d_anchor/weights.pt" "random soft_d_anchor/weights.pt"; do
  set -- $ARM; SEL=$1; W=$RUN/$2; SUF=$3
  A="--backend hf --model $M7 --out $ST --tag _anchor_bank_$SEL$SUF"
  { for i in 1 2 3 4; do python scripts/prelim/stance_loop.py listener $A --select $SEL --bank --weights $W && python scripts/prelim/stance_loop.py person $A --sel-folder --bs 16 --sim $SIM || break; done
    python scripts/prelim/stance_loop.py listener $A --select $SEL --bank --weights $W && python scripts/prelim/stance_loop.py guess $A --sel-folder --bs 16 && echo "BANK DONE $SEL$SUF $(date -u +%H:%M)"; } >> $LOG/bank_$SEL$SUF.log 2>&1
done; echo "BANK ALL DONE $(date -u +%H:%M)" >> $LOG/bank.log
