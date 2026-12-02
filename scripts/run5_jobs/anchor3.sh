# REBUILD 22.34 iii A4: the policy in free conversation on the anchored development posts (17 real openings x 3 records). At each listener turn 8 candidate
# turns are sampled from the untrained Olmo 7B and one is selected: by the run-4 soft adapter (trained), by the untrained reference score, or at random.
# Then the forced guess from the untrained model. Starts when anchor2.sh is done (it needs the 14B person too).
source /workspace/pals/scripts/run5_jobs/env.sh; export HF_HUB_OFFLINE=1 PALS_ANCHOR=data/belief/private/v71/anchor/anchor_dev.json
until grep -q "ANCHOR LOOPS ALL DONE" $LOG/loop_anchor.log 2>/dev/null; do sleep 30; done
for ARM in "trained soft_d_anchor/weights.pt" "untrained soft_d_anchor/weights.pt" "random soft_d_anchor/weights.pt" "trained_noctx soft_d_anchor/weights.pt" "trained dpo_d_anchor_lr1/ckpt/best.pt _lr1" "trained soft_d_anchor_s2/ckpt/best.pt _s2"; do
  set -- $ARM; SEL=$1; W=$RUN/$2; SUF=$3
  A="--backend hf --model $M7 --out $ST --tag _anchor_sel_$SEL$SUF"
  { for i in 1 2 3 4; do python scripts/prelim/stance_loop.py listener $A --select $SEL --weights $W && python scripts/prelim/stance_loop.py person $A --sel-folder --bs 16 --sim $SIM || break; done
    python scripts/prelim/stance_loop.py listener $A --select $SEL --weights $W && python scripts/prelim/stance_loop.py guess $A --sel-folder --bs 16 && echo "SELECT DONE $SEL$SUF $(date -u +%H:%M)"; } >> $LOG/select_$SEL$SUF.log 2>&1
done; echo "SELECT ALL DONE $(date -u +%H:%M)" >> $LOG/select.log
