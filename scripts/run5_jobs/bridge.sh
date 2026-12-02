# REBUILD 22.32: (a) the askcount conversation arm for the two 7B base models, with the forced guess; (b) the bridge. Runs after guess.sh; a hint arm waits for it (train.sh).
source /workspace/pals/scripts/run5_jobs/env.sh; export HF_HUB_OFFLINE=1
until grep -q "GUESS ALL DONE" $LOG/guess.log 2>/dev/null; do sleep 30; done
for M in $M7 $Q7; do
  A="--backend hf --model $M --out $ST --bs 12 --variant askcount --tag _askcount"
  { for i in 1 2 3 4; do python scripts/prelim/stance_loop.py listener $A && python scripts/prelim/stance_loop.py person $A --sim $SIM || exit 1; done
    python scripts/prelim/stance_loop.py listener $A && python scripts/prelim/stance_loop.py guess $A && echo "VARIANT DONE $M askcount $(date -u +%H:%M)"; } >> $LOG/variant_$(basename $M)_askcount.log 2>&1
done
python scripts/prelim/policy_wm_bridge.py --model $M7 --run v71_letters_c73t --arm soft_d_anchor --arm softk_d_anchor > $LOG/bridge.log 2>&1
echo "BRIDGE ALL DONE $(date -u +%H:%M)" >> $LOG/bridge.log
