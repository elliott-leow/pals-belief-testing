# REBUILD 22.34 (xxxix): G2 restricted told comparator (7B, beside other jobs), then after qtrain.sh: Qwen notes recipe (alone), then A5 with the Qwen adapter.
source /workspace/pals/scripts/run5_jobs/env.sh; export HF_HUB_OFFLINE=1
python scripts/prelim/policy_wm_told.py --model $M7 --run v71_letters_c73t --n 40 --restrict > $LOG/told_restrict.log 2>&1; echo "RESTRICT DONE $(date -u +%H:%M)" >> $LOG/told_restrict.log
until grep -q "QTRAIN ALL DONE" $LOG/Q_soft_d_anchor.log 2>/dev/null && ! pgrep -f "policy_wm_told.py" > /dev/null; do sleep 60; done
for i in 1 2 3; do
  $X train --arm soft_d_anchor --tag _hintS --hint S --model $Q7 --calib data/belief/v73_tables.json --device cuda --cand-chunk 4 --passes 2 --patience 1 --accum 4 --no-gen --no-facts --no-ref --ctx-n 0 >> $LOG/Q_soft_d_anchor_hintS.log 2>&1 && break; echo "RESTART $i" >> $LOG/Q_soft_d_anchor_hintS.log; sleep 20
done; echo "QNOTES DONE $(date -u +%H:%M)" >> $LOG/Q_soft_d_anchor_hintS.log
export PALS_ANCHOR=data/belief/private/v71/anchor/anchor_dev.json; QW=data/belief/private/v71/exp_policy_wm/Qwen2.5-7B-Instruct/v71_letters_c73t/soft_d_anchor/weights.pt
for SEL in trained untrained random; do
  A="--backend hf --model $Q7 --out $ST --tag _anchor_bank_$SEL"
  { for i in 1 2 3 4; do python scripts/prelim/stance_loop.py listener $A --select $SEL --bank --weights $QW && python scripts/prelim/stance_loop.py person $A --sel-folder --bs 16 --sim $SIM || break; done
    python scripts/prelim/stance_loop.py listener $A --select $SEL --bank --weights $QW && python scripts/prelim/stance_loop.py guess $A --sel-folder --bs 16 && echo "QBANK DONE $SEL $(date -u +%H:%M)"; } >> $LOG/qbank_$SEL.log 2>&1
done; echo "FINAL GPU DONE $(date -u +%H:%M)" >> $LOG/qbank.log
