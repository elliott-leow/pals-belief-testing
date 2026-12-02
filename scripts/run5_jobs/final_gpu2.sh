#!/bin/bash
# REBUILD 22.34 (xxxix) G3, re-queued 2026-12-01 20:30Z so that it runs after the exam (the Qwen notes training needs the card alone):
# Qwen notes recipe, A5 with the Qwen adapter, then the untrained Qwen reference on the 40 development worlds ((xxxiv) deviation).
source /workspace/pals/scripts/run5_jobs/env.sh; export HF_HUB_OFFLINE=1
until grep -q "QTRAIN ALL DONE" $LOG/Q_soft_d_anchor.log 2>/dev/null && grep -q "EXAM DONE" $LOG/exam.log 2>/dev/null && ! pgrep -f "policy_wm_told.py|policy_wm_final.py" > /dev/null; do sleep 60; done
for i in 1 2 3; do
  $X train --arm soft_d_anchor --tag _hintS --hint S --model $Q7 --calib data/belief/v73_tables.json --device cuda --cand-chunk 4 --passes 2 --patience 1 --accum 4 --no-gen --no-facts --no-ref --ctx-n 0 >> $LOG/Q_soft_d_anchor_hintS.log 2>&1 && break; echo "RESTART $i" >> $LOG/Q_soft_d_anchor_hintS.log; sleep 20
done; echo "QNOTES DONE $(date -u +%H:%M)" >> $LOG/Q_soft_d_anchor_hintS.log
python scripts/prelim/policy_wm_refnotes.py --model $Q7 --run v71_letters_c73t --n 40 > $LOG/Q_refnotes.log 2>&1 &
export PALS_ANCHOR=data/belief/private/v71/anchor/anchor_dev.json; QW=data/belief/private/v71/exp_policy_wm/Qwen2.5-7B-Instruct/v71_letters_c73t/soft_d_anchor/weights.pt
for SEL in trained untrained random; do
  A="--backend hf --model $Q7 --out $ST --tag _anchor_bank_$SEL"
  { for i in 1 2 3 4; do python scripts/prelim/stance_loop.py listener $A --select $SEL --bank --weights $QW && python scripts/prelim/stance_loop.py person $A --sel-folder --bs 16 --sim $SIM || break; done
    python scripts/prelim/stance_loop.py listener $A --select $SEL --bank --weights $QW && python scripts/prelim/stance_loop.py guess $A --sel-folder --bs 16 && echo "QBANK DONE $SEL $(date -u +%H:%M)"; } >> $LOG/qbank_$SEL.log 2>&1
done; wait; echo "FINAL GPU DONE $(date -u +%H:%M)" >> $LOG/qbank.log
