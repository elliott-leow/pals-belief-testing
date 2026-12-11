#!/bin/bash
# resume the two extra exam seeds on the test split (paused for 22.35, amendment 1e); then the final merge over both splits with the seeds
source /workspace/pals/scripts/run5_jobs/env.sh; export HF_HUB_OFFLINE=1; cd /workspace/pals
F="python scripts/prelim/policy_wm_final.py --model $M7 --run v71_letters_c73t --calib data/belief/v73_exam_tables.json --unlock final-exam-22.30 --cand-chunk 4"
one() { for i in 1 2 3; do [ -f $RUN/$1/final_$2.json ] && break; $F --arm $1 --split $2 $3 >> $LOG/exam_$1_$2.log 2>&1 && break; echo "RESTART $i" >> $LOG/exam_$1_$2.log; sleep 20; done; }
one soft_d_anchor_hintS_s1 test --no-noctx &
one soft_d_anchor_hintS_s2 test --no-noctx &
wait
until [ -f $RUN/soft_d_anchor_hintS/final_heldout.json ]; do sleep 30; done
python scripts/prelim/policy_wm_final.py --model $M7 --run v71_letters_c73t --arm soft_d_anchor_hintS --split test --merge --splits test,heldout --run4 soft_d_anchor --seeds soft_d_anchor_hintS_s1,soft_d_anchor_hintS_s2 > $LOG/exam_claims_final.log 2>&1; echo "SEEDS AND FINAL MERGE DONE $(date -u +%H:%M)" >> $LOG/exam.log
