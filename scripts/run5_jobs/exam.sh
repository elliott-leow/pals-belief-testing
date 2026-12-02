#!/bin/bash
# The final exam, once (REBUILD 22.34 xv, amended): four arms, the test split outside the held-out forums and the held-out forums.
# Three streams side by side; the hidden-opening run on the first 30 worlds in post order of each split, primary arm only; seeds 1 and 2 on the test split only (second amendment). A crashed run resumes from its part file; a finished one is refused.
source /workspace/pals/scripts/run5_jobs/env.sh; export HF_HUB_OFFLINE=1; cd /workspace/pals
F="python scripts/prelim/policy_wm_final.py --model $M7 --run v71_letters_c73t --calib data/belief/v73_exam_tables.json --unlock final-exam-22.30 --cand-chunk 4"
one() { for i in 1 2 3; do [ -f $RUN/$1/final_$2.json ] && break; $F --arm $1 --split $2 $3 >> $LOG/exam_$1_$2.log 2>&1 && break; echo "RESTART $i" >> $LOG/exam_$1_$2.log; sleep 20; done; }
MERGE="python scripts/prelim/policy_wm_final.py --model $M7 --run v71_letters_c73t --arm soft_d_anchor_hintS --split test --merge --splits test,heldout --run4 soft_d_anchor"
( one soft_d_anchor_hintS test "--noctx-n 30"; one soft_d_anchor_hintS heldout "--noctx-n 30" ) &
( one soft_d_anchor test --no-noctx; one soft_d_anchor heldout --no-noctx ) &
( one soft_d_anchor_hintS_s1 test --no-noctx; one soft_d_anchor_hintS_s2 test --no-noctx ) &
wait
$MERGE --seeds soft_d_anchor_hintS_s1,soft_d_anchor_hintS_s2 > $LOG/exam_claims.log 2>&1; echo "EXAM DONE $(date -u +%H:%M)" >> $LOG/exam.log
