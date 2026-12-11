#!/bin/bash
# exam script rehearsal on development worlds (22.34 xlvii): 4 worlds, two arms, then the merge step
source /workspace/pals/scripts/run5_jobs/env.sh; export HF_HUB_OFFLINE=1; cd /workspace/pals; R=data/belief/private/v71/exp_policy_wm/Olmo-3-7B-Instruct/v71_letters_c73t
rm -f $R/soft_d_anchor_hintS/final_dev.json $R/soft_d_anchor/final_dev.json $R/soft_d_anchor/final_rows_dev.part.json
python scripts/prelim/policy_wm_final.py --model $M7 --run v71_letters_c73t --arm soft_d_anchor_hintS --split dev --limit 4 --cand-chunk 4
python scripts/prelim/policy_wm_final.py --model $M7 --run v71_letters_c73t --arm soft_d_anchor --split dev --limit 4 --cand-chunk 4 --no-noctx
python scripts/prelim/policy_wm_final.py --model $M7 --run v71_letters_c73t --arm soft_d_anchor_hintS --split dev --merge --run4 soft_d_anchor
echo "REHEARSAL DONE $(date -u +%H:%M)"
