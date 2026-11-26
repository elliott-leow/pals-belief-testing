source /workspace/env.sh; export HF_HUB_OFFLINE=1
python scripts/prelim/policy_wm_scale_read.py --model $M7 --device cuda --out data/belief/private/v71/scale --k 4 --train-n 403 > /workspace/logs/read7.log 2>&1
