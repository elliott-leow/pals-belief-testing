source /workspace/env.sh; L=/workspace/logs/ladder.log; S=data/belief/private/v71/scale; H=data/belief/private/v71/h12; export HF_HOME=/dev/shm/hf2
for Q in Qwen/Qwen2.5-0.5B-Instruct; do
  HF_XET_HIGH_PERFORMANCE=1 hf download $Q >> /workspace/logs/dlq.log 2>&1
  python scripts/prelim/policy_wm_scale_read.py --model $Q --device cuda --out $S --k 4 >> $L 2>&1
  python scripts/prelim/policy_wm_h12.py --model $Q --device cuda --out $H --k 2 >> $L 2>&1
done
echo LADDER2 DONE >> $L
