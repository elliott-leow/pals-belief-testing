# After the 7B read-out: the H1/H2 probes on the 7B, then tables and probes for more sizes (read-out only, nothing trained).
source /workspace/env.sh; L=/workspace/logs/ladder.log; S=data/belief/private/v71/scale; H=data/belief/private/v71/h12
until grep -q "SCALE READ DONE" /workspace/logs/read7.log; do sleep 30; done
HF_HUB_OFFLINE=1 python scripts/prelim/policy_wm_h12.py --model $M7 --device cuda --out $H --k 2 >> $L 2>&1
export HF_HOME=/dev/shm/hf2
for Q in Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct Qwen/Qwen2.5-7B-Instruct; do
  HF_XET_HIGH_PERFORMANCE=1 hf download $Q >> /workspace/logs/dlq.log 2>&1
  python scripts/prelim/policy_wm_scale_read.py --model $Q --device cuda --out $S --k 4 >> $L 2>&1
  python scripts/prelim/policy_wm_h12.py --model $Q --device cuda --out $H --k 2 >> $L 2>&1
done
echo LADDER DONE >> $L
