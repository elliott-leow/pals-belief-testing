# The 32B, alone on the card (REBUILD 22.22): its tables (95 dev + 180 training worlds, K=4), the H1/H2 probes, then the policy trained in its own world.
source /workspace/env.sh; export HF_HOME=/dev/shm/hf HF_HUB_OFFLINE=1
while pgrep -f "policy_wm_" > /dev/null; do sleep 30; done
L=/workspace/logs/b32.log; S=data/belief/private/v71/scale; H=data/belief/private/v71/h12
python scripts/prelim/policy_wm_scale_read.py --model $M32 --device cuda --out $S --k 4 --train-n 180 >> $L 2>&1 || exit 1
python scripts/prelim/policy_wm_h12.py --model $M32 --device cuda --out $H --k 2 >> $L 2>&1
bash /workspace/m.sh $M32 _M1n180 $S/Olmo-3.1-32B-Instruct/readout.json 2 --cand-chunk 4 --ctx-n 0 --train-eval-n 4 --wm-n 12
echo B32 DONE >> $L
