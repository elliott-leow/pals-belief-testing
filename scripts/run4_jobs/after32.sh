# When the 32B run has finished: goal 2 (paused baseline, lower learning rate) and the 7B twin matched to the 32B's adapter layout.
sleep 120
while pgrep -f "policy_wm_" > /dev/null; do sleep 30; done
source /workspace/env.sh
nohup bash /workspace/m.sh $M7 _M1n180 none 2 --tag _top11 --lora-top 11 --cand-chunk 4 --ctx-n 0 --train-eval-n 4 --wm-n 12 > /dev/null 2>&1 &
sleep 5
nohup bash /workspace/w.sh dpo_d_anchor "" --no-facts --no-ref --ctx-n 0 > /dev/null 2>&1 &
sleep 5
nohup bash /workspace/w.sh dpo_d_anchor _lr1 --no-facts --no-ref --ctx-n 0 --lr 1e-4 > /dev/null 2>&1 &
