# Only two full 7B training jobs fit on the card (about 29 GB each): each seed starts when fewer than two are running.
for S in 1 2; do
  while [ "$(pgrep -f 'policy_wm_exp.py train' | wc -l)" -ge 2 ]; do sleep 45; done
  sleep 60
  while [ "$(pgrep -f 'policy_wm_exp.py train' | wc -l)" -ge 2 ]; do sleep 45; done
  rm -rf /workspace/pals/data/belief/private/v71/exp_policy_wm/Olmo-3-7B-Instruct/v71_letters_c73t/soft_d_anchor_s$S
  rm -f /workspace/logs/W_soft_d_anchor_s$S.log
  nohup bash /workspace/w.sh soft_d_anchor _s$S --no-facts --no-ref --ctx-n 0 --wm-n 12 --train-eval-n 4 --passes 2 --patience 1 --seed $S > /dev/null 2>&1 &
  sleep 600
done
