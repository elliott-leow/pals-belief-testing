source /workspace/env.sh
rm -rf data/belief/private/v71/exp_policy_wm/Olmo-3.1-32B-Instruct/v71_letters_c73t_M1n180/dpo_d_M_anchor
mv /workspace/logs/M_Olmo-3.1-32B-Instruct_M1n180.log /workspace/logs/M32_oom_all_layers.log
nohup bash /workspace/m.sh $M32 _M1n180 none 2 --cand-chunk 4 --ctx-n 0 --train-eval-n 4 --wm-n 12 --lora-top 21 > /dev/null 2>&1 &
