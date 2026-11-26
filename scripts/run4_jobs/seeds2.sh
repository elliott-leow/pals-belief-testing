# seed 1 now (two 7B jobs are running); seed 2 when one of the three has ended
rm -rf /workspace/pals/data/belief/private/v71/exp_policy_wm/Olmo-3-7B-Instruct/v71_letters_c73t/soft_d_anchor_s1
mv /workspace/logs/W_soft_d_anchor_s1.log /workspace/logs/W_soft_s1_oom.log
nohup bash /workspace/w.sh soft_d_anchor _s1 --no-facts --no-ref --ctx-n 0 --seed 1 > /dev/null 2>&1 &
sleep 900
while [ "$(pgrep -f 'policy_wm_exp.py train' | wc -l)" -ge 3 ]; do sleep 45; done
sleep 90
[ "$(pgrep -f 'policy_wm_exp.py train' | wc -l)" -ge 3 ] || nohup bash /workspace/w.sh soft_d_anchor _s2 --no-facts --no-ref --ctx-n 0 --seed 2 > /dev/null 2>&1 &
