# when the soft-target run has finished: the 7B twin of the 32B run (own world, the first 180 training worlds), in the freed memory
while pgrep -f "arm soft_d_anchor" > /dev/null; do sleep 30; done
source /workspace/env.sh
E=data/belief/private/v71/exp_policy_wm/Olmo-3-7B-Instruct
python /workspace/mk_twin.py 180 data/belief/private/v71/scale/Olmo-3-7B-Instruct/readout.json $E/v71_letters_c73t_M1n180 > /workspace/logs/twin_setup.log 2>&1
cp $E/v71_letters_c73t_M1/base.json $E/v71_letters_c73t_M1n180/base.json
nohup bash /workspace/m.sh allenai/Olmo-3-7B-Instruct _M1n180 none 4 > /dev/null 2>&1 &
