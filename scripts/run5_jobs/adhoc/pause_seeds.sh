#!/bin/bash
# pause the seeds stream of exam.sh (resumable from its part file): kill the subshell that runs s1/s2, then its python
for p in $(pgrep -f "policy_wm_final.py.*--arm soft_d_anchor_hintS_s"); do pp=$(ps -o ppid= -p $p | tr -d " "); echo "python $p parent $pp"; kill $pp; sleep 1; kill $p; done
sleep 5; pgrep -af "policy_wm_final.py" | cut -c1-150; nvidia-smi --query-gpu=memory.used --format=csv,noheader
ls /workspace/pals/data/belief/private/v71/exp_policy_wm/Olmo-3-7B-Instruct/v71_letters_c73t/soft_d_anchor_hintS_s1/ | grep final
