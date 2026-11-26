source /workspace/env.sh; export HF_HUB_OFFLINE=1
{ $X base --model $M7 $C --gamma 4.0 --limit 3 --k 2 && $X train --arm soft_d_anchor --model $M7 $C --limit 3 --passes 1 --no-facts --no-gen --k 2 --wm-n 2 && echo SMOKE W OK; } > /workspace/logs/smoke.log 2>&1
