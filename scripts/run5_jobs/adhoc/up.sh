#!/bin/bash
set -e
cd /Users/elliottleow/Projects/social_acc_test
SSH="ssh -i $HOME/.ssh/pals_vast_ai -o IdentitiesOnly=yes -p 13144"; H=root@92.49.17.100
$SSH $H 'mkdir -p /workspace/pals /workspace/logs /workspace/pals/data/belief/private/v71/exp_policy_wm/Olmo-3-7B-Instruct/v71_letters_c73t'
rsync -az -e "$SSH" --exclude '__pycache__' src scripts pyproject.toml requirements-a100.txt $H:/workspace/pals/
rsync -azR -e "$SSH" --exclude 'v7_test.jsonl' --exclude '__pycache__' data/belief/v73_tables.json data/belief/v73_calib.json data/belief/private/v71/exp_build data/belief/private/v73 data/belief/private/openings.json $H:/workspace/pals/
[ "$1" = code ] && exit 0
R4="/Volumes/Crucial X8/pals_outputs/run4/gpu/exp_policy_wm/Olmo-3-7B-Instruct/v71_letters_c73t"
rsync -az -e "$SSH" --exclude 'dpo_d_anchor*' --exclude 'soft_d_anchor_s*' "$R4/" $H:/workspace/pals/data/belief/private/v71/exp_policy_wm/Olmo-3-7B-Instruct/v71_letters_c73t/
