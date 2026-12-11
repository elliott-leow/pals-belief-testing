#!/bin/bash
# pull stance outputs and training results (no weights) from the instance
cd /Users/elliottleow/Projects/social_acc_test
E="ssh -i $HOME/.ssh/pals_vast_ai -o IdentitiesOnly=yes -p 13144"; H=root@92.49.17.100
rsync -az -e "$E" $H:/workspace/pals/data/belief/private/v71/stance/ data/belief/private/v71/stance/ 2>&1 | grep -v "Welcome\|Have fun\|AI agents"
rsync -az -e "$E" --exclude 'weights*.pt' --exclude '*.ckpt' --exclude 'ckpt*' $H:/workspace/pals/data/belief/private/v71/exp_policy_wm/Olmo-3-7B-Instruct/v71_letters_c73t/ data/belief/private/v71/run5/exp/ 2>&1 | grep -v "Welcome\|Have fun\|AI agents"
rsync -az -e "$E" --exclude 'dl_*' --exclude 'gpu_mem.log' $H:/workspace/logs/ data/belief/private/v71/run5/logs/ 2>&1 | grep -v "Welcome\|Have fun\|AI agents"
