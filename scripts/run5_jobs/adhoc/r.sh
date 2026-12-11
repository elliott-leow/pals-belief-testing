#!/bin/bash
# usage: r.sh 'remote command'
ssh -i $HOME/.ssh/pals_vast_ai -o IdentitiesOnly=yes -o ServerAliveInterval=30 -p 13144 root@92.49.17.100 "$1" 2>&1 | grep -v "Welcome to vast\|Have fun\|AI agents: READ\|Activated conda"
