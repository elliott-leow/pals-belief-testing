nohup bash /workspace/w.sh soft_d_anchor "" --no-facts --no-ref > /dev/null 2>&1 &
nohup bash /workspace/m.sh allenai/Olmo-3-7B-Instruct _M1 none 4 > /dev/null 2>&1 &
sleep 60
nohup bash /workspace/after_soft.sh > /dev/null 2>&1 &
