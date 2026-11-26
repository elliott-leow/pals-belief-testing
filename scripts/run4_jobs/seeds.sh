# Two more seeds of the soft-target recipe, each started when a 7B slot frees (first the twin's, then whichever run ends next).
while pgrep -f "tag _top11" > /dev/null; do sleep 30; done
nohup bash /workspace/w.sh soft_d_anchor _s1 --no-facts --no-ref --ctx-n 0 --seed 1 > /dev/null 2>&1 &
sleep 600
while [ "$(pgrep -f 'policy_wm_exp.py train' | wc -l)" -ge 3 ]; do sleep 45; done
sleep 60
[ "$(pgrep -f 'policy_wm_exp.py train' | wc -l)" -ge 3 ] || nohup bash /workspace/w.sh soft_d_anchor _s2 --no-facts --no-ref --ctx-n 0 --seed 2 > /dev/null 2>&1 &
