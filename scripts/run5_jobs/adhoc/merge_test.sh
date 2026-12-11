#!/bin/bash
source /workspace/pals/scripts/run5_jobs/env.sh >/dev/null 2>&1; cd /workspace/pals
python scripts/prelim/policy_wm_final.py --model $M7 --run v71_letters_c73t --arm soft_d_anchor_hintS --split test --merge --splits test --run4 soft_d_anchor 2>&1 | grep -a "^CLAIMS" > /workspace/logs/exam_claims_test_interim.log
python3 - <<'P'
import json
d=json.loads(open("/workspace/logs/exam_claims_test_interim.log").read().split(" ",2)[2])
print("worlds",d["worlds"],"share of best plan",d["share of the best plan"])
for k,v in d["values"].items(): print(k, v["mean"], v["interval"])
for k,v in d["claims"].items(): print(k, "|", v["mean"], v["interval"], "p",v["p_one_sided"], "holm4",v["p_holm"], v["met"])
P
