"""The 7B twin of the 32B run: the 7B's read-out cut to the worlds `policy_wm_scale_read.py --train-n N` reads (same order)."""
import json, random, sys
from pathlib import Path
sys.path.insert(0, "scripts/prelim")
import policy_wm_exp as X
from pals import belief_rl as B, belief_world7 as V7
N = int(sys.argv[1]); src, dst = Path(sys.argv[2]), Path(sys.argv[3]); train, dev = X.load_split("v71")
fit = random.Random(26).sample(sorted(train, key=lambda r: r["post"]), 30); seen = {r["post"] for r in train + dev}
more = [r for r in B.load_records(X.ROOT / "data/belief/private/v73/new/build/v7_train.jsonl") if r["sub"] not in set(V7.HELD_OUT_SUBS) and r["post"] not in seen]
rest = sorted([r for r in train if r["post"] not in {x["post"] for x in fit}] + more, key=lambda r: r["post"]); random.Random(27).shuffle(rest)
keep = {r["post"] for r in dev + fit + rest[:N - 30]}; raw = json.load(open(src)); out = {k: v for k, v in raw.items() if k in keep}
assert len(out) == len(keep), (len(out), len(keep)); dst.mkdir(parents=True, exist_ok=True); json.dump(out, open(dst / "readout_base.json", "w")); print("twin read-out", len(out), "worlds ->", dst)
