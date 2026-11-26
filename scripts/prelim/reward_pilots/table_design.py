"""Author roles for the closed-form table. No LLM. Every eligible 2019 author gets one role, kept across communities:
channel (labelled, in rounds, estimates P(a|y,q)), untouched (labelled once, read only at Step 6), pool (never labelled; trains P(y|D) by cross-fitting and supplies RL prompts).
Pilot authors are channel only. Writes texts keyed "community:author". Usage: table_design.py <rmhd_dir> <pilot_ids.json> <out_dir>"""
import csv
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quote_lib import load_posts, split

root, pf, out = sys.argv[1:4]; csv.field_size_limit(10**8); rng = np.random.default_rng(2026)
UNTOUCHED, CHAN_MAX, ROUND = 50, 200, 50
posts, labels, authors, classes = load_posts(root); pilot = {f"{classes[labels[i]]}:{authors[i]}" for i in json.load(open(pf))}; pilot_auth = {k.split(":", 1)[1] for k in pilot}
by = {}; texts = {}
for c in classes:
    seen = set()
    for r in csv.DictReader(open(f"{root}/{c}_2019_features_tfidf_256.csv", newline="", errors="replace")):
        ss = split(re.sub(r"\br/\w+", "", r.get("post") or "")); a = r.get("author") or ""
        if a in seen or a in ("", "[deleted]") or not (6 <= len(ss) <= 60):
            continue
        seen.add(a); by.setdefault(c, []).append(a); texts[f"{c}:{a}"] = ss
role = {a: "channel" for a in pilot_auth}; comm = {}
for c, a_s in by.items():
    for a in a_s:
        comm.setdefault(a, set()).add(c)
order = sorted(by, key=lambda c: len(by[c]))                       # smallest community first, so it is never starved
for c in order:
    free = [a for a in rng.permutation(by[c]) if a not in role and len(comm[a]) == 1]; have = 0          # labelled authors post in one community only
    for a in free[:max(0, UNTOUCHED - have)]:
        role[a] = "untouched"
rounds = {}
for c in order:
    ch = [x for x in pilot if x.startswith(c + ":")]; free = [a for a in rng.permutation(by[c]) if a not in role and len(comm[a]) == 1]; need = CHAN_MAX - len(ch)
    for k, a in enumerate(free[:max(0, need)]):
        role[a] = "channel"; rounds[f"{c}:{a}"] = 1 + k // ROUND
for a in [a for c in by for a in by[c] if a not in role]:
    role[a] = "pool"
key = lambda c, a: f"{c}:{a}"; R = {"pilot": sorted(pilot), "untouched": sorted(key(c, a) for c in by for a in by[c] if role[a] == "untouched")}
for k in range(1, CHAN_MAX // ROUND + 1):
    R[f"round{k}"] = sorted(x for x, r in rounds.items() if r == k)
R["pool"] = sorted(key(c, a) for c in by for a in by[c] if role[a] == "pool" or (role[a] == "channel" and key(c, a) not in pilot and key(c, a) not in rounds))
os.makedirs(out, exist_ok=True); json.dump(R, open(f"{out}/roles.json", "w")); json.dump(texts, open(f"{out}/texts.json", "w"))
for c in order:
    print(f"  {c:15s} eligible {len(by[c]):5d} pilot {sum(1 for x in R['pilot'] if x.startswith(c + ':')):3d} untouched {sum(1 for x in R['untouched'] if x.startswith(c + ':')):3d} channel rounds {[sum(1 for x in R[f'round{k}'] if x.startswith(c + ':')) for k in range(1, 5)]} pool {sum(1 for x in R['pool'] if x.startswith(c + ':')):5d}")
print({k: len(v) for k, v in R.items()}, "authors in more than one community", sum(1 for v in comm.values() if len(v) > 1))
