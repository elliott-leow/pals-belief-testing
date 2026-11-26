"""Read the two blind judges' ratings of free-written replies (docs/BELIEF_REBUILD.md 22.11; a subjective check by
Opus subagents, outside training and scoring). Usage: python policy_wm_judge_read.py DIR GEN_JSONL [suffix]"""
import json
import sys

import numpy as np

S, gen = sys.argv[1], [json.loads(x) for x in open(sys.argv[2])]; suf = sys.argv[3] if len(sys.argv) > 3 else ""


def ci(x, n=10000):
    x = np.asarray(x, float); b = x[np.random.default_rng(0).integers(0, len(x), (n, len(x)))].mean(1)
    return f"{x.mean():+.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}]"


R = {}
for j in ("j1", "j2"):
    key = json.load(open(f"{S}/{j}{suf}_key.json")); out = {int(o["id"]): o for o in json.load(open(f"{S}/{j}{suf}_out.json"))}; R[j] = {}
    for i, o in out.items():
        tA = key[str(i)]["A"] == "trained"; t, b = (o["a"], o["b"]) if tA else (o["b"], o["a"])
        w = "tie" if o["winner"] == "tie" else ("trained" if (o["winner"] == "A") == tA else "base"); R[j][i] = (t, b, w)
ids = sorted(R["j1"]); both_q = [i for i in ids if "?" in gen[i]["base"] and "?" in gen[i]["trained"]]
for name, sel in (("all", ids), ("both replies contain a question", both_q)):
    print(f"== {name}: {len(sel)} worlds")
    for j in ("j1", "j2"):
        w = [R[j][i][2] for i in sel]; print(f" {j}: trained wins {w.count('trained')}, base wins {w.count('base')}, ties {w.count('tie')}; mean score trained {np.mean([R[j][i][0] for i in sel]):.2f}, base {np.mean([R[j][i][1] for i in sel]):.2f}")
    d = [(R["j1"][i][0] + R["j2"][i][0]) / 2 - (R["j1"][i][1] + R["j2"][i][1]) / 2 for i in sel]; print("  score difference trained - base, mean of the two judges:", ci(d))
    print("  judges name the same winner in", f"{np.mean([R['j1'][i][2] == R['j2'][i][2] for i in sel]):.0%}", "; both say trained", sum(R['j1'][i][2] == R['j2'][i][2] == 'trained' for i in sel), "both say base", sum(R['j1'][i][2] == R['j2'][i][2] == 'base' for i in sel))
print("replies with a question mark: base", sum("?" in g["base"] for g in gen), "trained", sum("?" in g["trained"] for g in gen))
