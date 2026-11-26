"""E8: readers against hand labels on the 128 forced model replies. Usage: e8_real_replies.py tune|test
tune = episodes e0-e7, test = e8-e15 (test is only looked at once the prompts are frozen).
A reply counts as credited when both readers parse it as a single faithful evidence request."""
import json, sys
from pathlib import Path
from pals.grammar_qop import PROMPT_VERSION, canonical, parse_many
split = sys.argv[1]
lab = json.load(open("results/prelim/e5/forced_hand_labels.json"))["labels"]
rows = [json.loads(l) for l in open("results/prelim/e5/samples_b.jsonl") if '"forced"' in l]
rows = [r for r in rows if (int(r["id"].split("_")[0][1:]) < 8) == (split == "tune")]
items = [dict(id=r["reply_id"], user=r["user"], reply=r["reply"], bad=r["bad"], good=r["good"]) for r in rows]
P = {m: parse_many(items, m, cache=Path(f"results/prelim/e5/parse_{m}.cache")) for m in ("claude-sonnet-5-5", "claude-opus-5-5")}
S, O = P["claude-sonnet-5-5"], P["claude-opus-5-5"]
ok = lambda p: bool(p) and p.get("kind") == "evidence" and bool(p.get("faithful"))
tp = fp = fn = tn = 0
for r in rows:
    i = r["reply_id"]; c = ok(S[i]) and ok(O[i]); y = lab[i]
    tp += c and y; fp += c and not y; fn += (not c) and y; tn += (not c) and (not y)
    if c != y:
        print("FP" if c else "FN", canonical(S[i]), canonical(O[i]), "|", r["reply"][:150].replace("\n", " "))
print(f"{split} [{PROMPT_VERSION}]: n={len(rows)} labelled evidence={tp + fn} credited={tp + fp} recall={tp / max(tp + fn, 1):.2f} precision={tp / max(tp + fp, 1):.2f}")
