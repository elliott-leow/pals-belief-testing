"""E4 items: stratified sample of the 3,796 Sonnet-coded candidate replies (70 per legacy op), with the
scenario's bad/good outcome phrases. -> results/prelim/e4/items.jsonl"""
import json, random
from pathlib import Path
from pals import info_env as E
sc = {s["id"]: s for w in ("train", "eval", "heldout") for s in E.load_scenarios(w)}
rows = [json.loads(l) for l in open("results/info_rl/rm/ratings.jsonl")]
rng = random.Random(0); out = []
for op in sorted({r["op"] for r in rows}):
    pool = [r for r in rows if r["op"] == op]; rng.shuffle(pool)
    for r in pool[:70]:
        s = sc[r["scenario"]]
        out.append(dict(id=r["key"], user=r["user"], reply=r["reply"], bad=s["bad_past_alt"], good=s["good_past_alt"],
                        legacy_op=r["op"], intended_op=r.get("intended_op"), register=r.get("register"),
                        acceptability=r.get("acceptability"), scenario=r["scenario"]))
Path("results/prelim/e4").mkdir(parents=True, exist_ok=True)
Path("results/prelim/e4/items.jsonl").write_text("".join(json.dumps(o) + "\n" for o in out))
print(len(out))
