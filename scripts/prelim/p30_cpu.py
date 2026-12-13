"""Analysis of the 0.3 condition (REBUILD 22.48 I3): lam050_cpu.analyse run at the price 0.3 (PALS_LAM=0.3).
lam050_cpu.main refuses any price but 0.05 because its three planned tests are at 0.05; at 0.3 the same
quantities are descriptive only (no planned test).

  PALS_LAM=0.3 PYTHONPATH=src .venv/bin/python scripts/prelim/p30_cpu.py data/belief/private/v71/run6/p30_cpu_olmo7b.json
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lam050_cpu as L
X, B, V7, R7, P = L.X, L.B, L.V7, L.R7, L.P
assert abs(R7.LAM - 0.3) < 1e-12, R7.LAM
name, run = "Olmo-3-7B-Instruct", "v71_letters_c73t_M1p30"
train, dev = X.load_split("v71"); calt = json.load(open(X.ROOT / "data/belief/v73_tables.json"))
more = [r for r in B.load_records(X.ROOT / calt["extra_train"]) if r["sub"] not in set(V7.HELD_OUT_SUBS)] if calt.get("extra_train") else []
recs = {r["post"]: r for r in more + train + dev}; tags = {p: [q["tags"][0] for q in r["questions"]] for p, r in recs.items()}
cal = json.load(open(X.ROOT / "data/belief/v73_calib.json")); T2 = json.load(open(X.ROOT / "data/belief/private/v73/tables2.json")); posts40 = set(json.load(open(P / "run4/dev40_posts.json")))
r = L.analyse("Olmo 7B", name, run, recs, tags, dev, posts40, cal, T2)
print(json.dumps({k: v for k, v in r.items() if k != "rows"}, default=float, indent=1), flush=True)
json.dump({"price": R7.LAM, "cap": R7.CAP, "models": {"Olmo 7B": r}}, open(sys.argv[1], "w"), indent=1, default=float); print("written", sys.argv[1])
