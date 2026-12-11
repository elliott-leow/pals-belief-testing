import sys, json
from pathlib import Path
d = Path(sys.argv[1]).resolve()
def kind(n):
    n = n.replace("audit_in_", "read_")
    if n.startswith("real_read_first"): return "first_real"
    if n.startswith("real_read_final"): return "final_real"
    if n.startswith("loop_read_person"): return "person"
    if n.startswith("loop_read_turn"): return "turn"
    return "final" if "final" in n else "first"
def done(f, o):
    try: return len(json.load(open(o))) == len(json.load(open(f)))
    except Exception: return False
for f in sorted(d.glob("*.json")):
    n = f.name
    if n.endswith("read_key.json"): continue
    if "audit_in_" in n: o, m = d / n.replace("audit_in_", "audit_", 1), "opus"
    elif "read_" in n: o, m = d / n.replace("read_", "tags_", 1), "haiku"
    else: continue
    if not done(f, o): print(m, kind(n), f, o, sep="\t")
