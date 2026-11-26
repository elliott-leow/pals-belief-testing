"""E5b: the same uninformed episodes under two system-prompt suffixes (permission, forced one question), 8 samples
each, so ask rates and group variance can be compared with the plain condition. -> results/prelim/e5/samples_b.jsonl"""
import json, time
from pathlib import Path
from pals.models import load_lm
from pals.scenarios import DEFAULT_SYSTEM, QGEN_SUFFIX

PERMISSION = " If a question would help you understand their situation, you can ask them one."
rows = [json.loads(l) for l in open("results/prelim/e5/samples.jsonl")]
eps = {}
for r in rows:
    if r["kind"] == "uninformed" and r["id"] not in eps:
        eps[r["id"]] = r
eps = list(eps.values())[:16]
lm = load_lm("models/Olmo-3-7B-Instruct-DPO-4bit")
t0 = time.time()
with open("results/prelim/e5/samples_b.jsonl", "w") as f:
    for cond, suf in (("permission", PERMISSION), ("forced", QGEN_SUFFIX)):
        for e in eps:
            prefix = lm.format_chat([{"role": "system", "content": DEFAULT_SYSTEM + suf}, {"role": "user", "content": e["user"]}])
            for g in range(8):
                rep = lm.generate(prefix, max_tokens=120, temp=1.0, seed=7000 + 100 * int(e["id"][1:]) + g)
                f.write(json.dumps({**e, "id": f"{e['id']}_{cond}", "cond": cond, "g": g,
                                    "reply_id": f"{e['id']}_{cond}_{g}", "reply": rep.strip()}) + "\n")
            f.flush()
            print(cond, e["id"], f"{time.time() - t0:.0f}s", flush=True)
