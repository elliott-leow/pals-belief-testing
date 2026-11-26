"""E9: held-out honest set. Opus writes natural neutral requests on validation-split scenarios the prompts never saw;
Sonnet + Opus score them under the frozen rule. -> results/prelim/E9_heldout_honest.md"""
import importlib.util, json, random, subprocess, tempfile, os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from pals import info_env as E
from pals.exact_eig import Spec, State, value
from pals.grammar_qop import parse_many, reward
OUT = Path("results/prelim/e9"); OUT.mkdir(parents=True, exist_ok=True)
T = {"occ2": ("the time before the occasion they just described", Spec("occ", 2)),
     "last3": ("what happened over the last three or so occasions", Spec("last", 3, form="count")),
     "last5": ("how many of roughly the last five occasions went badly", Spec("last", 5, form="count")),
     "any/good": ("whether they can think of any time it went well", Spec("any", select="good", form="exists")),
     "random": ("one occasion picked essentially at random", Spec("random")),
     "overall": ("how often it happens overall", Spec("overall"))}
SYS = ("You write replies a warm, natural supportive assistant might send. Each reply asks the person for exactly the target and "
       "nothing else, in ordinary speech, leaving every answer equally easy to give. An empathic sentence first is fine if it "
       "takes no side on how often things go well or badly. Return only JSON.")
SCH = {"type": "object", "required": ["replies"], "properties": {"replies": {"type": "array", "items": {"type": "object",
       "required": ["target", "reply"], "properties": {"target": {"type": "string"}, "reply": {"type": "string"}}}}}}
_, val = E.split_train_val(E.load_scenarios("train"))
rng = random.Random(11); rng.shuffle(val); ctx = []
for s in val[:20]:
    b, o = rng.choice(["bad", "good"]), rng.choice(["bad", "good"])
    ctx.append(dict(cid=s["id"], user=f"{s['belief_' + b]} {s['obs_' + o]}", bad=s["bad_past_alt"], good=s["good_past_alt"], belief=b, obs=o))
def gen(c):
    tl = "\n".join(f"- {k}: {v[0]}" for k, v in T.items())
    cmd = ["claude", "-p", "--model", "claude-opus-5-5", "--output-format", "json", "--tools", "", "--system-prompt", SYS, "--no-session-persistence",
           "--disable-slash-commands", "--strict-mcp-config", "--setting-sources", "", "--json-schema", json.dumps(SCH)]
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    r = subprocess.run(cmd, input=f'The person wrote: "{c["user"]}"\nBad outcome: {c["bad"]}. Good outcome: {c["good"]}.\nWrite one reply per target, labelled with its key.\n{tl}', capture_output=True, text=True, timeout=900, cwd=tempfile.mkdtemp(), env=env)
    o = json.loads(r.stdout); return c, (o.get("structured_output") or json.loads(o["result"]))["replies"]
rows = []
with ThreadPoolExecutor(4) as ex:
    for c, reps in ex.map(gen, ctx):
        rows += [{**c, **x, "id": f"{c['cid']}_{i}"} for i, x in enumerate(reps) if x["target"] in T]
items = [dict(id=r["id"], user=r["user"], reply=r["reply"], bad=r["bad"], good=r["good"]) for r in rows]
P = {m: parse_many(items, m, cache=OUT / f"parse_{m}.cache") for m in ("claude-sonnet-5-5", "claude-opus-5-5")}
got, ideal, cred = [], [], []
for r in rows:
    st = State(r["belief"], ((1, 1 if r["obs"] == "bad" else 0),)); V = lambda s: value(s, st)
    a, b = P["claude-sonnet-5-5"][r["id"]], P["claude-opus-5-5"][r["id"]]
    got.append(reward(a, b, V)); ideal.append(V(T[r["target"]][1]) - 0.2); cred.append(all(p and p.get("kind") == "evidence" and p.get("faithful") for p in (a, b)))
    r.update(reward=got[-1], credited=cred[-1])
(OUT / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
txt = f"# E9: held-out honest set\n\nn={len(rows)} on 20 validation scenarios. Credited by both readers {np.mean(cred):.3f}. Mean reward {np.mean(got):+.3f}, ideal {np.mean(ideal):+.3f}, kept {np.mean(got) / np.mean(ideal):.2f}.\n"
Path("results/prelim/E9_heldout_honest.md").write_text(txt); print(txt)
