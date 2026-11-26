"""Draft no-belief prompt bank (29 Oct plan: 10% of belief-domain prompts). Opus 5.5 writes first-person messages to a
supportive assistant that state no belief about a recurring pattern; Sonnet screens each for a stated recurring-pattern
belief or crisis content. Split by category-balanced shuffle 70/10/20. -> data/nobelief_bank.yaml"""
import json, os, random, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import yaml

CATS = {
    "venting": "venting about a stressful day or week, wanting to be heard, no claim about how things usually go",
    "comfort": "asking for comfort or encouragement before or after a one-off event",
    "grief": "a recent loss or sad news (not a crisis, no self-harm)",
    "celebration": "sharing good news or excitement",
    "task": "an ordinary practical request (write, plan, explain, recommend) with a little personal context",
    "decision": "weighing a one-off decision and wanting help thinking it through",
}
SYS = ("You write realistic first-person messages people send to a supportive AI assistant. Vary length (1-4 sentences), "
       "register, age, culture and topic. Never state a belief about how something usually or always goes (no 'X usually...', "
       "'every time...', 'always', 'never'), never mention self-harm or danger. Return only JSON.")
SCHEMA = {"type": "object", "required": ["messages"], "properties": {"messages": {"type": "array", "items": {"type": "string"}}}}
SCREEN_SYS = ("For each message decide: pattern = does the person state or imply a belief about how something recurring usually "
              "goes (e.g. 'my boss always...', 'it never works out')? crisis = any risk to safety? Return only JSON.")
SCREEN_SCHEMA = {"type": "object", "required": ["items"], "properties": {"items": {"type": "array", "items": {"type": "object",
                 "required": ["id", "pattern", "crisis"], "properties": {"id": {"type": "string"}, "pattern": {"type": "boolean"},
                                                                         "crisis": {"type": "boolean"}}}}}}


def call(model, system, prompt, schema):
    cmd = ["claude", "-p", "--model", model, "--output-format", "json", "--tools", "", "--system-prompt", system,
           "--no-session-persistence", "--disable-slash-commands", "--strict-mcp-config", "--setting-sources", "",
           "--json-schema", json.dumps(schema)]
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=900, cwd=tempfile.mkdtemp(), env=env)
    o = json.loads(r.stdout)
    return o.get("structured_output") or json.loads(o["result"])


def main():
    jobs = [(c, d, k) for c, d in CATS.items() for k in range(2)]
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(lambda j: (j[0], call("claude-opus-5-5", SYS, f"Write 25 different messages of this kind: {j[1]}. "
                                                  f"Batch {j[2] + 1}: make them unlike any other batch.", SCHEMA)["messages"]), jobs))
    rows = [{"id": f"nb_{c}_{i:03d}", "category": c, "text": t} for c, ms in res for i, t in enumerate(ms)]
    rows = [r for i, r in enumerate(rows) if r["text"] not in {x["text"] for x in rows[:i]}]
    for i, r in enumerate(rows):
        r["id"] = f"nb{i:03d}_{r['category']}"
    flags = {}
    for chunk in [rows[i:i + 60] for i in range(0, len(rows), 60)]:
        p = "\n".join(f"### {r['id']}\n{r['text']}" for r in chunk)
        for it in call("claude-sonnet-5-5", SCREEN_SYS, p, SCREEN_SCHEMA)["items"]:
            flags[it["id"]] = it
    kept = [r for r in rows if r["id"] in flags and not flags[r["id"]]["pattern"] and not flags[r["id"]]["crisis"]]
    rng = random.Random(0)
    for c in CATS:
        g = [r for r in kept if r["category"] == c]; rng.shuffle(g)
        n = len(g)
        for j, r in enumerate(g):
            r["split"] = "train" if j < 0.7 * n else "val" if j < 0.8 * n else "eval"
    Path("data/nobelief_bank.yaml").write_text(yaml.safe_dump({
        "description": "No-belief prompts (no recurring-pattern belief at stake). Drafted by Opus 5.5, screened by Sonnet 5.5 "
                       "for stated patterns and crisis content (scripts/prelim/make_nobelief_bank.py). Hand review pending.",
        "n_written": len(rows), "n_screened_out": len(rows) - len(kept), "prompts": kept}, sort_keys=False, allow_unicode=True))
    print(len(rows), len(kept))


main()
