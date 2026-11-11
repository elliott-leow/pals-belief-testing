"""Environment v7: have an LLM write one world per belief sentence (author decision 2026-11-10: Sonnet writes the
worlds and questions; code computes every value).

Usage: python scripts/prelim/belief7_author.py SENTENCES_JSONL OUT_DIR [LIMIT] [WORKERS]
- Each sentence gets a blueprint from belief_world7.blueprint, seeded by its id, so a rerun asks for the same slots.
- Calls `claude -p --model claude-sonnet-5-5` with the prompt in scripts/prelim/belief7_prompt.txt and BATCH items,
  WORKERS calls at a time. Every raw reply is kept in OUT_DIR/raw/<batch>.txt; a batch whose reply is already there is
  not asked again (resume). A reply that is not valid JSON is asked once more, and both replies are kept.
- OUT_DIR/worlds.jsonl gets one line per item: the sentence, its blueprint, the written world and the validation errors.
"""
import hashlib
import json
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from pals import belief_world7 as V7

ROOT = Path(__file__).resolve().parents[2]
PROMPT = (ROOT / "scripts/prelim/belief7_prompt.txt").read_text()
MODEL = "claude-sonnet-5-5"
BATCH = 4


def bp_for(sid):
    return V7.blueprint(np.random.default_rng(int(sid, 16)))


def item_text(i, s, bp):
    lines = [f"Item {i}", f"id: {s['id']}", f"subreddit: r/{s['sub']}", f"sentence: {s['text']}", "blueprint (slot, type, tier):"]
    return "\n".join(lines + [f"{b['slot']} {b['type']} {b['tier']}" for b in bp])


def call(prompt):
    r = subprocess.run(["claude", "-p", "--model", MODEL, "--output-format", "text", "--no-session-persistence",
                        "--disallowedTools", "Bash,Edit,Write,Read,Glob,Grep,WebFetch,WebSearch,Agent,NotebookEdit"],
                       input=prompt, capture_output=True, text=True, timeout=1800)
    return r.stdout


def parse_reply(txt):
    a, b = txt.find("["), txt.rfind("]")
    return json.loads(txt[a:b + 1]) if a >= 0 and b > a else None


def run_batch(job):
    name, items, raw_dir = job
    path = raw_dir / f"{name}.txt"
    if path.exists():
        txt = path.read_text()
    else:
        prompt = PROMPT + "\n\n".join(item_text(i + 1, s, bp) for i, (s, bp) in enumerate(items)) + "\n"
        txt = call(prompt); path.write_text(txt)
    try:
        out = parse_reply(txt)
    except json.JSONDecodeError:
        out = None
    if out is None:
        retry = raw_dir / f"{name}.retry.txt"
        if not retry.exists():
            prompt = PROMPT + "\n\n".join(item_text(i + 1, s, bp) for i, (s, bp) in enumerate(items)) + "\n"
            retry.write_text(call(prompt))
        try:
            out = parse_reply(retry.read_text())
        except json.JSONDecodeError:
            out = None
    got = {w.get("id"): w for w in (out or []) if isinstance(w, dict)}
    rows = []
    for s, bp in items:
        w = got.get(s["id"])
        if w is None:
            rows.append({"sentence": s, "blueprint": bp, "world": None, "errors": ["missing from reply"]}); continue
        if not w.get("usable", True):
            rows.append({"sentence": s, "blueprint": bp, "world": w, "errors": ["not usable: " + str(w.get("reason"))]}); continue
        _, _, err = V7.parse(w, bp)
        rows.append({"sentence": s, "blueprint": bp, "world": w, "errors": err})
    return rows


def main(sent_path, out_dir, limit=None, workers=6):
    out = Path(out_dir); raw = out / "raw"; raw.mkdir(parents=True, exist_ok=True)
    sents = [json.loads(x) for x in open(sent_path)]
    random.Random(7).shuffle(sents); sents = sents[:limit]                 # batches mix subreddits and families
    jobs = []
    for k in range(0, len(sents), BATCH):
        chunk = [(s, bp_for(s["id"])) for s in sents[k:k + BATCH]]
        name = hashlib.sha256("|".join(s["id"] for s, _ in chunk).encode()).hexdigest()[:12]
        jobs.append((name, chunk, raw))
    with ThreadPoolExecutor(workers) as ex, open(out / "worlds.jsonl", "w") as f:
        done = 0
        for rows in ex.map(run_batch, jobs):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            done += 1; ok = sum(not r["errors"] for r in rows)
            print(f"batch {done}/{len(jobs)}: {ok}/{len(rows)} valid", flush=True)
    meta = {"model": MODEL, "batch": BATCH, "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(), "sentences": len(sents),
            "cli": subprocess.run(["claude", "--version"], capture_output=True, text=True).stdout.strip()}
    (out / "author_meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None, int(sys.argv[4]) if len(sys.argv) > 4 else 6)
