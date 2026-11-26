"""Environment v7.1: have an LLM write one world per belief sentence (author decision 2026-11-10: Sonnet writes the
worlds and questions; code computes every value).

Usage: python scripts/prelim/belief7_author.py SENTENCES_JSONL OUT_DIR [--limit N] [--workers 4] [--splits train,val,test]
                                               [--prompt PATH] [--model claude-sonnet-5-5] [--offline]
                                               [--write-jobs DIR] [--import-dir DIR]
- Sentences are filtered by split, then shuffled with random.Random(7), so batches (named by the sha of their sentence
  ids) are the same on every run. Each sentence gets a v7.1 blueprint from belief_world7.blueprint, seeded by its id:
  the slot types and the tier quota; the writer assigns the tiers.
- Calls `claude -p --model MODEL` with the prompt (default scripts/prelim/belief7_prompt.txt) and BATCH items, WORKERS
  calls at a time. Every raw reply is kept in OUT_DIR/raw/<batch>.txt; a batch whose reply is already there is not asked
  again (resume). A reply that is not valid JSON is asked once more, and both replies are kept.
- Usage limits: an empty reply, or one with no JSON array that mentions a session, usage or rate limit, is never stored
  (a stored one counts as absent). After the first such reply no new call starts; the batches not asked get rows with
  errors ["not asked: limit"], the script prints "LIMIT: ..." and exits 3. Rerun the same command to continue.
- Other writers (author 2026-11-12: Sonnet subagents instead of the CLI): --write-jobs DIR writes the exact prompt of every
  batch without a stored reply as DIR/<batch>.txt and stops; --import-dir DIR copies replies written there (a JSON array
  with exactly the batch's ids) into OUT_DIR/raw and lists them in OUT_DIR/external_replies.json; --offline never calls
  the CLI, so batches without a stored reply stay "not asked".
- OUT_DIR/worlds.jsonl gets one line per item: the sentence, its blueprint, the written world and the validation errors.
  OUT_DIR/author_meta.json records the model, prompt hash and blueprint version; a rerun into an OUT_DIR written with
  another prompt, model or blueprint version is refused, because stored replies would be reused for the wrong prompt.
"""
import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from pals import belief_world7 as V7

ROOT = Path(__file__).resolve().parents[2]
PROMPT_PATH = ROOT / "scripts/prelim/belief7_prompt.txt"
MODEL = "claude-sonnet-5-5"
BATCH = 4
BLUEPRINT_VERSION = "7.1"
NOT_ASKED = "not asked: limit"
LIMIT_RE = re.compile(r"session limit|usage limit|rate limit", re.I)


def bp_for(sid):
    return V7.blueprint(np.random.default_rng(int(sid, 16)))


def item_text(i, s, bp):
    lines = [f"Item {i}", f"id: {s['id']}", f"subreddit: r/{s['sub']}", f"sentence: {s['text']}", "blueprint (slot, type):"]
    tiers = "tiers to assign: " + ", ".join(f"{t} {bp['quota'][t]}" for t in V7.TIERS)
    return "\n".join(lines + [f"{b['slot']} {b['type']}" for b in bp["slots"]] + [tiers])


def call(prompt, model):
    """One `claude -p` call; tests replace this function. A timeout, or a failed call with no JSON array in its output,
    returns "", which counts as a limit reply: never stored, so a rerun asks again."""
    try:
        r = subprocess.run(["claude", "-p", "--model", model, "--output-format", "text", "--no-session-persistence",
                            "--disallowedTools", "Bash,Edit,Write,Read,Glob,Grep,WebFetch,WebSearch,Agent,NotebookEdit"],
                           input=prompt, capture_output=True, text=True, timeout=1800)
    except subprocess.TimeoutExpired:
        return ""
    return r.stdout if r.returncode == 0 or "[" in r.stdout else ""


def cli_version():
    return subprocess.run(["claude", "--version"], capture_output=True, text=True).stdout.strip()


def is_limit(txt):
    """An empty reply, or a usage-limit notice (no JSON array, mentions a session, usage or rate limit)."""
    return not txt.strip() or ("[" not in txt and bool(LIMIT_RE.search(txt)))


def ask(path, prompt, ctx):
    """The reply stored at path, or a new one from the CLI (stored unless it is a limit reply; a stored limit reply counts
    as absent). Returns None, without calling, once any call of this run has hit a limit."""
    txt = path.read_text() if path.exists() else ""
    if not is_limit(txt):
        return txt
    if ctx["stop"].is_set():
        return None
    txt = call(prompt, ctx["model"])
    if is_limit(txt):
        ctx["stop"].set(); return None
    path.write_text(txt); return txt


def parse_reply(txt):
    a, b = txt.find("["), txt.rfind("]")
    try:
        out = json.loads(txt[a:b + 1]) if a >= 0 and b > a else None
    except ValueError:
        return None
    return out if isinstance(out, list) else None


def reply(name, prompt, raw_dir, ctx):
    """A batch's reply as a JSON array (None if unusable); a reply that is not valid JSON is asked once more.
    Returns (array, limited): limited is True when a usage limit stopped the run before a usable reply."""
    out = None
    for path in (raw_dir / f"{name}.txt", raw_dir / f"{name}.retry.txt"):
        txt = ask(path, prompt, ctx)
        if txt is None:
            return None, True
        out = parse_reply(txt)
        if out is not None:
            break
    return out, False


def check_meta(path, meta, keys):
    """Refuse an OUT_DIR whose stored replies were written with other settings: they would be reused for the wrong prompt."""
    old = json.loads(path.read_text()) if path.exists() else None
    diff = [k for k in keys if old is not None and old.get(k) != meta[k]]
    if diff:
        sys.exit(f"{path.parent} holds replies written with a different {', '.join(diff)}; use a new OUT_DIR")


def run_batch(job):
    name, items, raw_dir, ctx = job
    prompt = ctx["prompt"] + "\n\n".join(item_text(i + 1, s, bp) for i, (s, bp) in enumerate(items)) + "\n"
    out, limited = reply(name, prompt, raw_dir, ctx)
    if limited:
        return [{"sentence": s, "blueprint": bp, "world": None, "errors": [NOT_ASKED]} for s, bp in items]
    got = {w.get("id"): w for w in (out or []) if isinstance(w, dict)}
    rows = []
    for s, bp in items:
        w = got.get(s["id"])
        if w is None:
            rows.append({"sentence": s, "blueprint": bp, "world": None, "errors": ["missing from reply"]}); continue
        if not w.get("usable", True):
            rows.append({"sentence": s, "blueprint": bp, "world": w, "errors": ["not usable: " + str(w.get("reason"))]}); continue
        try:
            _, _, err = V7.parse(w, bp)
        except (AttributeError, TypeError, ValueError, KeyError) as e:       # malformed JSON shapes never stop the run
            err = [f"schema: {type(e).__name__}"]
        rows.append({"sentence": s, "blueprint": bp, "world": w, "errors": err})
    return rows


def batches(sents, raw):
    jobs = []
    for k in range(0, len(sents), BATCH):
        chunk = [(s, bp_for(s["id"])) for s in sents[k:k + BATCH]]
        name = hashlib.sha256("|".join(s["id"] for s, _ in chunk).encode()).hexdigest()[:12]
        jobs.append((name, chunk, raw))
    return jobs


def write_jobs(jobs, prompt, job_dir):
    """One task file per batch that has no usable stored reply: the exact prompt run_batch would send. For writers that
    are not the CLI (author 2026-11-12: Sonnet subagents). Returns the batch names written."""
    job_dir.mkdir(parents=True, exist_ok=True); names = []
    for name, items, raw in jobs:
        if is_limit((raw / f"{name}.txt").read_text() if (raw / f"{name}.txt").exists() else ""):
            (job_dir / f"{name}.txt").write_text(prompt + "\n\n".join(item_text(i + 1, s, bp) for i, (s, bp) in enumerate(items)) + "\n")
            names.append(name)
    return names


def import_replies(jobs, src, out):
    """Copy replies written outside this script (src/<batch>.txt) into raw/ when the batch has no usable stored reply and
    the file is a JSON array holding exactly the batch's ids. Their hashes go to OUT_DIR/external_replies.json.
    Returns (imported, refused) batch names."""
    log_path = out / "external_replies.json"; log = json.loads(log_path.read_text()) if log_path.exists() else {}; done, bad = [], []
    for name, items, raw in jobs:
        f, dst = src / f"{name}.txt", raw / f"{name}.txt"
        if not f.exists() or not is_limit(dst.read_text() if dst.exists() else ""):
            continue
        txt = f.read_text(); arr = parse_reply(txt)
        if arr is None or sorted(str(w.get("id")) if isinstance(w, dict) else "" for w in arr) != sorted(s["id"] for s, _ in items):
            bad.append(name); continue
        dst.write_text(txt); log[name] = {"sha256": hashlib.sha256(txt.encode()).hexdigest(), "source": str(src)}; done.append(name)
    log_path.write_text(json.dumps(log, indent=1)); return done, bad


def main(argv=None):
    ap = argparse.ArgumentParser(description="Environment v7.1: Sonnet writes one world per belief sentence.")
    ap.add_argument("sentences"); ap.add_argument("out_dir")
    ap.add_argument("--limit", type=int); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--splits", default="train,val,test"); ap.add_argument("--prompt", default=str(PROMPT_PATH))
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--offline", action="store_true", help="never call the CLI: use only the replies stored in OUT_DIR/raw")
    ap.add_argument("--write-jobs", help="write a task file per batch without a stored reply into this folder, and stop")
    ap.add_argument("--import-dir", help="first copy valid replies written by another writer from this folder into OUT_DIR/raw")
    a = ap.parse_args(argv)
    if "sonnet" not in a.model:
        ap.error("the author requires a Sonnet model for all world writing")
    prompt = Path(a.prompt).read_text(); splits = [x for x in a.splits.split(",") if x]
    out = Path(a.out_dir); raw = out / "raw"; raw.mkdir(parents=True, exist_ok=True)
    meta = {"model": a.model, "batch": BATCH, "blueprint_version": BLUEPRINT_VERSION,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}
    mp = out / "author_meta.json"; check_meta(mp, meta, ("model", "blueprint_version", "prompt_sha256"))
    sents = [s for s in map(json.loads, open(a.sentences)) if s["split"] in splits]
    random.Random(7).shuffle(sents); sents = sents[:a.limit]                 # batches mix subreddits and families
    meta.update({"sentences": len(sents), "splits": splits, "workers": a.workers, "cli": cli_version()})
    mp.write_text(json.dumps(meta, indent=1))
    ctx = {"prompt": prompt, "model": a.model, "stop": threading.Event()}
    if a.write_jobs:
        print(f"{len(write_jobs(batches(sents, raw), prompt, Path(a.write_jobs)))} task files in {a.write_jobs}"); return 0
    if a.import_dir:
        done, bad = import_replies(batches(sents, raw), Path(a.import_dir), out); print(f"imported {len(done)} replies; refused {len(bad)}: {bad}", flush=True)
    if a.offline:
        ctx["stop"].set()
    jobs = [j + (ctx,) for j in batches(sents, raw)]; skipped = 0
    with ThreadPoolExecutor(a.workers) as ex, open(out / "worlds.jsonl", "w") as f:
        for done, rows in enumerate(ex.map(run_batch, jobs), 1):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            skipped += rows[0]["errors"] == [NOT_ASKED]; ok = sum(not r["errors"] for r in rows)
            print(f"batch {done}/{len(jobs)}: {ok}/{len(rows)} valid", flush=True)
    meta["not_asked_batches"] = skipped; mp.write_text(json.dumps(meta, indent=1))
    if skipped:
        print(f"LIMIT: {skipped} batches not asked; rerun the same command to continue", flush=True); return 3
    print("DONE", flush=True); return 0


if __name__ == "__main__":
    sys.exit(main())
