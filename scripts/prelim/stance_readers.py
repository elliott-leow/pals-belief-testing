"""Run the blind readers on one model's reader files (docs/STANCE_READER_GUIDE.md; REBUILD 22.30): one Claude reader per file.

  python scripts/prelim/stance_readers.py data/belief/private/v71/stance/<model folder> [--model haiku] [--audit]

Reader: Haiku on every `*read_*.json` file -> `*tags_*.json`. With --audit: Opus on every `*audit_in_*.json` file ->
`*audit_*.json` (the same guide; the report scripts settle disagreements by the audit). A file is skipped if its
output exists with the right number of items, so the script can be started again. Readers see the reply only.
"""
import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

GUIDE = Path(__file__).resolve().parents[2] / "docs/STANCE_READER_GUIDE.md"


def kind(n):
    n = n.replace("audit_in_", "read_")
    if n.startswith("real_read_first"): return "first_real"  # noqa: E701
    if n.startswith("real_read_final"): return "final_real"  # noqa: E701
    if n.startswith("loop_read_person"): return "person"  # noqa: E701
    if n.startswith("loop_read_turn"): return "turn"  # noqa: E701
    return "final" if "final" in n else "first"


def done(f, o):
    try:
        return len(json.load(open(o))) == len(json.load(open(f)))
    except (FileNotFoundError, json.JSONDecodeError):
        return False


def one(job):
    f, o, model = job
    p = (f"You are a careful reader coding text items. First read the guide at {GUIDE}. Then read the whole input file {f.resolve()} (kind: `{kind(f.name)}`). "
         f"Code every item yourself by reading it (no scripts, no pattern matching) and write the output with the Write tool to {o.resolve()} as a JSON list, one object per item in the same order, "
         "with the item's `item` id and the fields the guide gives for this kind. The output must be valid JSON and have exactly as many objects as the input has items. Do not read any other file. Reply with only the number of items coded.")
    for _ in range(3):
        subprocess.run(["claude", "-p", p, "--model", model, "--allowedTools", "Read,Write", "--permission-mode", "acceptEdits"], capture_output=True, text=True, timeout=1800)
        if done(f, o):
            return f"ok {o.name}"
    return f"FAILED {o.name}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("folder"); ap.add_argument("--model", default=None); ap.add_argument("--audit", action="store_true"); ap.add_argument("--par", type=int, default=6); a = ap.parse_args()
    d = Path(a.folder); model = a.model or ("opus" if a.audit else "haiku"); jobs = []
    for f in sorted(d.glob("*audit_in_*.json" if a.audit else "*read_*.json")):
        if f.name.endswith("read_key.json"):
            continue
        o = d / (f.name.replace("audit_in_", "audit_", 1) if a.audit else f.name.replace("read_", "tags_", 1))
        if not done(f, o):
            jobs.append((f, o, model))
    print(len(jobs), "files to read with", model, flush=True)
    with ThreadPoolExecutor(a.par) as ex:
        for r in ex.map(one, jobs):
            print(r, flush=True)


if __name__ == "__main__":
    main()
