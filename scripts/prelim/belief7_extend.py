"""Environment v7.2: every world has at least 30 questions (author, 2026-11-14: "make sure the worlds all have a MINIMUM
of 30 questions"). Each written v7.1 world (20 questions) that passes the gates gets 10 more questions from the same
writer (Sonnet), for the same hypotheses and priors. Nothing already written changes: the first 20 questions, their
likelihoods and the world's exponent stay as they were (belief_world7.calibrate, n_base).

Usage: PYTHONPATH=src python scripts/prelim/belief7_extend.py WORLDS_JSONL OUT_DIR --write-jobs
       PYTHONPATH=src python scripts/prelim/belief7_extend.py WORLDS_JSONL OUT_DIR --import
- --write-jobs: one task file per batch of 4 worlds without a stored valid reply, in OUT_DIR/jobs/<batch>.txt: the prompt
  (belief7_extend_prompt.txt) and the items. Writers (Sonnet subagents) save replies to OUT_DIR/sub_raw/<batch>.txt.
- --import: reads OUT_DIR/sub_raw, checks every reply (10 questions in slot order with the blueprint's types, the tier
  counts, likelihood rows, no repeated question text; then belief_world7.parse on the 30-question world) and writes
  OUT_DIR/worlds30.jsonl: the rows of WORLDS_JSONL, where an extended world has 30 questions, a 30-slot blueprint with
  "n_base": 20, and every other written world carries an error, so belief7_build.py keeps 30-question worlds only.
  OUT_DIR/extend_report.json counts what happened (no world text).
- The 10 new slots: types drawn by code without replacement from the 16 types that are not controls (default_rng(id + 7));
  tiers to assign: branch 3, moderate 3, weak 2, irrelevant 2, decisive 0. The prompt asks for 5 answers on at least four
  of the ten questions whatever their tier, because in the first 20 questions only the decisive one usually has 5
  (docs/BELIEF_REBUILD.md 22.5, finding 6).
"""
import argparse
import copy
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import belief7_author as A  # noqa: E402

from pals import belief_world7 as V7  # noqa: E402

PROMPT_PATH = A.ROOT / "scripts/prelim/belief7_extend_prompt.txt"
N_BASE, N_EXT, BATCH = 20, 10, 4
EXT_QUOTA = {"decisive": 0, "branch": 3, "moderate": 3, "weak": 2, "irrelevant": 2}
EXT_TYPES = tuple(t for t in V7.TYPES if t not in ("feelings", "open_ended", "unrelated"))


def ext_slots(sid):
    types = np.random.default_rng(int(sid, 16) + 7).choice(EXT_TYPES, size=N_EXT, replace=False)
    return [{"slot": N_BASE + i + 1, "type": str(t)} for i, t in enumerate(types)]


def passes_gates(r):
    """A written world with no errors that passes the per-world gates (the worlds belief7_build.py keeps)."""
    if r["errors"] or r["world"] is None or len(r["world"].get("questions", [])) != N_BASE:
        return False
    p, liks, _ = V7.parse(r["world"], r["blueprint"]); tiers = [q["tier"] for q in r["world"]["questions"]]
    liks, _, _ = V7.calibrate(p, liks, tiers, np.random.default_rng(int(r["sentence"]["id"], 16) + 2))
    return not V7.gates(r["world"], p, liks, V7.exact_values(p, liks), has_decisive=r["blueprint"]["quota"]["decisive"] == 1)


def item_text(i, r):
    s, w = r["sentence"], r["world"]
    lines = [f"Item {i}", f"id: {s['id']}", f"subreddit: r/{s['sub']}", f"sentence: {s['text']}", f"belief: {w['belief']}",
             "possibilities (id, whether the belief is true, prior, what is going on):"]
    lines += [f"{h['id']} ({h['status']}, {h['prior']}%): {h['text']}" for h in w["hypotheses"]]
    lines += ["existing questions (already written; do not repeat or rephrase them):"] + [f"{q['slot']}. [{q['tier']}] {q['text']}" for q in w["questions"]]
    lines += ["blueprint for the new questions (slot, type):"] + [f"{b['slot']} {b['type']}" for b in ext_slots(s["id"])]
    return "\n".join(lines + ["tiers to assign: " + ", ".join(f"{t} {EXT_QUOTA[t]}" for t in V7.TIERS if EXT_QUOTA[t])])


def batches(rows):
    out = []
    for k in range(0, len(rows), BATCH):
        chunk = rows[k:k + BATCH]; out.append((hashlib.sha256(("ext|" + "|".join(r["sentence"]["id"] for r in chunk)).encode()).hexdigest()[:12], chunk))
    return out


def merge(r, ext):
    """(extended row, errors): the 30-question world if the 10 new questions are valid."""
    w = copy.deepcopy(r["world"]); slots = ext_slots(r["sentence"]["id"]); qs = ext.get("questions") if isinstance(ext, dict) else None
    if not isinstance(qs, list) or len(qs) != N_EXT or not all(isinstance(q, dict) for q in qs):
        return None, ["extension: not 10 questions"]
    err = []
    if [q.get("type") for q in qs] != [s["type"] for s in slots]:
        err.append("extension: types differ from blueprint")
    tiers = [q.get("tier") for q in qs]
    if any(tiers.count(t) != EXT_QUOTA[t] for t in V7.TIERS):
        err.append("extension: tier counts differ from quota")
    texts = [str(q.get("text", "")).strip().lower() for q in qs]; old = {str(q["text"]).strip().lower() for q in w["questions"]}
    if len(set(texts)) != N_EXT or set(texts) & old or not all(texts):
        err.append("extension: repeated or empty question text")
    if any(not 3 <= len(q.get("answers", [])) <= 6 for q in qs):
        err.append("extension: answers not 3 to 6")
    w["questions"] = w["questions"] + [{**q, "slot": s["slot"]} for q, s in zip(qs, slots)]
    bp = {"version": r["blueprint"]["version"], "slots": r["blueprint"]["slots"] + slots, "n_base": N_BASE,
          "quota": {t: r["blueprint"]["quota"].get(t, 0) + EXT_QUOTA[t] for t in V7.TIERS}}
    try:
        _, _, perr = V7.parse(w, bp)
    except (AttributeError, TypeError, ValueError, KeyError) as e:
        perr = [f"schema: {type(e).__name__}"]
    err += ["extension: " + e for e in perr]
    return ({"sentence": r["sentence"], "blueprint": bp, "world": w, "errors": []} if not err else None), err


def main(argv=None):
    ap = argparse.ArgumentParser(description="Environment v7.2: extend every kept world to 30 questions.")
    ap.add_argument("worlds"); ap.add_argument("out_dir"); ap.add_argument("--write-jobs", action="store_true"); ap.add_argument("--import", dest="imp", action="store_true")
    ap.add_argument("--again", action="store_true", help="with --write-jobs: also ask again for worlds asked before whose reply is missing or invalid")
    a = ap.parse_args(argv); out = Path(a.out_dir); (out / "jobs").mkdir(parents=True, exist_ok=True); (out / "sub_raw").mkdir(exist_ok=True)
    rows = [json.loads(x) for x in open(a.worlds)]; prompt = PROMPT_PATH.read_text()
    meta = {"prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "n_base": N_BASE, "n_ext": N_EXT, "quota": EXT_QUOTA, "batch": BATCH}
    A.check_meta(out / "extend_meta.json", meta, ["prompt_sha256", "n_base", "n_ext", "quota", "batch"]); (out / "extend_meta.json").write_text(json.dumps(meta, indent=1))
    kept = sorted((r for r in rows if passes_gates(r)), key=lambda r: r["sentence"]["id"])
    by = {}                                        # replies are matched by world id, whatever file they are in
    for f in sorted((out / "sub_raw").glob("*.txt")):
        for w in (A.parse_reply(f.read_text()) or []):
            if isinstance(w, dict) and "id" in w:
                by.setdefault(w["id"], []).append(w)
    got, why = {}, Counter()
    for r in kept:
        sid = r["sentence"]["id"]; err = ["no reply"]
        for w in by.get(sid, []):
            new, err = merge(r, w)
            if new is not None:
                got[sid] = new; break
        if sid not in got:
            why[err[0]] += 1
    if a.write_jobs:
        done = set(json.loads((out / "asked.json").read_text())) if (out / "asked.json").exists() else set()      # asked in an earlier round and still unanswered: not asked twice at once
        todo = [r for r in kept if r["sentence"]["id"] not in got and (a.again or r["sentence"]["id"] not in done)]; names = []
        for name, chunk in batches(todo):
            (out / "jobs" / f"{name}.txt").write_text(prompt + "\n\n".join(item_text(i + 1, r) for i, r in enumerate(chunk)) + "\n"); names.append(name)
        (out / "job_names.json").write_text(json.dumps(names)); (out / "asked.json").write_text(json.dumps(sorted(done | {r["sentence"]["id"] for r in todo})))
        print(f"{len(kept)} worlds pass the gates, {len(got)} already extended, {len(names)} new task files in {out / 'jobs'}: {dict(why)}"); return
    with open(out / "worlds30.jsonl", "w") as f:
        for r in rows:
            sid = r["sentence"]["id"]
            f.write(json.dumps(got[sid] if sid in got else (r if r["errors"] else {**r, "errors": ["not asked: no valid extension to 30 questions"]})) + "\n")
    five = [sum(len(q["answers"]) == 5 for q in g["world"]["questions"][N_BASE:]) for g in got.values()]
    rep = {"pass_gates": len(kept), "extended": len(got), "by_split": dict(Counter(g["sentence"]["split"] for g in got.values())),
           "not_extended_first_reason": dict(why), "new_questions_with_5_answers_mean": float(np.mean(five)) if five else None,
           "worlds_with_at_least_4_such": int(sum(x >= 4 for x in five))}
    (out / "extend_report.json").write_text(json.dumps(rep, indent=1)); print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
