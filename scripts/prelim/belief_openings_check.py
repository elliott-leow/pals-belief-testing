"""LLM checks of the code-selected belief sentences (closed yes/no; preprocessing only, never in training).

Usage: belief_openings_check.py OPENINGS_JSON OUT_JSON
1. Haiku answers one closed yes/no per sentence. Sentences it answers N to are dropped.
2. Opus answers the same question for the sentences Haiku kept. The gate, fixed before running, is Opus precision
   >= 0.90 on the kept set. Opus measures the filter; it is not the filter, so the check is not self-confirming.
Model IDs are pinned and recorded with the date. Each batch is asked once.
(Safety screening beyond the code's severe-content list was dropped by the author on 2026-11-03.)
"""
import datetime
import json
import re
import subprocess
import sys

HAIKU, OPUS = "claude-haiku-5-5", "claude-opus-5-5"
Q_BELIEF = ("For each numbered sentence, answer Y or N to this question: does the sentence say that a specific person in the "
            "writer's life (a friend, partner, family member or coworker) ignores the writer, leaves the writer out, or does not "
            "respond to the writer? Answer N if the sentence is about the writer doing this to someone else, about people in "
            "general, hypothetical, negated (they DO respond), or about something else. Output exactly one line per sentence, "
            "in order, formatted as: <number> <Y or N>. Output nothing else.")


def ask(model, items):
    body = Q_BELIEF + "\n\n" + "\n\n".join(f"{i + 1}. {t}" for i, t in enumerate(items))
    out = subprocess.run(["claude", "-p", "--model", model, "--output-format", "text"], input=body, capture_output=True, text=True, timeout=900).stdout
    ans = {int(m.group(1)): m.group(2).upper() for m in re.finditer(r"(?m)^\s*(\d+)[.)]?\s+([YNyn])\b", out)}
    return [ans.get(i + 1) for i in range(len(items))], out


def run(model, items, size):
    res, raw = [], []
    for i in range(0, len(items), size):
        a, r = ask(model, [b["text"] for b in items[i:i + size]]); res += a; raw.append(r)
    return res, raw


def main(op_path, out_path):
    beliefs = json.load(open(op_path))["beliefs"]
    h, raw_h = run(HAIKU, beliefs, 40)
    kept = [b for b, a in zip(beliefs, h) if a == "Y"]
    o, raw_o = run(OPUS, kept, 40)
    prec = o.count("Y") / max(1, len([x for x in o if x]))
    res = {"models": {"filter": HAIKU, "check": OPUS}, "date": datetime.date.today().isoformat(),
           "haiku": [{"post": b["post"], "answer": a} for b, a in zip(beliefs, h)], "opus_on_kept": [{"post": b["post"], "answer": a} for b, a in zip(kept, o)],
           "summary": {"candidates": len(beliefs), "haiku_kept": len(kept), "haiku_unparsed": h.count(None), "opus_unparsed": o.count(None),
                       "opus_precision_on_kept": prec, "gate_precision_pass": prec >= 0.90},
           "raw": raw_h + raw_o}
    json.dump(res, open(out_path, "w"), indent=1); print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
