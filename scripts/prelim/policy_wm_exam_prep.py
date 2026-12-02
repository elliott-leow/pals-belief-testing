"""REBUILD 22.34 (xv): the second writer's tables for the final exam, prepared by script. The experimenter does not read the worlds or the tables.

  inputs   the test split outside the held-out forums and every world of the two held-out forums -> data/belief/private/v71/exam/ww<nn>.json
           (12 worlds a file, the layout of local/truth/second/all), key.json and the instructions of 22.16 unchanged. Prints counts only.
  collect  the writers' replies (ww<nn>_out.json) checked as in policy_wm_tables2.collect and merged with the tables of record into
           data/belief/private/v73/tables2_exam.json (same exponent and prior temperature: no refit), with the pointer data/belief/v73_exam_tables.json.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402

from pals import belief_rl as B  # noqa: E402
from pals import belief_world7 as V7  # noqa: E402

D = X.ROOT / "data/belief/private/v71/exam"


def worlds():
    held = set(V7.HELD_OUT_SUBS); rd = lambda f: B.load_records(X.DATA / f)  # noqa: E731
    test = [r for r in rd("v7_test.jsonl") if r["sub"] not in held]; ho = [r for f in ("v7_train.jsonl", "v7_val.jsonl", "v7_test.jsonl") for r in rd(f) if r["sub"] in held]
    seen = set(); out = []
    for r in test + ho:
        if r["post"] not in seen:
            seen.add(r["post"]); out.append(r)
    return out, len(test), len(ho)


def main():
    cmd = sys.argv[1]; ws, nt, nh = worlds(); D.mkdir(parents=True, exist_ok=True)
    if cmd == "inputs":
        key = {}
        for n in range(0, len(ws), 12):
            items = []
            for i, r in enumerate(ws[n:n + 12]):
                key[str(n + i)] = r["post"]
                items.append({"id": n + i, "sentence": r["sentence"], "belief": r["belief"], "hypotheses": [{"id": f"H{h + 1}", "text": x["text"]} for h, x in enumerate(r["hypotheses"])],
                              "questions": [{"index": q, "type": x["tags"][0], "text": x["text"], "answers": x["answer_texts"]} for q, x in enumerate(r["questions"])]})
            json.dump(items, open(D / f"ww{n // 12:02d}.json", "w"), indent=1)
        json.dump(key, open(D / "key.json", "w")); shutil.copy(X.ROOT / "data/belief/private/v71/local/truth/second/INSTRUCTIONS.txt", D / "INSTRUCTIONS.txt")
        print("exam worlds:", len(ws), "(test split outside the held-out forums:", nt, "; held-out forums:", nh, ") in", (len(ws) + 11) // 12, "files")
    else:
        key = json.load(open(D / "key.json")); W = {r["post"]: r for r in ws}; T, bad = {}, []
        for f in sorted(D.glob("ww*_out.json")):
            for o in json.load(open(f)):
                post = key[str(o["id"])]; r = W[post]
                try:
                    L = []
                    for q in range(len(r["questions"])):
                        rows = [np.maximum(np.array(o["lik"][str(q)][f"H{h + 1}"], float), 1.0) for h in range(len(r["hypotheses"]))]
                        assert all(len(x) == len(r["questions"][q]["answers"]) for x in rows); L.append([(x / x.sum()).tolist() for x in rows])
                    T[post] = L
                except (KeyError, AssertionError, TypeError, ValueError):
                    bad.append(o["id"])
        base = json.load(open(X.ROOT / "data/belief/private/v73/tables2.json")); assert not set(T) & set(base["lik"])
        json.dump({**base, "lik": {**base["lik"], **T}}, open(X.ROOT / "data/belief/private/v73/tables2_exam.json", "w"))
        cal = json.load(open(X.ROOT / "data/belief/v73_tables.json")); json.dump({**cal, "tables": "data/belief/private/v73/tables2_exam.json"}, open(X.ROOT / "data/belief/v73_exam_tables.json", "w"), indent=1)
        print("tables written for", len(T), "of", len(ws), "exam worlds; unusable replies:", len(bad), sorted(bad)[:20])


if __name__ == "__main__":
    main()
