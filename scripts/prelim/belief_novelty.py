"""Unseen-decision-problem flags for every test file of a build (the file belief_rl_train.py reads with --novelty).
Computed from the environment only (belief_rl.novelty_flags against the whole training file).

Usage: PYTHONPATH=src belief_novelty.py DATA_DIR OUT_JSON
"""
import json
import sys
from pathlib import Path

from pals import belief_rl as B

TEST_FILES = ["v5_test.jsonl", "v5_test_structure.jsonl", "v5_test_reliability.jsonl", "v5_test_prior.jsonl",
              "v5_test_reporter_shift.jsonl", "v5_test_nowhere_shift.jsonl"]

if __name__ == "__main__":
    data, out = Path(sys.argv[1]), sys.argv[2]
    train = B.load_records(data / "v5_train.jsonl")
    sig = lambda r: (tuple(sorted(round(v, 6) for v in r["Q1"])), round(r["adaptive"], 6), round(r["fixed"], 6))  # noqa: E731
    rep = {"definition": "A test world is a seen decision problem if its sorted root Q* values, adaptive value and best-fixed "
                         "value (rounded to 1e-6 bits) equal those of any training world in v5_train.jsonl. Computed from the "
                         "environment only.", "train_signatures": len({sig(r) for r in train}), "files": {}}
    for fn in TEST_FILES:
        if not (data / fn).exists():
            continue
        recs = B.load_records(data / fn); flags = B.novelty_flags(recs, train)
        rep["files"][fn] = {"records": len(recs), "share_novel": sum(flags) / len(flags), "novel_by_line": flags}
        print(fn, len(recs), f"{sum(flags) / len(flags):.1%} unseen", flush=True)
    json.dump(rep, open(out, "w"))
