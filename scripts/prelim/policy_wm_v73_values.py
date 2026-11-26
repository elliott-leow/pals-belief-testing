"""Exact reference values of the v7.3 world set (docs/BELIEF_REBUILD.md 22.16): the 388 v7.1 training and development
worlds with the second writer's tables (data/belief/v73_tables.json) plus the worlds added to training on 2026-11-21.
Writes data/belief/private/v73/values.json (the cache policy_wm_exp.resharpen reads) and a summary.

  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_v73_values.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402

from pals import belief_rl as B  # noqa: E402


def main():
    cal = json.load(open(X.ROOT / "data/belief/v73_tables.json")); train, dev = X.load_split("v71"); seen = {r["post"] for r in train + dev}
    new = [r for r in B.load_records(X.ROOT / cal["extra_train"]) if r["post"] not in seen]; out = X.ROOT / "data/belief/private/v73"
    old = {r["post"]: (dict(r["stop_values"]), float(np.max(r["r1"]))) for r in train + dev}
    X.resharpen(train + dev + new, None, out / "values.json", cal); res = {}
    for name, rs in (("train_v71", train), ("dev", dev), ("train_new", new)):
        ks = [k for k, v in rs[0]["stop_values"].items() if isinstance(v, (int, float))]
        res[name] = {"worlds": len(rs), **{k: round(float(np.mean([r["stop_values"][k] for r in rs])), 3) for k in ks}, "best_first_question_bits": round(float(np.mean([max(r["r1"]) for r in rs])), 3),
                     "mean_question_bits": round(float(np.mean([np.mean(r["r1"]) for r in rs])), 3)}
        if name != "train_new":
            res[name]["stored_J_star"] = round(float(np.mean([old[r["post"]][0]["J_star"] for r in rs])), 3); res[name]["stored_best_first_question_bits"] = round(float(np.mean([old[r["post"]][1] for r in rs])), 3)
    json.dump(res, open(out / "values_summary.json", "w"), indent=1); print(json.dumps(res, indent=1)); print("V73 DONE", flush=True)


if __name__ == "__main__":
    main()
