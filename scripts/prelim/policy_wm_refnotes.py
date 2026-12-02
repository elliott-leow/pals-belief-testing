"""REBUILD 22.34 (xiv): the UNTRAINED model given the same reader's notes (review round 1 item 6a, round 2 rank 1).

The first --n development worlds in post order, tables of record v7.3, the prompt of the recipe of record (every unasked
question listed with the first writer's first-step gain, `--hint S`). The untrained model chooses by its own preference
over the question texts (the reference policy of the trainer: mean token log-probability), with "stop" on the menu.
Exact value by StopPlanner. Compared on the same worlds with the trained notes policies (their stored rows), the code
planner on the notes, the run-4 policy and the best plan.

  PYTHONPATH=src python scripts/prelim/policy_wm_refnotes.py --model allenai/Olmo-3-7B-Instruct --run v71_letters_c73t --n 40
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402

from pals import belief_rl7 as R7  # noqa: E402
from pals import belief_world7 as V7  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--run", required=True); ap.add_argument("--n", type=int, default=40); ap.add_argument("--device", default="cuda"); ap.add_argument("--calib", default="data/belief/v73_tables.json"); a = ap.parse_args()
    out = X.OUT / a.model.split("/")[-1] / a.run; _, dev = X.load_split(); dev = sorted(dev, key=lambda r: r["post"])[:a.n]
    orig = {r["post"]: (np.array([h["prior"] for h in r["hypotheses"]], float), [np.array(L, float) for L in r["lik"]]) for r in dev}
    cal = json.load(open(a.calib)); X.resharpen(dev, None, out / "values_sharp.json", cal); hp = {}

    def HINT(rec):
        if rec["post"] not in hp:
            p, L = orig[rec["post"]]; hp[rec["post"]] = V7.StopPlanner(p / p.sum(), L, R7.LAM, R7.CAP)
        return hp[rec["post"]]
    pol = X.build(a.model, a.device, lora=False); pol.train(False); pol.cand_chunk = 4; pol.tau_ref = json.load(open(out / "base.json"))["tau_ref"]
    pp = out / "refnotes_rows.json"; rows = json.load(open(pp)) if pp.exists() else []; done = {x["post"] for x in rows}
    for i, r in enumerate(dev):
        if r["post"] in done:
            continue
        t0 = time.time(); sp = R7.PLAN(r); row = {"post": r["post"], "J_star": float(sp.Q(())[1])}
        with torch.no_grad():
            pol._enc.clear(); X.HINT = HINT; R7.messages7 = X.hinted_messages; j, _, n = sp.run(R7.chooser(pol, r, ref=True))[:3]; row.update(J_untrained_notes=float(j), n_untrained_notes=float(n))
            pol._enc.clear()                                    # the prompt cache is keyed by world and history only: without this the second prompt would reuse the first
            X.HINT = None; R7.messages7 = X._messages7; j, _, n = sp.run(R7.chooser(pol, r, ref=True))[:3]; row.update(J_untrained=float(j), n_untrained=float(n))
        rows.append(row); json.dump(rows, open(pp, "w")); print(f"refnotes {i + 1}/{len(dev)} notes {row['J_untrained_notes']:.3f} plain {row['J_untrained']:.3f} {time.time() - t0:.0f}s", flush=True)
    print("REFNOTES DONE", len(rows), "mean with notes", round(float(np.mean([x["J_untrained_notes"] for x in rows])), 3), "plain", round(float(np.mean([x["J_untrained"] for x in rows])), 3), flush=True)


if __name__ == "__main__":
    main()
