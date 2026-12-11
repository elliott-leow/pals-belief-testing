"""REBUILD 22.43: Olmo 3 7B's post-training stages (Instruct-SFT, Instruct-DPO, Instruct), evaluation only, no model.

For each stage with files: (a) world model: the value under the tables of record (B) of the
greedy plan on the stage's own prior and answer tables (run 4's "plan on M"), and its prior entropy, at the price in
force (PALS_LAM; 22.45: 0.05 first, 0.3 beside); (b) policy at the
first question: the question it prefers first (highest mean token log-probability among the 30 questions and stop),
its information under its own tables minus the best first question's information under its own tables (the
first-question shortfall), its information under B, and the share of worlds where it prefers to stop at once; with
the usual prompt ("plain") and with the "most informative" instruction ("told"). Paired differences between stages.
A stage whose read-out fails the fact check (letters AUC below 0.85, 22.21) is reported as failed and not compared.
Intervals: 4000 bootstrap draws over the 95 development worlds, seed 0.

  PALS_LAM=0.05 PYTHONPATH=src .venv/bin/python scripts/prelim/chain_cpu.py      (and without PALS_LAM for 0.3)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402
import policy_wm_roots as RT  # noqa: E402

from pals import belief_rl7 as R7  # noqa: E402
from pals import belief_world7 as V7  # noqa: E402

P = X.ROOT / "data/belief/private/v71"
STAGES = {"SFT": (P / "run6/scale/Olmo-3-7B-Instruct-SFT", P / "run6/h12/Olmo-3-7B-Instruct-SFT/h12_root.json"),
          "DPO": (P / "run6/scale/Olmo-3-7B-Instruct-DPO", P / "run6/h12/Olmo-3-7B-Instruct-DPO/h12_root.json"),
          "Instruct": (P / "run4/scale/Olmo-3-7B-Instruct", P / "run4/h12/Olmo-3-7B-Instruct/h12.json")}
GAMMA, AUC_MIN = 1.0, 0.85
rng = np.random.default_rng(0)


def ci(v):
    v = np.asarray(v, float); b = rng.integers(0, len(v), (4000, len(v)))
    return [round(float(v.mean()), 3)] + np.percentile(v[b].mean(1), [2.5, 97.5]).round(3).tolist() + [len(v)]


def main():
    print(f"price per question {R7.LAM} bits", flush=True)
    _, dev = X.load_split("v71")
    cal = json.load(open(X.ROOT / "data/belief/v73_calib.json")); T2 = json.load(open(X.ROOT / "data/belief/private/v73/tables2.json"))
    Bs = {r["post"]: RT.tables(r, cal, T2, None, None)["B"] for r in dev}
    out, rows = {"stages": {}}, {}
    for st, (sd, rootf) in STAGES.items():
        if not (sd / "readout.json").exists() or not rootf.exists():
            out["stages"][st] = "not yet read"; continue
        auc = json.load(open(sd / "facts.json"))["letters"]["within_question_auc"]
        if auc < AUC_MIN:
            out["stages"][st] = f"read-out failed its fact check (AUC {auc:.3f})"; continue
        rw = X.load_raw(sd / "readout.json"); root = json.load(open(rootf)); rs = {}
        for r in dev:
            p = r["post"]; B = Bs[p]; pm, Lm, _ = X.WM(rw[p], GAMMA); M = V7.StopPlanner(np.array(pm, float), [np.array(L, float) for L in Lm], R7.LAM, R7.CAP)
            gM, gB = M.gains(())[0], B.gains(())[0]; x = {"plan_B": B.run(RT.greedy_with(M))[0], "prior_H": float(V7.H(M.p))}
            for pr in ("plain", "told"):
                sc = root[p][pr]; q = sc["menu"][int(np.argmax(sc["mean_lp"]))]
                x[f"{pr}_stop"] = float(q == R7.STOP)
                x[f"{pr}_shortfall_own"] = float(gM.max() - (0.0 if q == R7.STOP else gM[q]))
                x[f"{pr}_info_own"] = 0.0 if q == R7.STOP else float(gM[q]); x[f"{pr}_info_B"] = 0.0 if q == R7.STOP else float(gB[q])
            x["best_first_info_own"] = float(gM.max()); rs[p] = x
        rows[st] = rs
        out["stages"][st] = {"fact_check_auc": round(auc, 3), **{k: ci([rs[p][k] for p in rs]) for k in next(iter(rs.values()))}}
    posts = [r["post"] for r in dev]; done = list(rows)
    out["paired"] = {f"{b} minus {a}": {k: ci([rows[b][p][k] - rows[a][p][k] for p in posts]) for k in ("plan_B", "prior_H", "plain_shortfall_own", "told_shortfall_own", "plain_info_B", "plain_stop")}
                     for i, a in enumerate(done) for b in done[i + 1:]}
    check = out["stages"].get("Instruct", {})
    if isinstance(check, dict) and not R7.lam_tag():
        print(f"check: Instruct plan on its own tables in B {check['plan_B'][0]} (run 4, 22.24: 0.27; 22.41 c: 0.266)")
    dst = P / f"run6/chain_cpu{R7.lam_tag()}.json"; dst.parent.mkdir(parents=True, exist_ok=True); json.dump(out, open(dst, "w"), indent=1)
    print(json.dumps(out, indent=1)); print("written", dst)


if __name__ == "__main__":
    main()
