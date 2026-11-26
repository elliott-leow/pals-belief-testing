"""The prompted policies of policy_wm_prompt.py valued under every judge (docs/BELIEF_REBUILD.md 22.20; no training).

Each prompt's policy (told, plain, pick; untrained 8-bit 7B model) is followed at every reachable history of the 40
development worlds that have the model's read-out, and valued exactly under four table sets for the same texts
(policy_wm_roots.tables): S first writer stored, Ac first writer calibrated, B second writer (v7.3), M the 7B model's
own read-out. The choices are saved, so any later table set can value them without the model.
Writes OUT/prompt_judges.json (continues where it stopped).

  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_prompt_judges.py --q8 <8-bit model> --out <dir> --run <run 2 dir>
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_prompt as PR  # noqa: E402
import policy_wm_roots as RT  # noqa: E402

P, X = PR.P, PR.X


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--q8", required=True); ap.add_argument("--out", required=True); ap.add_argument("--run", required=True)
    ap.add_argument("--limit", type=int, default=None); ap.add_argument("--arms", default="told,plain,pick"); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); _, dev = X.load_split("v71"); raw = X.load_raw(Path(a.run) / "readout_base.json"); gamma = json.load(open(Path(a.run) / "base.json"))["gamma"]
    cal = json.load(open(X.ROOT / "data/belief/v73_calib.json")); T2 = json.load(open(X.ROOT / "data/belief/private/v73/tables2.json"))
    dev = [r for r in X.wm_worlds(dev) if r["post"] in raw][:a.limit]; pp = out / "prompt_judges.json"; rows = json.load(open(pp))["rows"] if pp.exists() else []
    model, tok = P.load(a.q8); pol = P.Tok(tok); end = PR.end_token(pol); t0 = time.time(); done = {(x["post"], x["arm"]) for x in rows}
    for arm in a.arms.split(","):
        for r in dev:
            if (r["post"], arm) in done:
                continue
            T = RT.tables(r, cal, T2, raw, gamma); memo = {}; ch = PR.chooser(model, pol, r, arm, memo, end); row = {"post": r["post"], "arm": arm}
            for k, sp in T.items():
                v = P.run(sp, ch); row[f"J_{k}"], row[f"n_{k}"], row[f"star_{k}"] = float(v[0]), float(v[2]), float(sp.Q(())[1])
            row["choices"] = [[sorted(map(list, h)), q] for h, q in memo.items()]; rows.append(row); json.dump({"rows": rows}, open(pp, "w"))
            print(r["post"], arm, {k: round(row[f"J_{k}"], 3) for k in T}, "states", len(memo), f"{time.time() - t0:.0f}s", flush=True)
        print("ARM DONE", arm, flush=True)
    print("JUDGES DONE", flush=True)


if __name__ == "__main__":
    main()
