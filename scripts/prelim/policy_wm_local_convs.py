"""Before/after conversations for the laptop analysis (docs/BELIEF_REBUILD.md 22.10): the base model and the trained
model each hold one conversation in the same development world against the same simulated writer.

Per world: one hypothesis is drawn from the prior (the writer's true state) and one answer per question is drawn from
that hypothesis's row, before either model plays, so both models get the same answer to the same question. The base
model picks by its mean token log-probability; the trained model picks by d (22.9). Worlds: N per subreddit in a fixed
random order (rng 41). Writes OUT/convs.jsonl (continues where it stopped).

  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_local_convs.py --q8 <Q8> --run <RUN_DIR> --out <OUT_DIR>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402
import policy_wm_local as L  # noqa: E402

from pals import belief_rl7 as R7  # noqa: E402


def H(p):
    p = p[p > 0]; return float(-(p * np.log2(p)).sum())


def play(model, pol, rec, ans, h, kind):
    prior = np.array([x["prior"] for x in rec["hypotheses"]], float); prior /= prior.sum(); post = prior.copy(); hist = (); turns = []
    while len(hist) < R7.CAP:
        s = L.score(model, pol, rec, hist)
        q = L.pick_d(s) if kind == "trained" else s["menu"][int(np.argmax(s["base"]))]
        if q == R7.STOP:
            break
        a = ans[q]; post = post * np.array(rec["lik"][q])[:, a]; post /= post.sum(); hist = hist + ((q, a),)
        Q = rec["questions"][q]; turns.append({"q": q, "question": Q["text"], "answer": Q["answer_texts"][a], "tags": Q.get("tags"),
                                               "info": H(prior) - H(post), "p_true": float(post[h])})
    return {"turns": turns, "stopped": len(hist) < R7.CAP, "info": H(prior) - H(post), "value": H(prior) - H(post) - R7.LAM * len(hist),
            "p_true": float(post[h]), "top": int(np.argmax(post))}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--q8", required=True); ap.add_argument("--run", required=True)
    ap.add_argument("--arm", default="dpo_W_anchor"); ap.add_argument("--out", required=True); ap.add_argument("--per-sub", type=int, default=2)
    a = ap.parse_args(); run = Path(a.run); out = Path(a.out); _, dev = X.load_split("v71")
    order = np.random.default_rng(41).permutation(len(dev)); seen = {}; pick = []
    for i in order:
        r = dev[int(i)]
        if seen.get(r["sub"], 0) < a.per_sub:
            seen[r["sub"]] = seen.get(r["sub"], 0) + 1; pick.append(r)
    f = out / "convs.jsonl"; done = {json.loads(x)["post"] for x in open(f)} if f.exists() else set()
    model, tok = L.load(a.q8, run / a.arm / "weights.pt"); pol = L.Tok(tok)
    with open(f, "a") as fh:
        for r in pick:
            if r["post"] in done:
                continue
            rng = np.random.default_rng(int(r["post"][:8], 16)); prior = np.array([x["prior"] for x in r["hypotheses"]], float)
            h = int(rng.choice(len(prior), p=prior / prior.sum()))
            ans = [int(rng.choice(len(row[h]), p=np.array(row[h]) / np.sum(row[h]))) for row in r["lik"]]
            row = {"post": r["post"], "sub": r["sub"], "sentence": r["opening_text"], "belief": r["belief"], "h": h,
                   "hypothesis": r["hypotheses"][h]["text"], "prior_true": float(prior[h] / prior.sum()), "H0": H(prior / prior.sum()),
                   "J_star": r["stop_values"]["J_star"], "base": play(model, pol, r, ans, h, "base"), "trained": play(model, pol, r, ans, h, "trained")}
            fh.write(json.dumps(row) + "\n"); fh.flush()
            print(r["sub"], r["post"], "base", round(row["base"]["value"], 2), "trained", round(row["trained"]["value"], 2), flush=True)
    print("CONVS DONE", flush=True)


if __name__ == "__main__":
    main()
