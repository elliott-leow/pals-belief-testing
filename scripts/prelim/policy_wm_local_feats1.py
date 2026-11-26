"""Hidden states of the base model for every menu item at the SECOND turn (docs/BELIEF_REBUILD.md 22.12): after the
world's best first question and one of its answers (every answer with probability 0.1 or more). For probes that ask
whether the value of a follow-up question, which depends on the answer, can be read from the model. No training.

  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_local_feats1.py --q8 <Q8> --run <RUN_DIR> --out <OUT_DIR>
Worlds: the 95 development worlds and --n-train training worlds (rng 17). Writes OUT/feats1/<post>_<answer>.npz. Continues.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402
import policy_wm_local as L  # noqa: E402

from pals import belief_rl7 as R7  # noqa: E402


def with_belief(tok, rec, hist, enc):
    """The same state with the world model's output added to the system message: the belief under test and every
    explanation with its exact posterior probability after the answers so far (order drawn from the world's id)."""
    import copy
    sp = R7.PLAN(rec); p = np.array(sp.p, float)
    for q, a_ in hist:
        p = p * sp.L[q, :, a_]; p = p / p.sum()
    order = np.random.default_rng(int(rec["post"][:8], 16)).permutation(len(p)); m = R7.messages7(rec, hist); m[0] = dict(m[0])
    m[0]["content"] += "\nThe belief you are asking about: " + rec["belief"] + "\nWhat may really be going on, with how likely each looks now:\n" + "\n".join(f"- {round(100 * p[i])}%: {rec['hypotheses'][i]['text']}" for i in order)
    pre = tok.apply_chat_template(m, add_generation_prompt=True, tokenize=True); e = copy.copy(enc); e.prefix = list(pre["input_ids"] if not isinstance(pre, list) else pre); return e


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--q8", required=True); ap.add_argument("--run", required=True); ap.add_argument("--arm", default="dpo_W_anchor")
    ap.add_argument("--out", required=True); ap.add_argument("--n-train", type=int, default=150)
    ap.add_argument("--variant", default="plain", choices=("plain", "post"), help="post (REBUILD 22.17): the questioner is also shown the belief and the explanations with their exact current odds")
    a = ap.parse_args()
    run = Path(a.run); out = Path(a.out) / ("feats1" if a.variant == "plain" else "feats1_post"); out.mkdir(parents=True, exist_ok=True); train, dev = X.load_split("v71"); X.ensure_root(train + dev, run / "root_q.json")
    recs = dev + [train[int(i)] for i in np.random.default_rng(17).permutation(len(train))[:a.n_train]]
    model, tok = L.load(a.q8, run / a.arm / "weights.pt"); pol = L.Tok(tok); t0 = time.time(); L.ON[0] = False
    for i, r in enumerate(recs):
        q1 = int(np.argmax(R7.root_q(r)[0])); pa = R7.PLAN(r).gains(())[1][q1]
        for ans in range(len(pa)):
            f = out / f"{r['post']}_{ans}.npz"
            if pa[ans] < 0.1 or f.exists():
                continue
            hist = ((q1, ans),); enc = R7.encode7(pol, r, hist); fb = []
            if a.variant == "post":
                enc = with_belief(tok, r, hist, enc); lb = L.token_lp(model, enc, feats=fb)
            np.savez(f, base=np.stack(fb), lp_base=np.array(lb), menu=np.array(enc.menu), q1=q1, ans=ans, pa=float(pa[ans]))
        print(i + 1, len(recs), r["post"], f"{time.time() - t0:.0f}s", flush=True)
    print("FEATS1 DONE", flush=True)


if __name__ == "__main__":
    main()
