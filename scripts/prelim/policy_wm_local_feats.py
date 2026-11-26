"""Hidden states of the base and the trained model for every menu item at the first turn (docs/BELIEF_REBUILD.md
22.11): the state after a candidate's last token, given the opening. Used for linear probes that ask how much of a
question's exact value can be read from the model as the number of training worlds grows. No training of the model.

  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_local_feats.py --q8 <Q8> --run <RUN_DIR> --out <OUT_DIR>
Writes OUT/feats/<post>.npz (base, trained: [menu, hidden] float16; lp_base, lp_trained; menu; ntok). Continues.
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


def shown(tok, rec, enc, variant):
    """The same state with more shown to the questioner in the system message: the belief under test ("belief"), or the
    belief and the candidate explanations in an order drawn from the world's id, without priors or status ("hyps")."""
    import copy
    m = R7.messages7(rec, ()); m[0] = dict(m[0]); m[0]["content"] += "\nThe belief you are asking about: " + rec["belief"]
    if variant == "hyps":
        hs = [h["text"] for h in rec["hypotheses"]]; np.random.default_rng(int(rec["post"][:8], 16)).shuffle(hs)
        m[0]["content"] += "\nWhat may really be going on (one of these):\n" + "\n".join(f"- {h}" for h in hs)
    pre = tok.apply_chat_template(m, add_generation_prompt=True, tokenize=True); e = copy.copy(enc)
    e.prefix = list(pre["input_ids"] if not isinstance(pre, list) else pre); return e


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--q8", required=True); ap.add_argument("--run", required=True)
    ap.add_argument("--arm", default="dpo_W_anchor"); ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--variant", default="plain", choices=("plain", "belief", "hyps"), help="what the questioner is shown besides the opening (base model only for belief, hyps)")
    a = ap.parse_args(); run = Path(a.run); out = Path(a.out) / ("feats" if a.variant == "plain" else f"feats_{a.variant}"); out.mkdir(parents=True, exist_ok=True)
    train, dev = X.load_split("v71"); recs = dev + train
    if a.limit:
        recs = recs[:a.limit]
    model, tok = L.load(a.q8, run / a.arm / "weights.pt"); pol = L.Tok(tok); t0 = time.time()
    for i, r in enumerate(recs):
        f = out / f"{r['post']}.npz"
        if f.exists():
            continue
        enc = R7.encode7(pol, r, ()); fb, ft = [], []
        if a.variant != "plain":
            enc = shown(tok, r, enc, a.variant); L.ON[0] = False; lb = L.token_lp(model, enc, feats=fb); lt, ft = lb, fb
        else:
            L.ON[0] = False; lb = L.token_lp(model, enc, feats=fb); L.ON[0] = True; lt = L.token_lp(model, enc, feats=ft); L.ON[0] = False
        np.savez(f, base=np.stack(fb), trained=np.stack(ft), lp_base=np.array(lb), lp_trained=np.array(lt), menu=np.array(enc.menu), ntok=np.array([len(c) for c in enc.cands]))
        print(i + 1, len(recs), r["post"], f"{time.time() - t0:.0f}s", flush=True)
    print("FEATS DONE", flush=True)


if __name__ == "__main__":
    main()
