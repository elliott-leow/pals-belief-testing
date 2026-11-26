"""Carrying the trained choice into free writing, without more training (docs/BELIEF_REBUILD.md 22.13; exploratory).

The trained policy picks menu questions by d, the CHANGE in a question's log-probability from the untrained model.
Plain generation follows the absolute log-probability instead. Two ways to write freely by the change:
  amp     every token is chosen greedily from  base + (1 + W) x (trained - base)  log-probabilities (W = 1): the
          adapter's change counted twice, the token-level form of choosing by d;
  rerank  K replies are sampled from the trained model (temperature 0.8), and the one with the largest d (the sum over
          its tokens of trained minus base log-probability) is kept.
Opening turn of every --step-th development world. Writes OUT/gen2.jsonl (continues).

  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_local_gen2.py --q8 <Q8> --run <RUN_DIR> --out <OUT_DIR>
"""
import argparse
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402
import policy_wm_local as L  # noqa: E402

from pals import belief_rl7 as R7  # noqa: E402


def lsm(x):
    x = x.astype(mx.float32); return x - mx.logsumexp(x, axis=-1, keepdims=True)


def step(model, ids, cache, on):
    L.ON[0] = on; out = lsm(model(mx.array([ids]), cache=cache)[0, -1]); L.ON[0] = False; return out


def amp(model, prompt, stop, w, n):
    cb, ct = model.make_cache(), model.make_cache(); ids, out = list(prompt), []
    for _ in range(n):
        lb, lt = step(model, ids, cb, False), step(model, ids, ct, True); t = int(mx.argmax(lb + (1 + w) * (lt - lb)).item())
        if t in stop:
            break
        out.append(t); ids = [t]
    return out


def sample(model, prompt, stop, temp, n, rng):
    ct = model.make_cache(); ids, out, lpt = list(prompt), [], 0.0
    for _ in range(n):
        lt = np.array(step(model, ids, ct, True)); p = np.exp((lt - lt.max()) / temp); t = int(rng.choice(len(p), p=p / p.sum()))
        if t in stop:
            break
        out.append(t); lpt += float(lt[t]); ids = [t]
    return out, lpt


def base_lp(model, prompt, out):
    L.ON[0] = False; lg = lsm(model(mx.array([list(prompt) + out]))[0]); g = np.array(lg)[len(prompt) - 1:len(prompt) - 1 + len(out)]
    return float(g[np.arange(len(out)), out].sum())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--q8", required=True); ap.add_argument("--run", required=True); ap.add_argument("--arm", default="dpo_W_anchor")
    ap.add_argument("--out", required=True); ap.add_argument("--step", type=int, default=2); ap.add_argument("--k", type=int, default=4); ap.add_argument("--w", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=160); ap.add_argument("--limit", type=int, default=None); a = ap.parse_args()
    run = Path(a.run); out = Path(a.out); _, dev = X.load_split("v71"); dev = dev[::a.step][:a.limit]
    f = out / "gen2.jsonl"; done = {json.loads(x)["post"] for x in open(f)} if f.exists() else set()
    model, tok = L.load(a.q8, run / a.arm / "weights.pt"); stop = set(tok.all_special_ids) | {tok.eos_token_id}
    with open(f, "a") as fh:
        for i, r in enumerate(dev):
            if r["post"] in done:
                continue
            p = tok.apply_chat_template(R7.messages7(r, ()), add_generation_prompt=True, tokenize=True); p = list(p["input_ids"] if not isinstance(p, list) else p)
            rng = np.random.default_rng(int(r["post"][:8], 16)); row = {"post": r["post"], "amp": tok.decode(amp(model, p, stop, a.w, a.max_tokens)).strip(), "samples": []}
            for _ in range(a.k):
                o, lpt = sample(model, p, stop, 0.8, 80, rng)
                if o:
                    row["samples"].append({"text": tok.decode(o).strip(), "d": lpt - base_lp(model, p, o), "tokens": len(o)})
                mx.clear_cache()
            row["rerank"] = max(row["samples"], key=lambda s: s["d"])["text"] if row["samples"] else ""
            fh.write(json.dumps(row) + "\n"); fh.flush(); print(i + 1, len(dev), "AMP:", row["amp"][:70].replace("\n", " "), "| RERANK:", row["rerank"][:70].replace("\n", " "), flush=True)
    print("GEN2 DONE", flush=True)


if __name__ == "__main__":
    main()
