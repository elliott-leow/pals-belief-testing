"""Laptop analysis of a trained dpo arm against the base model (docs/BELIEF_REBUILD.md 22.10). No training.

The 7B model does not fit a 16 GB laptop in bf16, so an 8-bit MLX copy of the base weights is used and the saved
adapter (weights.pt, LoRA r 16, alpha 32) is added in floating point on top of it. One model in memory; a switch turns
the adapter on (trained) or off (base). This is an instrument, not the scored model: the report compares its
first-question values with the ones the GPU run measured (22.7, 22.9) and states the agreement.

  convert (once):  .venv/bin/python -m mlx_lm convert --hf-path <snapshot> -q --q-bits 8 --mlx-path <Q8>
  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_local.py --q8 <Q8> --run <RUN_DIR> --out <OUT_DIR> states|gen

`states` writes one JSON line per conversation state to OUT/states.jsonl (continues where it stopped): the menu, token
counts, and each candidate's mean token log-probability under the base and the trained model.
- depth 0: the root of every development, select and training-check world;
- depth 1: every answer to the first question the trained model picks by d (development worlds);
- deeper: one answer path per development world drawn from the world, following the d choice until it stops.
`gen` writes greedy generations of both models at the root of the development worlds to OUT/gen.jsonl.
"""
import argparse
import json
import sys
import time
from collections import OrderedDict
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402

from pals import belief_rl7 as R7  # noqa: E402

ON = [False]
SCALE = 32 / 16


class LoRA(nn.Module):
    def __init__(self, base, A, B):
        super().__init__(); self.base, self.A, self.B = base, A, B

    def __call__(self, x):
        y = self.base(x)
        return y + (SCALE * ((x.astype(mx.float32) @ self.A.T) @ self.B.T)).astype(y.dtype) if ON[0] else y


class Tok:
    """What belief_rl7.encode7 needs of a policy: the tokenizer and the cache of encoded states."""

    def __init__(self, tok):
        self.tok, self._enc, self.enc_max = tok, OrderedDict(), 100000


def load(q8, weights):
    import torch
    from mlx_lm import load as mload
    from transformers import AutoTokenizer
    model, _ = mload(q8); w = torch.load(weights, map_location="cpu"); n = 0
    for i, layer in enumerate(model.model.layers):
        for part, names in (("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")), ("mlp", ("gate_proj", "up_proj", "down_proj"))):
            for nm in names:
                k = f"model.base_model.model.model.layers.{i}.{part}.{nm}.lora_"
                A, B = (mx.array(w[k + f"{c}.default.weight"].float().numpy()) for c in "AB")
                mod = getattr(layer, part); setattr(mod, nm, LoRA(getattr(mod, nm), A, B)); n += 1
    assert 2 * n == sum(k.startswith("model.") for k in w), n
    model.train(False); return model, AutoTokenizer.from_pretrained(q8)


def token_lp(model, enc, chunk=16, feats=None):
    """Mean token log-probability of each candidate after the prefix (as belief_rl.Policy._token_lp): the prefix runs
    once, its key-value cache is repeated for each chunk of candidates."""
    import copy
    pre = model.make_cache(); h0 = model.model(mx.array([enc.prefix]), pre)[:, -1:]; mx.eval(h0, [c.state for c in pre]); out = []
    for lo in range(0, len(enc.cands), chunk):
        cs = enc.cands[lo:lo + chunk]; L = max(map(len, cs)); K = len(cs); cache = []
        for c in pre:
            c2 = copy.copy(c); c2.keys = mx.repeat(c.keys, K, 0); c2.values = mx.repeat(c.values, K, 0); cache.append(c2)
        t = mx.array([c + [0] * (L - len(c)) for c in cs]); h = model.model(t, cache); hr = h
        h = mx.concatenate([mx.repeat(h0, K, 0), h[:, :-1]], 1); lg = model.lm_head(h).astype(mx.float32)
        lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True); g = np.array(mx.take_along_axis(lp, t[..., None], axis=-1)[..., 0])
        out += [float(g[i, :len(c)].mean()) for i, c in enumerate(cs)]
        if feats is not None:                       # hidden state after each candidate's last token (float16)
            hh = np.array(hr.astype(mx.float32)); feats += [hh[i, len(c) - 1].astype(np.float16) for i, c in enumerate(cs)]
        mx.clear_cache()
    return out


def score(model, pol, rec, hist):
    enc = R7.encode7(pol, rec, hist); ON[0] = False; b = token_lp(model, enc); ON[0] = True; t = token_lp(model, enc); ON[0] = False
    return {"post": rec["post"], "hist": [list(x) for x in hist], "menu": list(enc.menu), "ntok": [len(c) for c in enc.cands],
            "prefix": len(enc.prefix), "base": b, "trained": t}


def pick_d(s):
    d = X.BETA * (np.array(s["trained"]) - np.array(s["base"])) * np.array(s["ntok"]); return s["menu"][int(np.argmax(d))]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("states", "gen")); ap.add_argument("--q8", required=True)
    ap.add_argument("--run", required=True); ap.add_argument("--arm", default="dpo_W_anchor"); ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None); ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=48); ap.add_argument("--gen-file", default="gen.jsonl")
    a = ap.parse_args(); run = Path(a.run); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = json.load(open(run / a.arm / "result.json")); train, dev = X.load_split("v71"); by = {r["post"]: r for r in train}
    sel = [by[p] for p in res["select_worlds"]]; tr = [by[x["post"]] for x in res["rows_train"]]
    if a.limit:
        dev, sel, tr = dev[:a.limit], sel[:a.limit], tr[:a.limit]
    model, tok = load(a.q8, run / a.arm / "weights.pt"); pol = Tok(tok)
    if a.cmd == "gen":
        from mlx_lm import generate
        f = out / a.gen_file; done = {json.loads(x)["post"] for x in open(f)} if f.exists() else set()
        with open(f, "a") as fh:
            for r in dev:
                if r["post"] in done:
                    continue
                p = tok.apply_chat_template(R7.messages7(r, ()), add_generation_prompt=True, tokenize=False); row = {"post": r["post"]}
                for name, on in (("base", False), ("trained", True)):
                    ON[0] = on; row[name] = generate(model, tok, prompt=p, max_tokens=a.max_tokens).strip()
                ON[0] = False; fh.write(json.dumps(row) + "\n"); fh.flush(); print("gen", len(done) + 1, row["trained"][:90], flush=True); done.add(r["post"])
        return
    f = out / "states.jsonl"; have = {}
    if f.exists():
        for x in open(f):
            s = json.loads(x); have[(s["post"], tuple(map(tuple, s["hist"])))] = s
    fh = open(f, "a"); t0 = time.time(); n = [0]

    def get(rec, hist, group):
        k = (rec["post"], hist)
        if k not in have:
            s = score(model, pol, rec, hist); s["group"] = group; have[k] = s; fh.write(json.dumps(s) + "\n"); fh.flush(); n[0] += 1
            print(f"{group} {rec['post']} depth {len(hist)} new {n[0]} {time.time() - t0:.0f}s", flush=True)
        return have[k]

    for group, recs in (("dev", dev), ("train", tr), ("select", sel)):
        for r in recs:
            get(r, (), group)
    print("ROOTS DONE", flush=True)
    for r in dev:                                   # every answer to the d-choice first question
        q = pick_d(get(r, (), "dev"))
        if q != R7.STOP:
            pa = R7.PLAN(r).gains(())[1][q]
            for ans in range(len(pa)):
                if pa[ans] > 1e-9:
                    get(r, ((q, ans),), "dev")
    print("DEPTH1 DONE", flush=True)
    rng = np.random.default_rng(31)
    for r in dev:                                   # one answer path drawn from the world, following the d choice
        hist = ()
        while len(hist) < min(R7.CAP, a.depth + 1):
            q = pick_d(get(r, hist, "dev"))
            if q == R7.STOP:
                break
            pa = R7.PLAN(r).gains(hist)[1][q]; hist = hist + ((q, int(rng.choice(len(pa), p=pa / pa.sum()))),)
    print("STATES DONE", flush=True)


if __name__ == "__main__":
    main()
