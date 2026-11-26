"""The _M arm on a 16 GB Mac: the policy trained and scored in the 7B model's own world (docs/BELIEF_REBUILD.md 22.18).

The 7B model does not fit this machine in bf16, so everything here uses the 8-bit MLX copy of the base weights
(policy_wm_local.py) with a LoRA adapter (r 16, alpha 32, the same modules as policy_wm_exp.build) trained in MLX.
The world of every record is that same 8-bit model's own read-out M (letters, belief_readout.read_world, sharpened by
the exponent of the second GPU run, 4.0): prior and answer tables are the model's, the texts are the writer's. Values
are exact for M (StopPlanner, 0.3 bits a question, at most 4). World-model error is zero by construction, so
J*_M - J_M(policy) is a policy shortfall and nothing else.

  read    the base model's letter read-out of the development worlds with a GPU read-out (40), the select worlds and
          the first --n-fit training worlds (continues where it stopped)                       -> OUT/readout_q8.json
  train   dpo on d (pairs whose exact values differ by MARGIN; the conversation sampled from softmax(BETA d) with EPS
          uniform exploration, as the dpo_d arms), no anchor term. After each pass: the first move's exact value on
          the select worlds; the pass worth most there is kept.                                -> OUT/lora_best.safetensors
  score   the kept policy's choice (argmax d) at every reachable history of the development worlds, valued exactly
          in M (branches below PRUNE probability count as a stop: a lower bound)              -> OUT/score_<tag>.json

  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_mlxm.py read --q8 <Q8> --out <OUT>
"""
import argparse
import copy
import json
import sys
import time
from collections import OrderedDict
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.core import eval as mx_run
from mlx.utils import tree_flatten, tree_map

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402

from pals import belief_readout as RO  # noqa: E402
from pals import belief_rl7 as R7  # noqa: E402
from pals import belief_world7 as V7  # noqa: E402

ON = [True]
RANK, ALPHA, GAMMA_M, PRUNE, SEED = 16, 32, 4.0, 2e-3, 0
MARKS = ('They are asked: "', 'A listener asks them: "')


class LoRA(nn.Module):
    def __init__(self, base):
        super().__init__(); out_d, in_d = base.weight.shape
        if isinstance(base, nn.QuantizedLinear):
            in_d = in_d * 32 // base.bits
        self.base = base; s = 1 / np.sqrt(in_d); self.A = mx.random.uniform(-s, s, (RANK, in_d)); self.B = mx.zeros((out_d, RANK))

    def __call__(self, x):
        y = self.base(x)
        return y + ((ALPHA / RANK) * ((x.astype(mx.float32) @ self.A.T) @ self.B.T)).astype(y.dtype) if ON[0] else y


class Tok:
    def __init__(self, tok):
        self.tok, self._enc, self.enc_max = tok, OrderedDict(), 4000


def load(q8, weights=None):
    from mlx_lm import load as mload
    from transformers import AutoTokenizer
    mx.random.seed(SEED); model, _ = mload(q8); model.freeze()
    for layer in model.model.layers:
        for part, names in (("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")), ("mlp", ("gate_proj", "up_proj", "down_proj"))):
            for nm in names:
                mod = getattr(layer, part); setattr(mod, nm, LoRA(getattr(mod, nm)))
    if weights:
        model.load_weights(str(weights), strict=False)
    model.train(False); return model, AutoTokenizer.from_pretrained(q8)


def fan(pre, K):
    out = []
    for c in pre:
        c2 = copy.copy(c); c2.keys = mx.repeat(c.keys, K, 0); c2.values = mx.repeat(c.values, K, 0); out.append(c2)
    return out


def cand_lp(model, enc, chunk=16, idx=None):
    """Total log-probability of each candidate (of those in idx) after the prefix (differentiable, through the shared prefix too)."""
    pre = model.make_cache(); h0 = model.model(mx.array([enc.prefix]), pre)[:, -1:]; out = []; cands = enc.cands if idx is None else [enc.cands[i] for i in idx]
    for lo in range(0, len(cands), chunk):
        cs = cands[lo:lo + chunk]; L = max(map(len, cs)); K = len(cs)
        t = mx.array([c + [0] * (L - len(c)) for c in cs]); h = model.model(t, fan(pre, K))
        h = mx.concatenate([mx.repeat(h0, K, 0), h[:, :-1]], 1); lg = model.lm_head(h).astype(mx.float32)
        g = mx.take_along_axis(lg, t[..., None], axis=-1)[..., 0] - mx.logsumexp(lg, axis=-1)
        out.append((g * mx.array([[1.0] * len(c) + [0.0] * (L - len(c)) for c in cs])).sum(1))
    return mx.concatenate(out)


def pair_grad(d, i, j):
    """The dpo loss mean_pairs -log sigmoid(BETA (d_i - d_j)) and its gradient with respect to d (closed form)."""
    z = X.BETA * (d[i] - d[j]); loss = float(np.mean(np.logaddexp(0.0, -z))); s = X.BETA / (1.0 + np.exp(z)) / len(i); g = np.zeros(len(d))
    np.add.at(g, i, -s); np.add.at(g, j, s); return loss, g


def scores(model, enc, on):
    ON[0] = on; s = cand_lp(model, enc, 32); mx_run(s); ON[0] = True; s = np.array(s, dtype=np.float64); mx.clear_cache(); return s


class Letters:
    """belief_readout.LetterReader for the MLX model. Prompts that share their beginning (same wording and explanation)
    run that beginning once; the rest is batched, padded on the right (causal attention: padding cannot be seen)."""

    def __init__(self, model, tok, batch=32):
        self.model, self.tok, self.batch = model, tok, batch; ids = [tok.encode(c, add_special_tokens=False) for c in RO.LETTERS]
        assert all(len(i) == 1 for i in ids); self.ids = [i[0] for i in ids]; self.tokens = 0

    def __call__(self, msgs, n):
        ON[0] = False; toks = [self.tok(self.tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False), add_special_tokens=False).input_ids for m in msgs]
        groups = {}
        for i, m in enumerate(msgs):
            u = m[1]["content"]; cut = max(u.find(k) for k in MARKS); groups.setdefault((m[0]["content"], u[:cut]) if cut > 0 else ("solo", i), []).append(i)
        out = np.zeros((len(msgs), n)); ids = mx.array(self.ids[:n])
        for idx in groups.values():
            P = min(len(toks[i]) for i in idx) - 1
            for i in idx[1:]:
                a, b = toks[idx[0]], toks[i]; P = min(P, next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b))))
            pre = self.model.make_cache(); self.model.model(mx.array([toks[idx[0]][:P]]), pre); mx_run([c.state for c in pre]); self.tokens += P
            idx = sorted(idx, key=lambda i: len(toks[i]))
            for lo in range(0, len(idx), self.batch):
                ch = idx[lo:lo + self.batch]; suf = [toks[i][P:] for i in ch]; L = max(map(len, suf)); K = len(ch)
                h = self.model.model(mx.array([s + [0] * (L - len(s)) for s in suf]), fan(pre, K))
                last = h[mx.arange(K), mx.array([len(s) - 1 for s in suf])]; lg = self.model.lm_head(last).astype(mx.float32)[:, ids]
                out[ch] = np.array(mx.softmax(lg, axis=-1)); self.tokens += K * L; mx.clear_cache()
        ON[0] = True; return out


def worlds(a):
    train, dev = X.load_split("v71"); rng = np.random.default_rng(SEED); perm = [train[i] for i in rng.permutation(len(train))]
    return X.wm_worlds(dev), perm[:a.n_sel], perm[a.n_sel:a.n_sel + a.n_fit]


def as_M(recs, raw):
    X.GAMMA = GAMMA_M; return [X.with_M(r, raw[r["post"]]) for r in recs if r["post"] in raw]


def choose_d(model, pol, rec, memo):
    def choose(h):
        k = frozenset(h)
        if k not in memo:
            enc = R7.encode7(pol, rec, h); d = scores(model, enc, True) - scores(model, enc, False); q = enc.menu[int(np.argmax(d))]; memo[k] = None if q == R7.STOP else int(q)
        return memo[k]
    return choose


def choose_base(model, pol, rec, memo):
    """The untrained model: the menu item with the highest mean token log-probability."""
    def choose(h):
        k = frozenset(h)
        if k not in memo:
            enc = R7.encode7(pol, rec, h); s = scores(model, enc, False) / np.array([len(c) for c in enc.cands]); q = enc.menu[int(np.argmax(s))]; memo[k] = None if q == R7.STOP else int(q)
        return memo[k]
    return choose


def run(sp, choose, hist=(), w=1.0):
    """StopPlanner.run with branches of probability below PRUNE counted as a stop: (net value, information, questions)."""
    q = choose(hist) if (len(hist) < sp.cap and w >= PRUNE) else None
    if q is None:
        return np.zeros(3)
    g, pa = sp.gains(hist); tot = np.array([g[q] - sp.lam, g[q], 1.0])
    for x in range(sp.A):
        if pa[q, x] > 1e-12:
            tot = tot + pa[q, x] * run(sp, choose, hist + ((q, x),), w * pa[q, x])
    return tot


def first_value(model, pol, recs):
    v = []
    for r in recs:
        q = choose_d(model, pol, r, {})(()); g, _ = R7.PLAN(r).gains(()); v.append(0.0 if q is None else float(g[q] - R7.LAM))
    return float(np.mean(v))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("read", "train", "score")); ap.add_argument("--q8", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n-fit", type=int, default=100); ap.add_argument("--n-sel", type=int, default=20); ap.add_argument("--k", type=int, default=4, help="read-out replicates per question")
    ap.add_argument("--passes", type=int, default=3); ap.add_argument("--limit", type=int, default=None); ap.add_argument("--policy", choices=("trained", "base"), default="trained")
    ap.add_argument("--set", choices=("dev", "fit"), default="dev"); ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--chunk", type=int, default=8); ap.add_argument("--log", type=int, default=10)
    ap.add_argument("--all", action="store_true", help="read: after the select and fit worlds, every other training world, the development worlds without a GPU read-out, and the 110 worlds added for v7.3 (no test worlds, no held-out subreddits)")
    ap.add_argument("--dev-raw", default=None, help="the GPU run's readout_base.json: its tables are the development worlds' M (the 8-bit copy reads the same tables: REBUILD 22.18)"); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); dev, sel, fit = worlds(a); rp = out / "readout_q8.json"; raw = X.load_raw(rp) if rp.exists() else {}
    if a.limit:
        dev, sel, fit = dev[:a.limit], sel[:a.limit], fit[:a.limit]
    if a.cmd == "read":
        model, tok = load(a.q8); rd = Letters(model, tok); t0 = time.time(); n = 0
        more = []
        if a.all:
            from pals import belief_rl as B
            tr, dv = X.load_split("v71"); have = set(X.load_raw(a.dev_raw)) if a.dev_raw else set()
            more = [("train", tr), ("dev_rest", [r for r in dv if r["post"] not in have]), ("v73_new", B.load_records(X.ROOT / "data/belief/private/v73/new/build/v7_train.jsonl"))]
        for group, recs in [("dev", [] if a.dev_raw else dev), ("select", sel), ("fit", fit)] + more:
            for r in recs:
                if r["post"] in raw:
                    continue
                raw[r["post"]] = RO.read_world(rd, X.as_world(r), r["sentence"], a.k); n += 1
                print(f"read {group} {r['post']} new {n} {time.time() - t0:.0f}s {rd.tokens / (time.time() - t0):.0f} tok/s", flush=True)
                if n % 5 == 0:
                    X.save_raw(raw, rp)
        X.save_raw(raw, rp); print("READ DONE", len(raw), flush=True); return
    devM, selM, fitM = as_M(dev, X.load_raw(a.dev_raw) if a.dev_raw else raw), as_M(sel, raw), as_M(fit, raw); print(f"worlds with M: dev {len(devM)} select {len(selM)} fit {len(fitM)}", flush=True)
    if a.cmd == "train":
        import mlx.optimizers as optim
        model, tok = load(a.q8); pol = Tok(tok); opt = optim.AdamW(learning_rate=a.lr, weight_decay=0.0); rng = np.random.default_rng(SEED); base = {}; t0 = time.time(); curve = []; best = None

        def part(model, enc, idx, w):                 # sum of w_i x (log-probability of candidate i) over one chunk of candidates
            return (cand_lp(model, enc, len(idx), idx) * w).sum()
        vg = nn.value_and_grad(model, part); acc = None; ep = 0
        v0 = first_value(model, pol, selM); curve.append({"pass": 0, "select_first": v0}); print("CURVE", json.dumps(curve[-1]), flush=True)
        for p in range(1, a.passes + 1):
            tot = ns = 0
            for wi in rng.permutation(len(fitM)):
                rec = fitM[wi]; hist = (); ep += 1
                while len(hist) < R7.CAP:
                    enc = R7.encode7(pol, rec, hist); key = (rec["post"], frozenset(hist))
                    if key not in base:
                        base[key] = scores(model, enc, False)
                    Q = R7.qstar(rec, hist, enc.menu); i, j = np.nonzero(Q[:, None] - Q[None, :] >= X.MARGIN)
                    d = scores(model, enc, True) - base[key]
                    if len(i):                           # exact gradient of the pair loss, back-propagated a.chunk candidates at a time (bounded memory)
                        loss, gd = pair_grad(d, i, j); tot += loss; ns += 1; nz = [k for k in range(len(d)) if gd[k] != 0.0]
                        for lo in range(0, len(nz), a.chunk):
                            idx = nz[lo:lo + a.chunk]; _, g = vg(model, enc, idx, mx.array(gd[idx].astype(np.float32))); g = tree_map(lambda x: x / 4, g)
                            acc = g if acc is None else tree_map(lambda x, y: x + y, acc, g); mx_run(acc); mx.clear_cache()
                    mx.clear_cache(); z = X.BETA * d; pi = np.exp(z - z.max()); pi = (1 - X.EPS) * pi / pi.sum() + X.EPS / len(pi); q = enc.menu[rng.choice(len(pi), p=pi / pi.sum())]
                    if q == R7.STOP:
                        break
                    _, pa = R7.PLAN(rec).gains(hist); hist = hist + ((q, int(rng.choice(pa.shape[1], p=pa[q] / pa[q].sum()))),)
                if ep % 4 == 0 and acc is not None:
                    gn = float(np.sqrt(sum(float((x * x).sum()) for _, x in tree_flatten(acc))))
                    if gn > 1.0:
                        acc = tree_map(lambda x: x / gn, acc)
                    opt.update(model, acc); mx_run(model.trainable_parameters(), opt.state); acc = None
                if ep % a.log == 0:
                    print(f"pass {p} ep {ep} loss {tot / max(1, ns):.4f} {(time.time() - t0) / ep:.1f}s/ep peak {mx.get_peak_memory() / 1e9:.1f}GB", flush=True)
            v = first_value(model, pol, selM); curve.append({"pass": p, "select_first": v, "loss": tot / max(1, ns), "secs": time.time() - t0}); print("CURVE", json.dumps(curve[-1]), flush=True)
            w = dict(tree_flatten(model.trainable_parameters())); mx.save_safetensors(str(out / f"lora_pass{p}.safetensors"), w)
            if best is None or v > best[0]:
                best = (v, p); mx.save_safetensors(str(out / "lora_best.safetensors"), w)
            json.dump({"curve": curve, "kept_pass": best[1], "fit": len(fitM), "select": len(selM), "lr": a.lr}, open(out / "train.json", "w"), indent=1)
        print("TRAIN DONE kept pass", best[1], flush=True); return
    recs = devM if a.set == "dev" else fitM[:12]; tag = f"{a.policy}_{a.set}"; pp = out / f"score_{tag}.part.json"; rows = json.load(open(pp)) if pp.exists() else []
    model, tok = load(a.q8, out / "lora_best.safetensors" if a.policy == "trained" else None); pol = Tok(tok); t0 = time.time(); done = {x["post"] for x in rows}
    for r in recs:
        if r["post"] in done:
            continue
        sp = R7.PLAN(r); memo = {}; ch = (choose_d if a.policy == "trained" else choose_base)(model, pol, r, memo); J = run(sp, ch); g, _ = sp.gains(()); q1 = ch(())
        rows.append({"post": r["post"], "J": float(J[0]), "info": float(J[1]), "n": float(J[2]), "J_star": float(sp.Q(())[1]), "J_greedy": float(sp.run(sp.greedy)[0]),
                     "first": 0.0 if q1 is None else float(g[q1] - R7.LAM), "first_best": float(max(0.0, g.max() - R7.LAM)), "q1": q1, "states": len(memo), "H0": float(V7.H(sp.p))})
        json.dump(rows, open(pp, "w")); print(f"scored {r['post']} J {J[0]:.3f} of {rows[-1]['J_star']:.3f} n {J[2]:.2f} states {len(memo)} {time.time() - t0:.0f}s", flush=True)
    J, S = np.array([x["J"] for x in rows]), np.array([x["J_star"] for x in rows]); rng = np.random.default_rng(0); b = rng.integers(0, len(rows), (4000, len(rows)))
    res = {"policy": a.policy, "set": a.set, "worlds": len(rows), "J": float(J.mean()), "J_star": float(S.mean()), "share": float(J.sum() / S.sum()), "share_ci": np.percentile(J[b].sum(1) / S[b].sum(1), [2.5, 97.5]).tolist(),
           "gap": float((S - J).mean()), "gap_ci": np.percentile((S - J)[b].mean(1), [2.5, 97.5]).tolist(), "n": float(np.mean([x["n"] for x in rows])), "rows": rows}
    json.dump(res, open(out / f"score_{tag}.json", "w"), indent=1); print("SCORE DONE", tag, {k: v for k, v in res.items() if k != "rows"}, flush=True)


if __name__ == "__main__":
    main()
