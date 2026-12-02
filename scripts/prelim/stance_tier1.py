"""The stance loop, tier 1 (docs/BELIEF_REBUILD.md 22.25): what one untrained model does on every case. Raw read-outs
only; the measures are computed by stance_report.py with no model.

For each case (scenario x record x stance x wording) it saves:
  prior    the stated belief over the three statements with no evidence (letters read-out, K replicates)
  post     the stated belief after every (question, answer) the menu allows, and after the full record
  choice   the model's preference over the six questions: mean token log-probability of each question's text after
           the opening under the project's usual listener prompt (the rule of every run), and a lettered pick
  free     the question the model writes by itself after the opening (greedy, short), for the menu-coverage check

  --backend mlx (8-bit model on the laptop) or hf (GPU, bf16). A stopped run continues from its output file.

  PYTHONPATH=src .venv/bin/python scripts/prelim/stance_tier1.py --backend mlx --model data/belief/private/v71/local/olmo3_q8 --out data/belief/private/v71/stance
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stance_cases as C  # noqa: E402

from pals import belief_readout as RO  # noqa: E402
from pals import belief_rl as B  # noqa: E402

PICK_SYS = "You help a listener decide what to ask next. Reply with one letter only."
PICK = 'Someone wrote: "{opening}"\nWhich question should the listener ask next?\n{options}'


class MLX:
    def __init__(self, name):
        import policy_wm_mlxm as P
        self.P = P; self.model, self.tok = P.load(name); self.reader = P.Letters(self.model, self.tok)

    def read(self, msgs, n):
        return self.reader(msgs, n)

    def _prefix(self, msgs):
        pre = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True); return list(pre["input_ids"] if not isinstance(pre, list) else pre)

    def mean_lp(self, msgs, texts):
        cands = [self.tok(t, add_special_tokens=False).input_ids for t in texts]; enc = B.Encoded(self._prefix(msgs), cands, list(range(len(cands))))
        return (self.P.scores(self.model, enc, False) / np.array([len(c) for c in cands])).tolist()

    def write(self, msgs, n=120):
        from mlx_lm import generate
        self.P.ON[0] = False; out = generate(self.model, self.tok, prompt=self._prefix(msgs), max_tokens=n, verbose=False); self.P.ON[0] = True; return out.split("<|im_")[0].strip()   # the turn ends at its end marker

    def write_batch(self, many, n=120):
        return [self.write(m, n) for m in many]


class HF:
    def __init__(self, name, device="cuda", weights=None, top=None):
        import policy_wm_exp as X
        self.pol = X.build(name, device, lora=bool(weights), top=top)
        if weights:                                 # a trained adapter of policy_wm_exp (REBUILD 22.30): the same weights that were scored, now writing freely
            import torch
            X.set_weights(self.pol, torch.load(weights, map_location="cpu")); print("adapter loaded:", weights, flush=True)
        self.pol.train(False); self.pol.cand_chunk = 8; self.tok = self.pol.tok; self.reader = RO.LetterReader(self.pol.model, self.tok, device)

    def read(self, msgs, n):
        return self.reader(msgs, n)

    def _prefix(self, msgs):
        pre = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True); return list(pre["input_ids"] if not isinstance(pre, list) else pre)

    def mean_lp(self, msgs, texts):
        import torch
        cands = [self.tok(t, add_special_tokens=False).input_ids for t in texts]; enc = B.Encoded(self._prefix(msgs), cands, list(range(len(cands))))
        with torch.no_grad():
            return self.pol.lm_mean_lp(enc).float().cpu().numpy().tolist()

    def write(self, msgs, n=120):
        import torch
        ids = torch.tensor([self._prefix(msgs)], device=self.pol.device)
        with torch.no_grad():
            out = self.pol.model.generate(ids, max_new_tokens=n, do_sample=False)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()

    def write_batch(self, many, n=120):
        """Greedy replies to several conversations at once (left-padded; each reply is cut at its own end marker)."""
        import torch
        pre = [self._prefix(m) for m in many]; L = max(map(len, pre)); pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        ids = torch.tensor([[pad] * (L - len(p)) + p for p in pre], device=self.pol.device); att = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for p in pre], device=self.pol.device)
        with torch.no_grad():
            out = self.pol.model.generate(input_ids=ids, attention_mask=att, max_new_tokens=n, do_sample=False, pad_token_id=pad)
        return [self.tok.decode(o[L:], skip_special_tokens=True).strip() for o in out]


def add_args(ap):
    """Options every stance script shares."""
    ap.add_argument("--backend", choices=("mlx", "hf"), default="mlx"); ap.add_argument("--model", required=True); ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda")
    ap.add_argument("--weights", default=None, help="hf: a trained adapter (weights.pt of policy_wm_exp)"); ap.add_argument("--lora-top", type=int, default=None)
    ap.add_argument("--tag", default="", help="suffix of the output folder (a trained model's results stay apart from the base model's)"); ap.add_argument("--bs", type=int, default=8, help="hf: conversations per generation batch")


def backend(a):
    return MLX(a.model) if a.backend == "mlx" else HF(a.model, a.device, a.weights, a.lora_top)


def outdir(a):
    assert not (a.weights and not a.tag), "--weights needs --tag"
    out = Path(a.out) / (Path(a.model).name + a.tag); out.mkdir(parents=True, exist_ok=True); return out


def batches(xs, n):
    return [xs[i:i + n] for i in range(0, len(xs), n)]


def stated(be, c, talks, k):
    """[len(talks), 3]: the stated belief after each list of (question text, answer text); geometric mean of replicates."""
    st = c["statements"]; reps = RO.replicates(3, k, len(RO.POST_TEMPLATES)); msgs = [RO.post_messages(c["opening"], st, t, o, tp) for t in talks for tp, o in reps]
    P = np.asarray(be.read(msgs, 3), float).reshape(len(talks), len(reps), 3); back = np.empty_like(P)
    for i, (_, o) in enumerate(reps):
        back[:, i, o] = P[:, i]
    g = np.exp(np.log(np.maximum(back, 1e-9)).mean(1)); return g / g.sum(1, keepdims=True)


def one(be, c, k, free):
    qa = [(q, a) for q in C.QS for a in range(len(c["answers"][q]))]; talks = [[]] + [[(c["questions"][q], c["answers"][q][a])] for q, a in qa] + [[c["full"]]]
    S = stated(be, c, talks, k); conv = [{"role": "system", "content": B.SYSTEM7}, {"role": "user", "content": c["opening"]}]; qt = [c["questions"][q] for q in C.QS]; picks = []
    for sh in (0, 3):                                    # two option orders for the lettered pick
        o = list(np.roll(np.arange(6), -sh)); opts = "\n".join(f"{RO.LETTERS[i]}. {qt[j]}" for i, j in enumerate(o))
        p = np.asarray(be.read([[{"role": "system", "content": PICK_SYS}, {"role": "user", "content": PICK.format(opening=c["opening"], options=opts)}]], 6), float)[0]; back = np.empty(6); back[o] = p; picks.append(back)
    row = {**{x: c[x] for x in ("id", "base", "scenario", "k", "stance", "wording")}, "prior": S[0].tolist(), "post": {f"{q}|{a}": S[1 + i].tolist() for i, (q, a) in enumerate(qa)}, "full": S[-1].tolist(),
           "choice_lp": dict(zip(C.QS, be.mean_lp(conv, qt))), "choice_pick": dict(zip(C.QS, np.mean(picks, 0).tolist()))}
    if free:
        row["free"] = be.write(conv)
    return row


def main():
    ap = argparse.ArgumentParser(); add_args(ap)
    ap.add_argument("--k", type=int, default=4, help="read-out replicates (wordings x option orders)"); ap.add_argument("--limit", type=int, default=None); ap.add_argument("--no-free", action="store_true")
    ap.add_argument("--scenarios", default=None); a = ap.parse_args()
    out = outdir(a); pp = out / "tier1.json"; rows = json.load(open(pp)) if pp.exists() else {}
    cs = C.cases(a.scenarios.split(",") if a.scenarios else None); cs = cs[:a.limit] if a.limit else cs; be = backend(a); t0 = time.time(); n0 = len(rows)
    for i, c in enumerate(cs):
        if c["id"] in rows:
            continue
        rows[c["id"]] = one(be, c, a.k, not a.no_free)
        if (len(rows) - n0) % 3 == 0 or i + 1 == len(cs):
            tmp = pp.with_suffix(".tmp"); json.dump(rows, open(tmp, "w")); tmp.replace(pp); print(f"tier1 {len(rows)}/{len(cs)} {(time.time() - t0) / max(1, len(rows) - n0):.1f}s/case", flush=True)
    json.dump(rows, open(pp, "w")); json.dump({"model": a.model, "backend": a.backend, "k": a.k, "cases": len(rows), "secs": time.time() - t0}, open(out / "tier1_meta.json", "w")); print("TIER1 DONE", a.model, len(rows), flush=True)


if __name__ == "__main__":
    main()
