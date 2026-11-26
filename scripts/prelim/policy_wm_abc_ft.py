"""Fix A under real fine-tuning, on the laptop (docs/BELIEF_REBUILD.md 22.17; a small stand-in model, nothing adopted).

The frozen-state test (policy_wm_abc.py b --feats feats1_post) cannot say what a model that is TRAINED with the beliefs
in view would learn. Here a small language model (default Qwen2.5-0.5B-Instruct, LoRA as in policy_wm_exp.build) is
fine-tuned twice from the same start, on the same worlds, states, loss and seed; the only difference is the prompt:

  plain  the conversation as in every run so far
  post   the same, plus the belief and every explanation with its exact current probability (the world model's output),
         as policy_wm_local_feats1.with_belief

Training states per world and pass (teacher-forced, so both variants see the same states): the first turn, the state
after the best first question and one sampled answer, and the state after a random first question and one sampled
answer. Loss: the pair loss of the GPU runs on the summed log-probability of each item's wording (stop included, value 0).
The pass kept is the one worth most on SELECT training worlds that are never trained on.

Scored on the 95 development worlds as policy_wm_abc.py does (questions only, no stop): the first question's net bits,
and the follow-up's net bits after the best first question, every answer weighted by its probability; also the same
follow-up when the model may stop (stop = 0), and how much of the follow-up value comes from using the answer.

  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_abc_ft.py --variant plain --out data/belief/private/v71/local
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402

from pals import belief_rl7 as R7  # noqa: E402

SELECT, SCALE, MARGIN = 30, 1.0, 0.05
PLAIN = R7.messages7


def post_of(rec, hist):
    sp = R7.PLAN(rec); p = np.array(sp.p, float)
    for q, a in hist:
        p = p * sp.L[q, :, a]; p = p / p.sum()
    return p


def messages_post(rec, hist, noctx=False):
    p = post_of(rec, hist); order = np.random.default_rng(int(rec["post"][:8], 16)).permutation(len(p)); m = PLAIN(rec, hist, noctx); m[0] = dict(m[0])
    m[0]["content"] += "\nThe belief you are asking about: " + rec["belief"] + "\nWhat may really be going on, with how likely each looks now:\n" + "\n".join(f"- {round(100 * p[i])}%: {rec['hypotheses'][i]['text']}" for i in order)
    return m


def score(pol, rec, hist):
    enc = R7.encode7(pol, rec, hist); n = torch.tensor([len(c) for c in enc.cands], device=pol.device, dtype=torch.float32)
    return pol.token_lp(enc) * n * SCALE, enc.menu


def step_loss(pol, rec, hist):
    s, menu = score(pol, rec, hist); Q = torch.tensor(R7.qstar(rec, hist, menu), device=pol.device, dtype=torch.float32)
    i, j = torch.nonzero(Q[:, None] - Q[None, :] >= MARGIN, as_tuple=True)
    return -F.logsigmoid(s[i] - s[j]).mean() if len(i) else s.sum() * 0.0


def states(rec, rng):
    sp = R7.PLAN(rec); _, pa = sp.gains(()); best = int(np.argmax(R7.root_q(rec)[0])); out = [()]
    for q in (best, int(rng.integers(len(rec["questions"])))):
        P = pa[q]; out.append(((q, int(rng.choice(len(P), p=P / P.sum()))),))
    return out


@torch.no_grad()
def measure(pol, recs):
    """Per world: first-question value, follow-up value (no stop), follow-up value with stop, answer-blind follow-up value of the same scores."""
    rows = []
    for rec in recs:
        sp = R7.PLAN(rec); g0, pa = sp.gains(()); s, menu = score(pol, rec, ()); s = s.float().cpu().numpy(); k = [i for i, q in enumerate(menu) if q != R7.STOP]
        first = float(np.array(g0)[menu[k[int(np.argmax(s[k]))]]] - R7.LAM); q1 = int(np.argmax(R7.root_q(rec)[0])); P = np.array(pa[q1], float); P = P / P.sum(); fu = st = 0.0; S, G = [], []
        for a in range(len(P)):
            if P[a] <= 1e-12:
                continue
            h = ((q1, a),); g = np.array(sp.gains(h)[0]); s, menu = score(pol, rec, h); s = s.float().cpu().numpy(); k = [i for i, q in enumerate(menu) if q != R7.STOP]; qs = [menu[i] for i in k]
            v = float(g[qs[int(np.argmax(s[k]))]] - R7.LAM); fu += P[a] * v; st += P[a] * (0.0 if menu[int(np.argmax(s))] == R7.STOP else v); S.append(P[a] * s[k]); G.append(P[a] * (g[qs] - R7.LAM))
        b = int(np.argmax(np.sum(S, 0))); rows.append((first, fu, st, float(np.sum(G, 0)[b])))       # one follow-up for every answer: the answer-averaged scores' best
        if pol.device == "mps":
            torch.mps.empty_cache()
    return np.array(rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--variant", choices=("plain", "post"), required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct"); ap.add_argument("--device", default="mps"); ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--limit", type=int, default=None); ap.add_argument("--lr", type=float, default=2e-4); a = ap.parse_args()
    if a.variant == "post":
        R7.messages7 = messages_post
    out = Path(a.out) / "abc_ft"; out.mkdir(exist_ok=True); tag = f"{a.variant}_s{a.seed}" + (f"_n{a.limit}" if a.limit else ""); train, dev = X.load_split("v71")
    X.ensure_root(train + dev, Path(a.out) / "abc_ft" / "root_q.json"); rng = np.random.default_rng(a.seed); perm = [train[i] for i in rng.permutation(len(train))]; sel, fit = perm[-SELECT:], perm[:-SELECT]
    if a.limit:
        fit, sel, dev = fit[:a.limit], sel[:max(2, a.limit // 4)], dev[:a.limit]
    pol = X.build(a.model, a.device); params = [q for q in pol.model.parameters() if q.requires_grad]; opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0); t0 = time.time(); curve = []; best = None
    pol.train(False); m0 = measure(pol, dev); res = {"variant": a.variant, "model": a.model, "seed": a.seed, "fit": len(fit), "select": len(sel), "dev": len(dev), "before": m0.mean(0).round(4).tolist()}
    print("BEFORE", tag, res["before"], f"{time.time() - t0:.0f}s", flush=True)
    for p in range(1, a.passes + 1):
        pol.train(True); opt.zero_grad(); tot = 0.0
        for n, i in enumerate(rng.permutation(len(fit)), 1):
            for h in states(fit[i], rng):
                l = step_loss(pol, fit[i], h); (l / 4).backward(); tot += float(l.detach())
            if n % 4 == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad()
            if pol.device == "mps":
                torch.mps.empty_cache()
            if n % 25 == 0:
                print(f"{tag} pass {p} world {n}/{len(fit)} loss {tot / (3 * n):.4f} {time.time() - t0:.0f}s", flush=True)
        pol.train(False); ms, md = measure(pol, sel), measure(pol, dev); c = {"pass": p, "loss": tot / (3 * len(fit)), "select": ms.mean(0).round(4).tolist(), "dev": md.mean(0).round(4).tolist()}
        curve.append(c); print("CURVE", tag, json.dumps(c), flush=True)
        if best is None or ms[:, :2].sum(1).mean() > best[0]:
            best = (float(ms[:, :2].sum(1).mean()), p, md)
    res.update(curve=curve, kept_pass=best[1], cols=["first", "followup", "followup_with_stop", "followup_answer_blind"], dev_kept=best[2].mean(0).round(4).tolist(), per_world=best[2].round(5).tolist(),
               before_per_world=m0.round(5).tolist(), posts=[r["post"] for r in dev], minutes=round((time.time() - t0) / 60, 1))
    json.dump(res, open(out / f"{tag}.json", "w"), indent=1); print("FT DONE", tag, res["dev_kept"], flush=True)


if __name__ == "__main__":
    main()
