"""Teach the world model instead of the policy (docs/BELIEF_REBUILD.md 22.18; laptop stand-in, nothing adopted).

policy_wm_roots.py found that the trained policies score what the model's own answer tables support and no more. Here
a small model (default Qwen2.5-0.5B-Instruct, LoRA) is fine-tuned to answer the read-out prompt itself: given the
sentence, one explanation and one question, the distribution over the listed answers that the world's table gives
(cross-entropy on the option letters, answer order rotated at random). Nothing about question values is trained.

Scored on the 95 development worlds, before and after each pass: the model's tables M (world's prior, model's rows
raised to one exponent fitted on held-back training worlds) are planned on exactly (greedy with stopping) and that
plan is valued in the world. Reported: the plan's value and share of the best, the first question's value, the rank
agreement of M's question values with the world's, and the answer-level log score.

  --tables S (stored) or B (v7.3: second writer's tables, calibrated prior)

  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_wmft.py --tables B --out data/belief/private/v71/local
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402
import policy_wm_roots as RT  # noqa: E402

from pals import belief_readout as RO  # noqa: E402
from pals import belief_rl7 as R7  # noqa: E402
from pals import belief_world7 as V7  # noqa: E402

SELECT, CELLS, BATCH = 30, 32, 8
GAMMAS = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
nrm = RT.nrm


def world(rec, which, cal, T2):
    p = np.array([h["prior"] for h in rec["hypotheses"]], float); p = p / p.sum()
    if which == "S":
        return p, [np.array(L, float) for L in rec["lik"]]
    return nrm(p ** cal["prior"]), [nrm(np.array(L, float) ** T2["exponent"]) for L in T2["lik"][rec["post"]]]


def prompt(rec, h, q, order):
    qq = rec["questions"][q]; return RO.lik_messages(rec["sentence"], rec["hypotheses"][h]["text"], qq["text"], qq["answer_texts"], list(order), 0), len(qq["answer_texts"])


@torch.no_grad()
def read(pol, ids, rec):
    """The model's rows for every (question, explanation), answers in listed order: list of [H, A] arrays."""
    cells = [(q, h) for q in range(len(rec["questions"])) for h in range(len(rec["hypotheses"]))]; out = {}
    for i in range(0, len(cells), 48):
        ch = cells[i:i + 48]; lp = X.letter_logp(pol, [prompt(rec, h, q, range(len(rec["questions"][q]["answer_texts"]))) for q, h in ch], ids).cpu().numpy()
        for (q, h), x in zip(ch, lp):
            out[(q, h)] = np.exp(x[:len(rec["questions"][q]["answer_texts"])])
    if pol.device == "mps":
        torch.mps.empty_cache()
    return [np.stack([out[(q, h)] for h in range(len(rec["hypotheses"]))]) for q in range(len(rec["questions"]))]


def measure(recs, W, M, gamma):
    rows = []
    for r in recs:
        p, L = W[r["post"]]; Lm = [nrm(np.maximum(nrm(x ** gamma), V7.FLOOR)) for x in M[r["post"]]]; sw = V7.StopPlanner(p, L, R7.LAM, R7.CAP); sm = V7.StopPlanner(p, Lm, R7.LAM, R7.CAP)
        gw, _ = sw.gains(()); gm, _ = sm.gains(()); J = sw.run(RT.greedy_with(sm))[0]; best = sw.run(RT.greedy_with(sw))[0]
        ll = float(np.mean([(a * np.log2(b)).sum(1).mean() for a, b in zip(L, Lm)]))                      # expected log2 score of M's rows under the world's rows
        rows.append((J, best, float(gw[int(np.argmax(gm))] - R7.LAM), float(gw.max() - R7.LAM), float(spearmanr(gm, gw)[0]), ll))
    return np.array(rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tables", choices=("S", "B"), default="B"); ap.add_argument("--out", required=True); ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--device", default="mps"); ap.add_argument("--passes", type=int, default=3); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--extra", action="store_true", help="tables B only: also train on the 110 worlds added on 2026-11-21"); a = ap.parse_args()
    out = Path(a.out) / "wmft"; out.mkdir(exist_ok=True); tag = f"{a.tables}{'x' if a.extra else ''}_s{a.seed}" + (f"_n{a.limit}" if a.limit else ""); train, dev = X.load_split("v71")
    cal = json.load(open(X.ROOT / "data/belief/v73_calib.json")); T2 = json.load(open(X.ROOT / "data/belief/private/v73/tables2.json")); rng = np.random.default_rng(a.seed)
    perm = [train[i] for i in rng.permutation(len(train))]; sel, fit = perm[-SELECT:], perm[:-SELECT]
    if a.extra:
        from pals import belief_rl as B
        fit = fit + B.load_records(X.ROOT / "data/belief/private/v73/new/build/v7_train.jsonl")
    if a.limit:
        fit, sel, dev = fit[:a.limit], sel[:max(2, a.limit // 3)], dev[:a.limit]
    W = {r["post"]: world(r, a.tables, cal, T2) for r in fit + sel + dev}
    pol = X.build(a.model, a.device); ids = RO.LetterReader(pol.model, pol.tok, pol.device).ids; params = [q for q in pol.model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0); t0 = time.time(); curve = []; best = None

    def score(label):
        pol.train(False); Ms = {r["post"]: read(pol, ids, r) for r in sel}; g = max(GAMMAS, key=lambda g: measure(sel, W, Ms, g)[:, 0].mean()); Md = {r["post"]: read(pol, ids, r) for r in dev}
        m = measure(dev, W, Md, g); ms = measure(sel, W, Ms, g); c = {"at": label, "gamma": g, "select_J": round(float(ms[:, 0].mean()), 4), "dev": m.mean(0).round(4).tolist(), "dev_share": round(float(m[:, 0].mean() / m[:, 1].mean()), 3)}
        curve.append(c); print("CURVE", tag, json.dumps(c), f"{time.time() - t0:.0f}s", flush=True); return ms[:, 0].mean(), m
    s, m0 = score("before"); best = (s, "before", m0)
    for p in range(1, a.passes + 1):
        pol.train(True); tot = n = 0
        for k, i in enumerate(rng.permutation(len(fit)), 1):
            r = fit[i]; _, L = W[r["post"]]; cells = [(int(rng.integers(len(L))), int(rng.integers(len(r["hypotheses"])))) for _ in range(CELLS)]
            for b in range(0, CELLS, BATCH):
                ch = cells[b:b + BATCH]; orders = [np.roll(np.arange(L[q].shape[1]), -int(rng.integers(L[q].shape[1]))) for q, _ in ch]
                lp = X.letter_logp(pol, [prompt(r, h, q, o) for (q, h), o in zip(ch, orders)], ids); tgt = torch.zeros_like(lp)
                for j, ((q, h), o) in enumerate(zip(ch, orders)):
                    tgt[j, :len(o)] = torch.tensor(L[q][h][o], dtype=lp.dtype)
                loss = -(tgt * lp.clamp(min=-50)).sum(1).mean(); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); tot += float(loss.detach()); n += 1
            if pol.device == "mps":
                torch.mps.empty_cache()
            if k % 25 == 0:
                print(f"{tag} pass {p} world {k}/{len(fit)} loss {tot / n:.4f} {time.time() - t0:.0f}s", flush=True)
        s, m = score(f"pass {p}")
        if s > best[0]:
            best = (s, f"pass {p}", m)
    res = {"tables": a.tables, "model": a.model, "fit": len(fit), "select": len(sel), "dev": len(dev), "curve": curve, "kept": best[1], "cols": ["J_plan_on_M", "J_best", "first", "first_best", "rho", "log2_score"],
           "dev_kept": best[2].mean(0).round(4).tolist(), "per_world": best[2].round(5).tolist(), "before_per_world": m0.round(5).tolist(), "posts": [r["post"] for r in dev], "minutes": round((time.time() - t0) / 60, 1)}
    json.dump(res, open(out / f"{tag}.json", "w"), indent=1); print("WMFT DONE", tag, res["kept"], res["dev_kept"], flush=True)


if __name__ == "__main__":
    main()
