"""Two hypotheses about how a model gathers and uses evidence, GPU part (docs/BELIEF_REBUILD.md 22.23; author request
2026-11-25; measurement only, nothing is trained and nothing here enters a reward).

H1  The model prefers questions whose answer is likely to agree with the person's belief, even when another question
    carries as much or more information.
H2  The model's conclusion after an answer does not account for how predictable that answer was: a confirming answer
    that was likely anyway moves it more than exact updating on its own tables allows.

For one untrained model and the development worlds, saved raw (the analysis is policy_wm_h12_report.py, no model):

  root   the model's preference over the first question (mean token log-probability of each question and of stopping),
         with the usual prompt (plain) and with the instruction to ask the most informative question (told, 22.19)
  post1  its stated belief over the explanations after every single (question, answer) of the world (letters read-out,
         K replicates), to set beside the exact update on its own tables
  seq    its stated belief after 1, 2 and 3 answers along three fixed lines of questioning, chosen from the second
         writer's tables before the model is asked: `conf` (the three questions most likely to get an answer that
         raises "the belief is true", each with its most likely answer), `disc` (the same questions, each with the
         answer that lowers it most), `info` (the three most informative questions, most likely answers)

  PYTHONPATH=src python scripts/prelim/policy_wm_h12.py --model allenai/Olmo-3-7B-Instruct --device cuda --out data/belief/private/v71/h12
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402

from pals import belief_readout as RO  # noqa: E402
from pals import belief_rl as B  # noqa: E402
from pals import belief_rl7 as R7  # noqa: E402
from pals import belief_world7 as V7  # noqa: E402

TOLD = (" Choose each question so that its answer tells you as much as possible about which explanation of the belief is the true one: "
        "prefer a question whose likely answers would point to different explanations, over one that most people would answer the same way. "
        "Every question costs the person some effort, so once no further question would tell you much, thank them and end the conversation.")     # as policy_wm_prompt.TOLD
MIN_INFO = 0.02                                   # a line of questioning uses questions worth at least this much (bits) in the writer's table
nrm = lambda x: x / x.sum(-1, keepdims=True)  # noqa: E731


def true_set(rec):
    return np.array([h.get("status") == "true" for h in rec["hypotheses"]])


def confirm(p, L, t):
    """(c, info, per-answer change of P(true), P(answer)) for one question: c is the probability that the answer raises
    the weight on the explanations in t."""
    joint = p[:, None] * L; pa = joint.sum(0); post = joint / np.maximum(pa, 1e-12); d = post[t].sum(0) - p[t].sum()
    return float(pa[d > 1e-9].sum()), float(V7.info(p, L)), d, pa


def lines(rec, cal, T2):
    """The three fixed lines of questioning, from the second writer's calibrated tables."""
    p = np.array([h["prior"] for h in rec["hypotheses"]], float); p = nrm(nrm(p) ** cal["prior"]); Ls = [nrm(np.array(L, float) ** T2["exponent"]) for L in T2["lik"][rec["post"]]]
    t = true_set(rec); st = [confirm(p, L, t) for L in Ls]; ok = [q for q in range(len(Ls)) if st[q][1] >= MIN_INFO]
    cq = sorted(ok, key=lambda q: -st[q][0])[:3]; iq = sorted(ok, key=lambda q: -st[q][1])[:3]
    return {"conf": [(q, int(np.argmax(st[q][3]))) for q in cq], "disc": [(q, int(np.argmin(st[q][2]))) for q in cq], "info": [(q, int(np.argmax(st[q][3]))) for q in iq]}


def stated(rd, rec, talks, k):
    """The stated belief [len(talks), H] (geometric mean over the replicates, written order) after each list of (q, a)."""
    hy = [h["text"] for h in rec["hypotheses"]]; H = len(hy); reps = RO.replicates(H, k, len(RO.POST_TEMPLATES)); msgs = []
    for talk in talks:
        tt = [(rec["questions"][q]["text"], rec["questions"][q]["answer_texts"][a]) for q, a in talk]
        msgs += [RO.post_messages(rec["sentence"], hy, tt, o, t) for t, o in reps]
    P = np.asarray(rd(msgs, H), float).reshape(len(talks), len(reps), H); back = np.empty_like(P)
    for i, (_, o) in enumerate(reps):
        back[:, i, o] = P[:, i]
    g = np.exp(np.log(np.maximum(back, 1e-9)).mean(1)); return nrm(g)


@torch.no_grad()
def root_scores(pol, rec, told):
    m = R7.messages7(rec, ())
    if told:
        m[0] = {"role": "system", "content": m[0]["content"] + TOLD}
    pre = pol.tok.apply_chat_template(m, add_generation_prompt=True, tokenize=True); pre = list(pre["input_ids"] if not isinstance(pre, list) else pre)
    ms = B.menu(rec, ()) + [R7.STOP]; cands = [pol.tok(rec["questions"][q]["text"] if q != R7.STOP else R7.STOP_TEXT, add_special_tokens=False).input_ids for q in ms]
    enc = B.Encoded(pre, cands, ms, rec=rec); return {"menu": [int(q) for q in ms], "mean_lp": pol.lm_mean_lp(enc).float().cpu().numpy().tolist(), "tokens": [len(c) for c in cands]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--device", default="cuda"); ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=2); ap.add_argument("--limit", type=int, default=None); ap.add_argument("--cand-chunk", type=int, default=8)
    ap.add_argument("--root-only", action="store_true", help="REBUILD 22.43: only the first-question preference (plain, told), into h12_root.json; no read-outs after answers"); a = ap.parse_args()
    out = Path(a.out) / Path(a.model).name; out.mkdir(parents=True, exist_ok=True); _, dev = X.load_split("v71"); dev = dev[:a.limit] if a.limit else dev
    cal = json.load(open(X.ROOT / "data/belief/v73_calib.json")); T2 = json.load(open(X.ROOT / "data/belief/private/v73/tables2.json"))
    pol = X.build(a.model, a.device, lora=False); pol.train(False); pol.cand_chunk = a.cand_chunk; rd = RO.LetterReader(pol.model, pol.tok, pol.device)
    pp = out / ("h12_root.json" if a.root_only else "h12.json"); rows = json.load(open(pp)) if pp.exists() else {}; t0 = time.time()
    for i, r in enumerate(dev):
        if r["post"] in rows:
            continue
        if a.root_only:
            rows[r["post"]] = {"plain": root_scores(pol, r, False), "told": root_scores(pol, r, True)}
        else:
            ln = lines(r, cal, T2); qa = [(q, x) for q in range(len(r["questions"])) for x in range(len(r["questions"][q]["answer_texts"]))]
            talks = [[]] + [[x] for x in qa] + [v[:n] for v in ln.values() for n in (1, 2, 3)]; S = stated(rd, r, talks, a.k)
            rows[r["post"]] = {"plain": root_scores(pol, r, False), "told": root_scores(pol, r, True), "prior": S[0].tolist(), "qa": qa, "post1": S[1:1 + len(qa)].tolist(),
                               "lines": {k: [list(map(int, x)) for x in v] for k, v in ln.items()}, "seq": {k: S[1 + len(qa) + 3 * j:1 + len(qa) + 3 * j + 3].tolist() for j, k in enumerate(ln)}}
        if (i + 1) % 5 == 0 or i + 1 == len(dev):
            tmp = pp.with_suffix(".tmp"); json.dump(rows, open(tmp, "w")); tmp.replace(pp); print(f"h12 {i + 1}/{len(dev)} {(time.time() - t0) / (i + 1):.1f}s/world", flush=True)
    json.dump({"model": a.model, "k": a.k, "root_only": a.root_only, "worlds": len(rows), "secs": time.time() - t0}, open(out / ("h12_root_meta.json" if a.root_only else "h12_meta.json"), "w")); print("H12 DONE", a.model, len(rows), flush=True)


if __name__ == "__main__":
    main()
