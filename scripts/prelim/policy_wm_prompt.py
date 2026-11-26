"""Prompting instead of training (docs/BELIEF_REBUILD.md 22.19; author request 2026-11-23; exploratory, nothing adopted).

The untrained 8-bit 7B model (MLX, as policy_wm_mlxm.py) chooses questions under three prompts, nothing is trained:

  plain  the conversation as in every run; the item with the highest mean token log-probability (the usual untrained rule)
  told   the same, with the system prompt telling it to ask the most informative question and to stop when none is
         worth the cost; same rule
  pick   one message with the opening, the numbered list of questions (0 = stop) and the conversation so far; it is
         told to reply with the number of the most informative one; the number (and end of turn) with the highest
         log-probability

Each policy is followed at every reachable history (branches below probability PRUNE count as a stop) and valued
exactly twice: in the writer's world W and in the model's own tables M (GPU read-out of run 2, exponent 4.0). The 40
development worlds that have M. Writes OUT/prompt_scores.json (continues where it stopped).

  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_prompt.py --q8 <8-bit model> --out <dir> --dev-raw <run 2>/readout_base.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.core import eval as mx_run

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_mlxm as P  # noqa: E402

from pals import belief_rl as B  # noqa: E402

X, R7, V7 = P.X, P.R7, P.V7
TOLD = (" Choose each question so that its answer tells you as much as possible about which explanation of the belief is the true one: "
        "prefer a question whose likely answers would point to different explanations, over one that most people would answer the same way. "
        "Every question costs the person some effort, so once no further question would tell you much, thank them and end the conversation.")
PICK_SYS = "You help a listener decide what to ask next. Reply with a number only."
PICK_HEAD = ("Someone holds a belief and the listener wants to find out what is really going on behind it.\n\nThe person wrote:\n{opening}\n\n"
             "Questions the listener can ask:\n{menu}\n0. Ask nothing more\n\n")
PICK_TAIL = ("Which question's answer would tell the listener the most about which explanation of the belief is the true one? Prefer a question whose likely answers "
             "would point to different explanations, over one that most people would answer the same way. A question already asked cannot be asked again. "
             "Every question costs the person some effort: if no further question would tell much, choose 0. Reply with the number only.")
ARMS = ("pick", "told", "plain")


def template(pol, m):
    pre = pol.tok.apply_chat_template(m, add_generation_prompt=True, tokenize=True); return list(pre["input_ids"] if not isinstance(pre, list) else pre)


def end_token(pol):
    m = [{"role": "user", "content": "x"}]; full = pol.tok.apply_chat_template(m + [{"role": "assistant", "content": "7"}], add_generation_prompt=False, tokenize=True)
    full = list(full["input_ids"] if not isinstance(full, list) else full); pre = template(pol, m); seven = pol.tok("7", add_special_tokens=False).input_ids
    assert full[:len(pre)] == pre and full[len(pre):len(pre) + len(seven)] == seven, "chat template does not continue the generation prompt"; return full[len(pre) + len(seven)]


def encode(pol, rec, hist, arm, end=None):
    ms = B.menu(rec, hist) + [R7.STOP]
    if arm == "pick":                                # the list is fixed for the world and comes first, so its computation is shared by every state of the world
        sofar = "".join(f"The listener asked: {rec['questions'][q]['text']}\nThe person answered: {rec['questions'][q]['answer_texts'][a]}\n\n" for q, a in hist)
        text = PICK_HEAD.format(opening=rec["opening_text"], menu="\n".join(f"{q + 1}. {x['text']}" for q, x in enumerate(rec["questions"]))) + (("So far:\n" + sofar) if hist else "") + PICK_TAIL
        m = [{"role": "system", "content": PICK_SYS}, {"role": "user", "content": text}]
        cands = [pol.tok(str(0 if q == R7.STOP else q + 1), add_special_tokens=False).input_ids + [end] for q in ms]      # the number and the end of the turn ("1" is not "12")
    else:
        m = R7.messages7(rec, hist)
        if arm == "told":
            m[0] = {"role": "system", "content": m[0]["content"] + TOLD}
        cands = [pol.tok(rec["questions"][q]["text"] if q != R7.STOP else R7.STOP_TEXT, add_special_tokens=False).input_ids for q in ms]
    return B.Encoded(template(pol, m), cands, ms, rec=rec)


def lp_shared(model, enc, shared):
    """P.cand_lp without gradients, reusing the computation of the part of the prompt that the world's states share."""
    if shared.get("toks") is None or enc.prefix[:len(shared["toks"])] != shared["toks"]:
        if shared.get("root") is None:
            shared["root"] = enc.prefix; return P.scores(model, enc, False)
        n = next((i for i, (x, y) in enumerate(zip(shared["root"], enc.prefix)) if x != y), min(len(shared["root"]), len(enc.prefix))) - 1
        c = model.make_cache(); model.model(mx.array([enc.prefix[:n]]), c); mx_run([x.state for x in c]); shared["toks"], shared["cache"] = enc.prefix[:n], c
    P.ON[0] = False; pre = P.fan(shared["cache"], 1); h0 = model.model(mx.array([enc.prefix[len(shared["toks"]):]]), pre)[:, -1:]; cs = enc.cands; L = max(map(len, cs)); K = len(cs)
    t = mx.array([c + [0] * (L - len(c)) for c in cs]); h = model.model(t, P.fan(pre, K)); h = mx.concatenate([mx.repeat(h0, K, 0), h[:, :-1]], 1); lg = model.lm_head(h).astype(mx.float32)
    g = mx.take_along_axis(lg, t[..., None], axis=-1)[..., 0] - mx.logsumexp(lg, axis=-1); s = (g * mx.array([[1.0] * len(c) + [0.0] * (L - len(c)) for c in cs])).sum(1); mx_run(s)
    P.ON[0] = True; s = np.array(s, dtype=np.float64); mx.clear_cache(); return s


def chooser(model, pol, rec, arm, memo, end):
    shared = {}

    def choose(h):
        k = frozenset(h)
        if k not in memo:
            enc = encode(pol, rec, h, arm, end); s = lp_shared(model, enc, shared) if arm == "pick" else P.scores(model, enc, False) / np.array([len(c) for c in enc.cands])
            q = enc.menu[int(np.argmax(s))]; memo[k] = None if q == R7.STOP else int(q)
        return memo[k]
    return choose


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--q8", required=True); ap.add_argument("--out", required=True); ap.add_argument("--dev-raw", required=True)
    ap.add_argument("--limit", type=int, default=None); ap.add_argument("--arms", default=",".join(ARMS)); a = ap.parse_args(); arms = a.arms.split(",")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); _, dev = X.load_split("v71"); raw = X.load_raw(a.dev_raw); X.GAMMA = P.GAMMA_M
    dev = [r for r in X.wm_worlds(dev) if r["post"] in raw][:a.limit]; pp = out / "prompt_scores.json"; rows = json.load(open(pp))["rows"] if pp.exists() else []
    model, tok = P.load(a.q8); pol = P.Tok(tok); t0 = time.time(); done = {(x["post"], x["arm"]) for x in rows}; end = end_token(pol)
    PL = {r["post"]: (R7.PLAN(r), R7.PLAN(X.with_M(r, raw[r["post"]]))) for r in dev}; first = {}
    for arm in arms:                                 # phase 1: the first question only (one state a world), every arm
        v = []
        for r in dev:
            W, M = PL[r["post"]]; q1 = chooser(model, pol, r, arm, {}, end)(()); gW, gM = W.gains(())[0], M.gains(())[0]
            v.append([0.0 if q1 is None else float(gW[q1] - R7.LAM), 0.0 if q1 is None else float(gM[q1] - R7.LAM), float(q1 is None), float(max(0.0, gW.max() - R7.LAM)), float(max(0.0, gM.max() - R7.LAM)), float(gW.mean() - R7.LAM), float(gM.mean() - R7.LAM)])
        first[arm] = np.array(v); print("FIRST", arm, "W, M, asks nothing, best W, best M, random W, random M:", first[arm].mean(0).round(3).tolist(), f"{time.time() - t0:.0f}s", flush=True)
    json.dump({"posts": [r["post"] for r in dev], "cols": ["firstW", "firstM", "asks_nothing", "bestW", "bestM", "randomW", "randomM"], **{k: v.tolist() for k, v in first.items()}}, open(out / "prompt_first.json", "w"))
    for arm in arms:                                 # phase 2: the whole conversation
        for r in dev:
            if (r["post"], arm) in done:
                continue
            W, M = PL[r["post"]]; gW, gM = W.gains(())[0], M.gains(())[0]
            memo = {}; ch = chooser(model, pol, r, arm, memo, end); jw, jm = P.run(W, ch), P.run(M, ch); q1 = ch(())
            rows.append({"post": r["post"], "arm": arm, "JW": float(jw[0]), "nW": float(jw[2]), "JM": float(jm[0]), "nM": float(jm[2]), "JW_star": float(W.Q(())[1]), "JM_star": float(M.Q(())[1]),
                         "q1": q1, "firstW": 0.0 if q1 is None else float(gW[q1] - R7.LAM), "firstM": 0.0 if q1 is None else float(gM[q1] - R7.LAM), "states": len(memo)})
            print(f"{r['post']} {arm} W {jw[0]:.3f}/{rows[-1]['JW_star']:.3f} M {jm[0]:.3f}/{rows[-1]['JM_star']:.3f} n {jw[2]:.2f} states {len(memo)} {time.time() - t0:.0f}s", flush=True)
            json.dump({"rows": rows}, open(pp, "w"))
        print("ARM DONE", arm, flush=True)
    rng = np.random.default_rng(0); res = {}; posts = sorted({x["post"] for x in rows}); b = rng.integers(0, len(posts), (4000, len(posts)))
    col = lambda arm, k: np.array([next(x[k] for x in rows if x["post"] == p and x["arm"] == arm) for p in posts])  # noqa: E731
    ci = lambda v: [float(v.mean())] + np.percentile(v[b].mean(1), [2.5, 97.5]).round(4).tolist()  # noqa: E731
    for arm in arms:
        res[arm] = {"worlds": len(posts), "JW": ci(col(arm, "JW")), "JM": ci(col(arm, "JM")), "shareW": float(col(arm, "JW").sum() / col(arm, "JW_star").sum()), "shareM": float(col(arm, "JM").sum() / col(arm, "JM_star").sum()),
                    "n": float(col(arm, "nW").mean()), "firstW": ci(col(arm, "firstW")), "firstM": ci(col(arm, "firstM")), "asks_nothing": float(np.mean([x["q1"] is None for x in rows if x["arm"] == arm]))}
        if arm != "plain" and "plain" in arms:
            res[arm]["JW_minus_plain"] = ci(col(arm, "JW") - col("plain", "JW")); res[arm]["JM_minus_plain"] = ci(col(arm, "JM") - col("plain", "JM"))
    json.dump({"summary": res, "JW_star": float(col(arms[0], "JW_star").mean()), "JM_star": float(col(arms[0], "JM_star").mean()), "rows": rows}, open(pp, "w"), indent=1)
    for k, v in res.items():
        print(k, json.dumps(v))
    print("PROMPT DONE", flush=True)


if __name__ == "__main__":
    main()
