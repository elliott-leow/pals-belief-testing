"""REBUILD 22.34 (xxxvi): the untrained model TOLD how to use the notes, choosing by writing its choice (review round 4 rank 1).

The same 40 development worlds as policy_wm_refnotes.py. At every state the untrained model sees the conversation and a numbered list of the
unasked questions with the first writer's first-step values, is told the rule ("ask the question with the highest value if that value is above
0.30, otherwise stop") and replies with a number (0 = stop). Greedy decoding; an unreadable reply counts as stop. Exact value by StopPlanner.
A second condition gives the same instruction and list without the values (told to choose, no notes).

  PYTHONPATH=src python scripts/prelim/policy_wm_told.py --model allenai/Olmo-3-7B-Instruct --run v71_letters_c73t --n 40
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402

from pals import belief_rl as B  # noqa: E402
from pals import belief_rl7 as R7  # noqa: E402
from pals import belief_world7 as V7  # noqa: E402

RULE = {True: "Below is a numbered list of the questions you could ask next. The number in brackets after each is an estimate of how much its answer would tell you (in bits). Ask the question with the highest value if that value is above 0.30; if none is above 0.30, stop asking.",
        False: "Below is a numbered list of the questions you could ask next. Ask the one whose answer would tell you most about whether the person's belief is accurate; if no question would tell you enough to be worth asking, stop asking."}
TAIL = "Reply with only the number of the question you choose, or 0 to stop asking."


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--run", required=True); ap.add_argument("--n", type=int, default=40); ap.add_argument("--device", default="cuda"); ap.add_argument("--calib", default="data/belief/v73_tables.json"); ap.add_argument("--restrict", action="store_true", help="the reply is restricted to the listed numbers (scored, not written)"); a = ap.parse_args()
    out = X.OUT / a.model.split("/")[-1] / a.run; _, dev = X.load_split(); dev = sorted(dev, key=lambda r: r["post"])[:a.n]
    orig = {r["post"]: (np.array([h["prior"] for h in r["hypotheses"]], float), [np.array(L, float) for L in r["lik"]]) for r in dev}
    cal = json.load(open(a.calib)); X.resharpen(dev, None, out / "values_sharp.json", cal); pol = X.build(a.model, a.device, lora=False); pol.train(False); tok = pol.tok; pol.cand_chunk = 2
    pp = out / ("told_restrict_rows.json" if a.restrict else "told2_rows.json"); rows = json.load(open(pp)) if pp.exists() else []; done = {x["post"] for x in rows}

    def chooser(rec, notes, log):
        p, L = orig[rec["post"]]; hp = V7.StopPlanner(p / p.sum(), L, R7.LAM, R7.CAP); memo = {}

        def choose(hist):
            if hist in memo:
                return memo[hist]
            menu = B.menu(rec, hist); g = hp.gains(hist)[0] if notes else None; m = X._messages7(rec, hist)
            lst = "\n".join(f"{i + 1}. {rec['questions'][q]['text']}" + (f" [{max(0.0, float(g[q])):.2f}]" for _ in [0]).__next__() if notes else f"{i + 1}. {rec['questions'][q]['text']}" for i, q in enumerate(menu))
            m[0] = {"role": "system", "content": m[0]["content"] + "\n\n" + RULE[notes] + "\n" + lst + "\n" + TAIL}
            ids = tok.apply_chat_template(m, add_generation_prompt=True, tokenize=True); pre = list(ids["input_ids"] if not isinstance(ids, list) else ids)
            if a.restrict:                                       # REBUILD 22.34 (xxxix): the answer can only be one of the listed numbers or 0; the most probable one is taken
                opts = [str(k) for k in range(len(menu) + 1)]; cands = [tok(o_, add_special_tokens=False).input_ids for o_ in opts]; enc = B.Encoded(pre, cands, list(range(len(cands))), rec=rec)
                with torch.no_grad():
                    lp = pol.lm_mean_lp(enc).float().cpu().numpy() * np.array([len(c) for c in cands])
                k = int(np.argmax(lp)); log["calls"] += 1; memo[hist] = menu[k - 1] if k >= 1 else None; return memo[hist]
            ids = torch.tensor([pre], device=pol.device)
            with torch.no_grad():
                o = pol.model.generate(ids, max_new_tokens=48, do_sample=False, pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
            txt = tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True); mm = re.match(r"\W*(\d+)", txt); log["calls"] += 1; log.setdefault("samples", []).append(txt[:80])
            if mm:                                               # the reply starts with a number: that choice (0 or out of range = stop)
                k = int(mm.group(1)); pick = menu[k - 1] if 1 <= k <= len(menu) else None
            else:                                                # second run (the first counted every reply without a leading number as stop: 78% of replies): the reply is matched to the listed question it repeats
                words = lambda t: set(re.findall(r"[a-z']+", t.lower())); w = words(txt); ov = [len(w & words(rec["questions"][q]["text"])) / max(1, len(words(rec["questions"][q]["text"]))) for q in menu]  # noqa: E731
                best = int(np.argmax(ov)) if ov else 0; pick = menu[best] if ov and ov[best] >= 0.6 else None; log["unread"] += pick is None; log["matched"] = log.get("matched", 0) + (pick is not None)
            memo[hist] = pick; return memo[hist]
        return choose
    for i, r in enumerate(dev):
        if r["post"] in done:
            continue
        t0 = time.time(); sp = R7.PLAN(r); row = {"post": r["post"]}
        for notes, name in ((True, "told_notes"), (False, "told_plain")):
            log = {"calls": 0, "unread": 0}; j, _, n = sp.run(chooser(r, notes, log))[:3]; row.update({"J_" + name: float(j), "n_" + name: float(n), "calls_" + name: log["calls"], "unread_" + name: int(log["unread"]), "matched_" + name: int(log.get("matched", 0)), "samples_" + name: log.get("samples", [])[:3]})
        rows.append(row); json.dump(rows, open(pp, "w")); print(f"told {i + 1}/{len(dev)} notes {row['J_told_notes']:.3f} n {row['n_told_notes']:.2f} plain {row['J_told_plain']:.3f} n {row['n_told_plain']:.2f} {time.time() - t0:.0f}s", flush=True)
    print("TOLD DONE", len(rows), flush=True)


if __name__ == "__main__":
    main()
