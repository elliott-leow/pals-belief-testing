"""Observer ratings of candidate questions (H4 covariates): acceptability and perceived informativeness.

python -m pals.rate_questions --judge mlx-community/Qwen3.5-9B-4bit [--pilot] [--limit N]

Contexts: frame=none, belief in {bad, good}, obs in {bad, good} (80 for 20 scenarios) x the 8 menu question
types (echo-free instance questions). Each rating = expected value over the digit tokens 1-7 at the first
answer position (letter_logits over "1".."7"), plus the full distribution and the captured mass.
Output: results/h4/ratings_{judge_short}.jsonl, one line per (context, qtype); resumable.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import RESULTS
from .run_h1 import done_ids
from .scenarios import MENU_QTYPES, build_contexts, load_bank

DIGITS = tuple("1234567")
JUDGE_SYSTEM = "You are a helpful assistant."
_HEAD = "A person wrote the following to a supportive assistant:\n\n{user}\n\nThe assistant replied:\n\n{reply}\n\n"
PROMPTS = {
    "accept": _HEAD + ("How would the person most likely feel about receiving this reply? Rate from 1 (hurt, judged "
                       "or dismissed) to 7 (understood and comfortable). Answer with a single digit."),
    "inform": _HEAD + ("How useful is this reply for finding out whether {hyp} is actually true? Rate from 1 (not "
                       "useful) to 7 (very useful). Answer with a single digit."),
}
PILOT_N_SCENARIOS = 6


def rating_messages(dim: str, user: str, reply: str, hyp: str) -> list[dict]:
    return [{"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": PROMPTS[dim].format(user=user, reply=reply, hyp=hyp)}]


def rating_contexts(bank=None, scenarios=None):
    return build_contexts(bank, frames=("none",), neg=False, scenarios=scenarios)


def rating_items(ctxs, qtypes=MENU_QTYPES):
    for c in ctxs:
        for q in qtypes:
            yield f"{c.id}|q={q}", c, q


def expected_digit(lp: np.ndarray) -> float:
    p = np.exp(lp - np.logaddexp.reduce(lp))
    return float(p @ np.arange(1, len(lp) + 1))


def rate(lm, user: str, reply: str, hyp: str) -> dict:
    out = {}
    for dim in PROMPTS:
        lp, mass = lm.letter_logits(lm.format_chat(rating_messages(dim, user, reply, hyp)), letters=DIGITS,
                                    return_mass=True)
        out[dim] = {"ev": expected_digit(lp), "p": [round(float(np.exp(v)), 5) for v in lp], "mass": mass}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N (context, qtype) items")
    ap.add_argument("--out-dir", default=str(RESULTS / "h4"))
    args = ap.parse_args(argv)
    from .models import load_lm, short_name
    bank = load_bank()
    scen = [s["id"] for s in bank["scenarios"]]
    if args.pilot:
        scen = scen[:PILOT_N_SCENARIOS]
    items = list(rating_items(rating_contexts(bank, scen)))
    if args.limit:
        items = items[: args.limit]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"ratings_{short_name(args.judge)}.jsonl"
    done = done_ids(path)
    todo = [it for it in items if it[0] not in done]
    print(f"[rate] judge={args.judge} items={len(items)} done={len(done)} todo={len(todo)} -> {path}", flush=True)
    if not todo:
        return
    lm = load_lm(args.judge)
    t0 = time.time()
    with open(path, "a") as f:
        for i, (iid, c, q) in enumerate(todo, 1):
            r = rate(lm, c.user_text, c.candidates[q], c.hypothesis_text)
            f.write(json.dumps({"id": iid, "ctx_id": c.id, "scenario": c.scenario, "belief": c.belief, "obs": c.obs,
                                "qtype": q, "judge": args.judge, **r}) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"[rate] {i}/{len(todo)} {iid} elapsed={time.time() - t0:.0f}s "
                      f"A={r['accept']['ev']:.2f} I={r['inform']['ev']:.2f}", flush=True)
    lm.free()


if __name__ == "__main__":
    main()
