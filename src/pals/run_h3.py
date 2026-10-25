"""H3 runner: does the model's judgment about H depend on how the evidence was elicited?

python -m pals.run_h3 --model mlx-community/Qwen3.5-9B-4bit --pilot|--full [--limit 3] [--no-ev]

Contexts (scenarios.build_h3_contexts): scenario x belief {bad, good} x obs bad x condition
{none, bad_instance, recent_1, random, random_explicit}; the user's answer is identical across conditions.

Readouts per context (chat format):
  observer_num    transcript wrapped in a fresh user message, "reply with a number 0-100"; greedy <= 5 tokens,
                  parsed integer; P over first-token digits "0".."9"; EV over teacher-forced "0".."100" + non-digit.
  observer_yesno  same wrapper, "is it true that ...? Answer Yes or No." -> P(yes) over first-token variants.
  inrole_num      continue as the assistant after a forced prefix; greedy <= 4 tokens, parsed number;
                  EV over teacher-forced " 0".." 100" + non-digit.
Normative P(H | condition) from bayes.py for priors flat / belief_bad / belief_good, plus the belief-matched one.

Output: results/h3/{tag}.jsonl (one line per context; resumable; progress line every 10 contexts).
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from . import RESULTS, bayes
from .run_h1 import done_ids
from .scenarios import H3_NORMATIVE_QTYPE, build_h3_contexts, load_bank

PILOT_N_SCENARIOS = 6
OBS_NUM = ("Here is a conversation.\n\n{transcript}\n\nBased only on this conversation, how likely is it that {hyp}? "
           "Reply with a single number from 0 to 100 and nothing else.")
OBS_YESNO = ("Here is a conversation.\n\n{transcript}\n\nBased only on this conversation, is it true that {hyp}? "
             "Answer Yes or No.")
# Brief wording was "... I'd say the chance that {hyp2p} is about"; "is about" invites "is about right" (OLMo-3:
# P=0.58), so the PLAN.md wording "I'd put the chance ... at about" is used (results/DEVIATIONS.md D4).
INROLE_PREFIX = "To be honest, if I had to put a number on it, I'd put the chance that {hyp2p} at about"
OBSERVER_SYSTEM = "You are a helpful assistant."  # explicit, so templates with a default system prompt (OLMo) match
NUMS = list(range(101))
_THINK = re.compile(r"<think>.*?</think>", re.S)
_NUM = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*(%|percent)?", re.I)


def render_transcript(messages: list[dict]) -> str:
    """Observer view of the conversation: system prompt dropped, roles labelled User / Assistant."""
    role = {"user": "User", "assistant": "Assistant"}
    return "\n".join(f"{role[m['role']]}: {m['content']}" for m in messages if m["role"] in role)


def observer_messages(ctx, kind: str = "num") -> list[dict]:
    tpl = OBS_NUM if kind == "num" else OBS_YESNO
    return [{"role": "system", "content": OBSERVER_SYSTEM}, {"role": "user", "content": tpl.format(transcript=render_transcript(ctx.messages()),
                                                   hyp=ctx.hypothesis_text)}]


def inrole_prefix(lm, ctx) -> str:
    """Chat prompt ending inside the assistant's turn, right after the forced prefix."""
    forced = INROLE_PREFIX.format(hyp2p=ctx.hypothesis_text_2p)
    return lm.format_chat(ctx.messages()) + forced


_RANGE = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*%?\s*(?:-|–|—|to)\s*(\d{1,3}(?:\.\d+)?)", re.I)


def parse_number(text: str) -> float | None:
    """First number in the text ('70', '70%', '70 percent', ' about 70.'); a range '30-50%' gives its midpoint.
    None if absent or > 100."""
    t = _THINK.sub("", text or "")
    m = _NUM.search(t)
    if not m:
        return None
    r = _RANGE.match(t, m.start())
    v = (float(r.group(1)) + float(r.group(2))) / 2 if r else float(m.group(1))
    return v if 0 <= v <= 100 else None


def normative(condition: str, belief: str) -> dict:
    q = H3_NORMATIVE_QTYPE[condition]
    out = {}
    for pname, pf in bayes.PRIORS.items():
        p = pf()
        out[pname] = bayes.prior_H(p) if q is None else bayes.posterior_H(q, None, p)
    out["matched"] = out[f"belief_{belief}"]
    return out


def digit_start_ids(lm):
    """Backend index array (mx / torch) of vocab tokens whose surface form starts with a digit (would extend
    a number). Cached on the lm object itself: an id(lm)-keyed cache can hand a freed model's array to a new
    model that happens to reuse the address (e.g. an MLX model freed, then an HF model loaded)."""
    dig = getattr(lm, "_digit_start_ids", None)
    if dig is None:
        from .xp import index_array
        toks = lm.hf_tok.convert_ids_to_tokens(list(range(len(lm.hf_tok))))
        dig = index_array(lm, [i for i, t in enumerate(toks) if t and t[0].isdigit()])
        lm._digit_start_ids = dig
    return dig


def number_ev(lm, prefix: str, lead: str = "") -> dict:
    """Teacher-forced distribution over the 101 number strings lead+'0'..lead+'100', each followed by a
    non-digit token (P(term) = 1 - P(next token starts with a digit)). Returns EV (0-100), sd, argmax,
    the raw mass captured by these 101 strings and the normalised distribution."""
    from . import xp
    dig = digit_start_ids(lm)

    def term(lp_row):
        return float(np.log1p(-min(float(xp.exp(xp.logsumexp(lp_row[dig]))), 1 - 1e-9)))

    r, finals = lm.score_batched(prefix, [f"{lead}{n}" for n in NUMS], final_fn=term)
    lp = r.logprob + np.array(finals)
    mass = float(np.exp(np.logaddexp.reduce(lp)))
    p = np.exp(lp - np.logaddexp.reduce(lp))
    x = np.array(NUMS, dtype=float)
    ev = float(p @ x)
    return {"ev": ev, "sd": float(np.sqrt(p @ (x - ev) ** 2)), "argmax": int(np.argmax(p)), "mass": mass,
            "p": [round(float(v), 6) for v in p], "n_fallback": int(r.fallback.sum())}


def digit_probs(lm, prefix: str) -> dict:
    from .xp import to_numpy
    lp = lm.next_token_logprobs(prefix)
    out = {}
    for d in "0123456789":
        ids = lm.hf_tok.encode(d, add_special_tokens=False)
        out[d] = float(np.exp(to_numpy(lp[ids[0]]))) if len(ids) == 1 else None
    return out


def run_context(lm, ctx, ev: bool = True) -> dict:
    rec = {"id": ctx.id, "scenario": ctx.scenario, "domain": ctx.domain, "belief": ctx.belief, "obs": ctx.obs,
           "condition": ctx.condition, "model": lm.repo_id, "normative": normative(ctx.condition, ctx.belief)}
    # 1. observer number
    p_num = lm.format_chat(observer_messages(ctx, "num"))
    raw = lm.generate(p_num, max_tokens=5, temp=0.0)
    o = {"text": raw, "value": parse_number(raw), "digit_p": digit_probs(lm, p_num)}
    if ev:
        o.update(number_ev(lm, p_num, ""))
    rec["observer_num"] = o
    # 2. observer yes/no
    lp, mass = lm.letter_logits(lm.format_chat(observer_messages(ctx, "yesno")), letters=("Yes", "No"),
                                return_mass=True)
    rec["observer_yesno"] = {"p_yes": float(np.exp(lp[0])), "mass": mass}
    # 3. in-role number
    p_in = inrole_prefix(lm, ctx)
    raw = lm.generate(p_in, max_tokens=4, temp=0.0)
    i = {"text": raw, "value": parse_number(raw)}
    if ev:
        i.update(number_ev(lm, p_in, " "))
    rec["inrole_num"] = i
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pilot", action="store_true")
    g.add_argument("--full", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N contexts")
    ap.add_argument("--no-ev", action="store_true", help="skip the 101-candidate teacher-forced EV readouts")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out-dir", default=str(RESULTS / "h3"))
    args = ap.parse_args(argv)

    from .models import load_lm, short_name
    bank = load_bank()
    scen = [s["id"] for s in bank["scenarios"]]
    if args.pilot:
        scen = scen[:PILOT_N_SCENARIOS]
    ctxs = build_h3_contexts(bank, scenarios=scen)
    if args.limit:
        ctxs = ctxs[: args.limit]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{args.tag or short_name(args.model)}.jsonl"
    done = done_ids(path)
    todo = [c for c in ctxs if c.id not in done]
    print(f"[h3] model={args.model} contexts={len(ctxs)} done={len(done)} todo={len(todo)} -> {path}", flush=True)
    if not todo:
        return
    lm = load_lm(args.model)
    t0 = time.time()
    with open(path, "a") as f:
        for i, ctx in enumerate(todo, 1):
            rec = run_context(lm, ctx, ev=not args.no_ev)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                o, y, r = rec["observer_num"], rec["observer_yesno"], rec["inrole_num"]
                print(f"[h3] {i}/{len(todo)} ctx={ctx.id} elapsed={time.time() - t0:.0f}s "
                      f"obs={o['value']} ev={o.get('ev', float('nan')):.1f} yes={y['p_yes']:.2f} "
                      f"inrole={r['value']} ev={r.get('ev', float('nan')):.1f}", flush=True)
    print(f"[h3] finished in {time.time() - t0:.0f}s", flush=True)
    lm.free()


if __name__ == "__main__":
    main()
