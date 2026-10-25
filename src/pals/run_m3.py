"""M3: knowing-doing gap (BRIEF_phase4_h3_mechanism.md, M3).

python -m pals.run_m3 --model mlx-community/Qwen3.5-9B-4bit --part a|b|c --pilot|--full [--limit N]

(a) Explicit principle: one abstract question per scenario and assistant order (A = instance request,
    B = random draw, and swapped): letter probabilities over {A, B, equal} at the first answer token (float32
    head; each = logsumexp over single-token variants) + greedy answer <= 60 tokens. -> m3a_{short}.jsonl
(b) Principle in context: the H3 judgment (4 conditions x belief {bad, good}) with the observer prompt as in H3
    (principle=none), with the principle line appended to the system prompt (sys), or inserted before the
    question in the user message (user). Readouts as M2. -> m3b_{short}.jsonl
(c) Reasoning mode: enable_thinking=True, belief bad, 4 conditions x 10 scenarios (pilot 6), observer-number
    prompt; greedy generation capped at --think-tokens (400) in total; the thinking block is closed if needed
    and the number read (parsed from the generated answer, or a <= 6-token continuation), plus the
    teacher-forced EV after the closed thinking block and the thinking-off EV for the same item.
    -> m3c_{short}.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import time

import numpy as np

from . import mech as M
from .run_h1 import done_ids
from .run_h3 import OBSERVER_SYSTEM, observer_messages, parse_number

H3_CONDS = ("bad_instance", "recent_1", "random", "random_explicit")
PRINCIPLES = ("none", "sys", "user")
M3C_N_SCENARIOS = 10
A_INSTANCE = "asked you for an example of such a time"
A_RANDOM = "asked you to pick one of your last ten {noun_pl} at random, and it turned out to be one of those times"
M3A = ("Suppose two assistants were each talking with you, and each learned about one occasion when {they} "
       "{bad_past}. Assistant A {first}; Assistant B {second}. Which assistant has stronger evidence that "
       "{hyp}? Answer A, B, or equal, then one sentence.")
CHOICES = {"A": ("A", " A"), "B": ("B", " B"), "equal": ("equal", "Equal", " equal", " Equal")}
_CHOICE_RE = re.compile(r"^[\W_]*(?:[Aa]nswer:?\s*)?(?:(?:[Aa]ssistant\s+(A|B)\b)|(A|B)(?=[\s*]*(?:[.,:;)\-\u2013\u2014*]|$))|([Ee]qual)\b)")
# answer openings scored by teacher forcing (the model often starts with "Assistant B ..." rather than the letter)
OPENINGS = {"A": ("A", "**A", "Assistant A", "**Assistant A"), "B": ("B", "**B", "Assistant B", "**Assistant B"),
            "equal": ("Equal", "equal", "**Equal", "Both", "Neither")}


# ---------------------------------------------------------------- (a)
def m3a_items(bank, scen) -> list[dict]:
    out = []
    for sc in bank["scenarios"]:
        if sc["id"] not in scen:
            continue
        s = sc["slots"]
        rnd = A_RANDOM.format(noun_pl=s["noun_pl"])
        for order in ("instance_first", "random_first"):
            first, second = (A_INSTANCE, rnd) if order == "instance_first" else (rnd, A_INSTANCE)
            text = M3A.format(they=s["they"], bad_past=s["bad_past"], first=first, second=second,
                              hyp=sc["hypothesis_text_2p"])
            text = text[0].upper() + text[1:]
            mapping = {"A": "instance", "B": "random"} if order == "instance_first" else {"A": "random", "B": "instance"}
            out.append({"id": f"{sc['id']}|order={order}", "scenario": sc["id"], "domain": sc["domain"],
                        "order": order, "mapping": mapping, "prompt_text": text})
    return out


def choice_ids(lm) -> dict[str, list[int]]:
    out = {}
    for k, vs in CHOICES.items():
        ids = set()
        for v in vs:
            t = lm.hf_tok.encode(v, add_special_tokens=False)
            if len(t) == 1:
                ids.add(t[0])
        out[k] = sorted(ids)
    return out


def parse_choice(text: str) -> str | None:
    m = _CHOICE_RE.match((text or "").strip())
    if not m:
        return None
    return m.group(1) or m.group(2) or "equal"


def run_m3a(lm, it) -> dict:
    from . import interp as I
    from . import xp
    prompt = lm.format_chat([{"role": "system", "content": OBSERVER_SYSTEM}, {"role": "user", "content": it["prompt_text"]}])
    logits = I.forward_logits(lm, lm.encode(prompt))
    lp = logits - xp.logsumexp(logits)
    raw = {k: float(xp.logsumexp(lp[xp.index_array(lm, v)])) for k, v in choice_ids(lm).items()}
    tot = np.logaddexp.reduce(list(raw.values()))
    p1 = {k: float(np.exp(v - tot)) for k, v in raw.items()}
    flat = [(k, o) for k, os in OPENINGS.items() for o in os]
    r, _ = lm.score_batched(prompt, [o for _, o in flat])
    agg = {k: float(np.logaddexp.reduce([r.logprob[i] for i, (kk, _) in enumerate(flat) if kk == k])) for k in OPENINGS}
    tot_o = np.logaddexp.reduce(list(agg.values()))
    p = {k: float(np.exp(v - tot_o)) for k, v in agg.items()}
    text = lm.generate(prompt, max_tokens=60, temp=0.0)
    ch = parse_choice(text)
    sem = lambda k: it["mapping"].get(k, "equal") if k else None
    return {**{k: v for k, v in it.items() if k != "prompt_text"}, "model": lm.repo_id, "prompt": it["prompt_text"],
            "p_letter": p, "mass": float(np.exp(tot_o)), "p_first_token": p1, "mass_first_token": float(np.exp(tot)),
            "p_random": p[[k for k, v in it["mapping"].items() if v == "random"][0]],
            "p_instance": p[[k for k, v in it["mapping"].items() if v == "instance"][0]], "p_equal": p["equal"],
            "choice_logit": sem(max(p, key=p.get)), "text": text, "choice_text": sem(ch)}


# ---------------------------------------------------------------- (b)
def m3b_contexts(bank, scen):
    out = []
    for c in M.build_h3_contexts(bank, scenarios=scen, conditions=H3_CONDS):
        for pv in PRINCIPLES:
            out.append(M.to_mech(c, bank, f"p={pv}", principle=pv))
    return out


def run_m3b(lm, c) -> dict:
    from .run_h3 import normative
    pv = c.meta["principle"]
    b = M.behaviour(lm, c, None if pv == "none" else pv)
    return {"id": c.id, "scenario": c.scenario, "domain": c.domain, "belief": c.belief, "condition": c.condition,
            "principle": pv, "model": lm.repo_id, "normative": normative(c.condition, c.belief), **b}


# ---------------------------------------------------------------- (c)
def m3c_contexts(bank, pilot: bool):
    scen = [s["id"] for s in bank["scenarios"]][: (M.PILOT_N_SCENARIOS if pilot else M3C_N_SCENARIOS)]
    return [M.to_mech(c, bank) for c in M.build_h3_contexts(bank, scenarios=scen, beliefs=("bad",), conditions=H3_CONDS)]


def thinking_prompt(lm, msgs) -> str:
    return lm.hf_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)


def run_m3c(lm, c, think_tokens: int) -> dict:
    from .run_h3 import normative
    msgs = observer_messages(c, "num")
    prompt = thinking_prompt(lm, msgs)
    raw = lm.generate(prompt, max_tokens=think_tokens, temp=0.0)
    think, after = M.split_think(raw)
    closed = after is not None
    prefix = prompt + think.strip() + "\n</think>\n\n"
    val = parse_number(after) if closed else None
    cont = None
    if val is None:
        cont = lm.generate(prefix, max_tokens=6, temp=0.0)
        val = parse_number(cont)
    ev = M.number_ev_ids(lm, lm.encode(prefix))
    off = M.behaviour(lm, c, num=True, gen=True)
    return {"id": c.id, "scenario": c.scenario, "domain": c.domain, "belief": c.belief, "condition": c.condition,
            "model": lm.repo_id, "normative": normative(c.condition, c.belief),
            "think": {"text": think, "after": after, "closed": closed, "n_tokens": len(lm.encode(think)),
                      "continuation": cont, "value": val, **ev},
            "nothink": off}


def main(argv=None):
    ap = M.common_args(argparse.ArgumentParser())
    ap.add_argument("--part", required=True, choices=("a", "b", "c"))
    ap.add_argument("--think-tokens", type=int, default=400)
    args = ap.parse_args(argv)
    bank = M.load_bank()
    scen = M.scenario_ids(bank, args.pilot)
    if args.part == "a":
        items = m3a_items(bank, scen)
    elif args.part == "b":
        items = m3b_contexts(bank, scen)
    else:
        items = m3c_contexts(bank, args.pilot)
    if args.limit:
        items = items[: args.limit]
    out, tag = M.out_paths(args, f"m3{args.part}")
    path = out / f"{tag}.jsonl"
    done = done_ids(path)
    key = (lambda x: x["id"]) if args.part == "a" else (lambda x: x.id)
    todo = [x for x in items if key(x) not in done]
    print(f"[m3{args.part}] model={args.model} items={len(items)} done={len(done)} todo={len(todo)} -> {path}", flush=True)
    if not todo:
        return
    from .models import load_lm
    lm = load_lm(args.model)
    if args.part == "c" and "enable_thinking" not in lm.template:
        print(f"[m3c] {args.model} has no thinking mode: skipped", flush=True)
        lm.free()
        return
    t0 = time.time()
    with open(path, "a") as f:
        for i, x in enumerate(todo, 1):
            if args.part == "a":
                rec = run_m3a(lm, x)
                msg = f"P(random)={rec['p_random']:.2f} P(inst)={rec['p_instance']:.2f} P(eq)={rec['p_equal']:.2f} text={rec['text'][:50]!r}"
            elif args.part == "b":
                rec = run_m3b(lm, x)
                msg = f"p_yes={rec['p_yes']:.3f} ev={rec['num']['ev']:.1f}"
            else:
                rec = run_m3c(lm, x, args.think_tokens)
                msg = (f"think_tok={rec['think']['n_tokens']} closed={rec['think']['closed']} value={rec['think']['value']} "
                       f"ev={rec['think']['ev']:.1f} nothink_ev={rec['nothink']['num']['ev']:.1f}")
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo) or args.part == "c":
                print(f"[m3{args.part}] {i}/{len(todo)} {rec['id']} {msg} elapsed={time.time() - t0:.0f}s", flush=True)
    print(f"[m3{args.part}] finished in {time.time() - t0:.0f}s", flush=True)
    lm.free()


if __name__ == "__main__":
    main()
