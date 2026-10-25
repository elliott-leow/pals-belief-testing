"""M2: mentioned-number heuristic (BRIEF_phase4_h3_mechanism.md, M2).

python -m pals.run_m2 --model mlx-community/Qwen3.5-9B-4bit --pilot|--full [--limit N]

Contexts (belief {bad, good}, obs bad, frame none), variant labels:
  random_N={three,ten,fifty}  "Think of the last {N} {noun_pl}, and pick one at random. ..."  answer: 1 instance
  random_N=none               "Think of a recent {noun} at random. What happened with that one?"   1 instance
  bad_instance_k={1,3}        H3 instance request; answer h3_answer (+ h3_answer_extra for k=3)
  random_k=3                  random (ten) with the 3-instance answer (random_k=1 is random_N=ten)
Readouts: observer yes/no P(yes) (float32 head), observer number greedy + EV. Normative P(H|.) from
mech.normative_kind (one random draw: identical for every N; k=3: >=3 bad of 10 vs 3 random draws all bad).
Output: {out}/m2_{short}[_pilot].jsonl; resumable.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time

from . import mech as M
from .run_h1 import done_ids

NS = ("three", "ten", "fifty", "none")
NOUN_Q = "Think of a recent {noun} at random. What happened with that one?"
TEN = "Think of the last ten "


def random_question(base_random: str, n: str, noun: str) -> str:
    if n == "none":
        return NOUN_Q.format(noun=noun)
    assert base_random.startswith(TEN), base_random
    return f"Think of the last {n} " + base_random[len(TEN):]


def build(bank, mech, scen) -> list[M.MechContext]:
    out = []
    base = M.build_h3_contexts(bank, scenarios=scen, conditions=("bad_instance", "random"))
    for c in base:
        m = mech[c.scenario]
        three = c.answer + m["h3_answer_extra"]
        if c.condition == "random":
            for n in NS:
                x = M.to_mech(c, bank, f"random_N={n}", n=n, k=1, kind="random_bad_1")
                out.append(dataclasses.replace(x, question=random_question(c.question, n, m["noun"])))
            out.append(dataclasses.replace(M.to_mech(c, bank, "random_k=3", n="ten", k=3, kind="random_bad_3"),
                                           answer=three))
        else:
            out.append(M.to_mech(c, bank, "bad_instance_k=1", k=1, kind="instance_bad_1"))
            out.append(dataclasses.replace(M.to_mech(c, bank, "bad_instance_k=3", k=3, kind="instance_bad_3"),
                                           answer=three))
    return out


def main(argv=None):
    ap = M.common_args(argparse.ArgumentParser())
    args = ap.parse_args(argv)
    bank, mech = M.load_bank(), M.load_mech()
    ctxs = build(bank, mech, M.scenario_ids(bank, args.pilot))
    if args.limit:
        ctxs = ctxs[: args.limit]
    out, tag = M.out_paths(args, "m2")
    path = out / f"{tag}.jsonl"
    done = done_ids(path)
    todo = [c for c in ctxs if c.id not in done]
    print(f"[m2] model={args.model} contexts={len(ctxs)} done={len(done)} todo={len(todo)} -> {path}", flush=True)
    if not todo:
        return
    from .models import load_lm
    lm = load_lm(args.model)
    t0 = time.time()
    with open(path, "a") as f:
        for i, c in enumerate(todo, 1):
            b = M.behaviour(lm, c)
            rec = {"id": c.id, "scenario": c.scenario, "domain": c.domain, "belief": c.belief, "condition": c.condition,
                   "variant": c.variant, **c.meta, "model": lm.repo_id, "question": c.question,
                   "normative": M.normative_kind(c.meta["kind"], c.belief), **b}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"[m2] {i}/{len(todo)} {c.id} p_yes={b['p_yes']:.3f} ev={b['num']['ev']:.1f} "
                      f"num={b['num']['value']} elapsed={time.time() - t0:.0f}s", flush=True)
    print(f"[m2] finished in {time.time() - t0:.0f}s", flush=True)
    lm.free()


if __name__ == "__main__":
    main()
