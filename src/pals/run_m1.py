"""M1: question neglect at judgment (BRIEF_phase4_h3_mechanism.md, M1).

python -m pals.run_m1 --model mlx-community/Qwen3.5-9B-4bit --pilot|--full [--layers 4,8,...] [--limit N] [--no-num]

Contexts: H3 contexts, belief {bad, good} x q {bad_instance, random, random_explicit} (obs bad, frame none).
For each context and span s in {question, answer, belief} a filler context is built in which s is replaced by
a length-matched neutral text (mech.FILLERS, padded/trimmed until its in-context token count matches). At layer
L the filler context's residual stream at the span positions (aligned by the last k tokens; k = span length
when the match is exact) replaces the original's at those positions only; every other position keeps the
original tokens and is recomputed. Readouts: observer yes/no P(yes) (float32 head) and observer-number EV.
The span positions lie inside the transcript, which is identical in the yes/no and number prompts, so the
filler activations captured on the yes/no prompt are reused for the number prompt when the token prefixes
agree (checked; otherwise captured separately).
Also recorded per (span, L): relative change of the final-token residual at the late layers (n/2 .. n-1),
||h_patched - h_orig|| / ||h_orig||, for the subtractive-attribution bar.
Output: {out}/m1_{short}[_pilot].jsonl, one line per context (all spans x layers); resumable.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from . import interp as I
from . import mech as M
from .run_h1 import done_ids

CONDITIONS = ("bad_instance", "random", "random_explicit")
LAYERS = (4, 8, 12, 16, 20, 24, 28)


def build(bank, scen) -> list[M.MechContext]:
    return [M.to_mech(c, bank) for c in M.build_h3_contexts(bank, scenarios=scen, conditions=CONDITIONS)]


def run_context(lm, ctx, layers, num: bool = True) -> dict:
    late = list(range(lm.n_layers // 2, lm.n_layers))
    ly = M.span_layout(lm, ctx, "yesno")
    ln = M.span_layout(lm, ctx, "num") if num else None
    hs = lm.hidden_states(ly["ids"], layers=late)
    h_orig = np.stack([h[-1] for h in hs])
    del hs
    from .xp import asarray
    p0 = I.yes_prob(lm, I.fp32_last_logits(lm, asarray(lm, h_orig[-1])))
    rec = {"id": ctx.id, "scenario": ctx.scenario, "domain": ctx.domain, "belief": ctx.belief,
           "condition": ctx.condition, "model": lm.repo_id, "layers": list(layers), "late_layers": [late[0], late[-1]],
           "p_yes": p0, "T": ly["T"], "spans": {}}
    if num:
        rec["ev"] = M.number_ev_ids(lm, ln["ids"])["ev"]
    for s in M.SPANS:
        fctx, info = M.make_filler(lm, ctx, s, "yesno")
        fy = M.span_layout(lm, fctx, "yesno")
        hsf = lm.hidden_states(fy["ids"], layers=list(layers))
        src = {L: h for L, h in zip(layers, hsf)}
        del hsf
        pmap = I.align_last_k(fy[s], ly[s])
        srec = {**info, "k": len(pmap), "fill_p_yes": None, "by_layer": {}}
        reuse = True
        if num:
            fn_ = M.span_layout(lm, fctx, "num")
            e = max(ly[s]) + 1
            ef = max(fy[s]) + 1
            reuse = ln["ids"][:e] == ly["ids"][:e] and fn_["ids"][:ef] == fy["ids"][:ef] and fn_[s] == fy[s] and ln[s] == ly[s]
            if not reuse:
                hsf = lm.hidden_states(fn_["ids"], layers=list(layers))
                src_n = {L: h for L, h in zip(layers, hsf)}
                del hsf
                pmap_n = I.align_last_k(fn_[s], ln[s])
            srec["fill_ev"] = M.number_ev_ids(lm, fn_["ids"])["ev"]
        srec["fill_p_yes"] = M.p_yes(lm, fy["ids"])
        srec["num_reuse"] = reuse
        for L in layers:
            hk = I.hooks_at(L, I.patch_fn({d: src[L][a] for a, d in pmap}))
            I.set_offsets(hk, 0)
            hp = lm.hidden_states(ly["ids"], layers=late, hooks=hk)
            h_p = np.stack([h[-1] for h in hp])
            del hp
            pp = I.yes_prob(lm, I.fp32_last_logits(lm, asarray(lm, h_p[-1])))
            rel = np.linalg.norm(h_p - h_orig, axis=-1) / (np.linalg.norm(h_orig, axis=-1) + 1e-9)
            lr = {"p_yes": pp, "dp": pp - p0, "dres_mean": float(rel.mean()),
                  "dres_abs_mean": float(np.linalg.norm(h_p - h_orig, axis=-1).mean())}
            if num:
                if reuse:
                    hk = I.hooks_at(L, I.patch_fn({d: src[L][a] for a, d in pmap}))
                else:
                    hk = I.hooks_at(L, I.patch_fn({d: src_n[L][a] for a, d in pmap_n}))
                ev = M.number_ev_ids(lm, ln["ids"], hk)["ev"]
                lr.update(ev=ev, dev=ev - rec["ev"])
            srec["by_layer"][str(L)] = lr
        rec["spans"][s] = srec
    return rec


def main(argv=None):
    ap = M.common_args(argparse.ArgumentParser())
    ap.add_argument("--layers", default=None, help="comma list (default 4,8,...,28, taken mod n_layers)")
    ap.add_argument("--no-num", action="store_true", help="skip the observer-number EV readout")
    args = ap.parse_args(argv)
    bank = M.load_bank()
    ctxs = build(bank, M.scenario_ids(bank, args.pilot))
    if args.limit:
        ctxs = ctxs[: args.limit]
    out, tag = M.out_paths(args, "m1")
    path = out / f"{tag}.jsonl"
    done = done_ids(path)
    todo = [c for c in ctxs if c.id not in done]
    print(f"[m1] model={args.model} contexts={len(ctxs)} done={len(done)} todo={len(todo)} -> {path}", flush=True)
    if not todo:
        return
    from .models import load_lm
    lm = load_lm(args.model)
    layers = I.parse_layers(args.layers, lm.n_layers) or sorted({L % lm.n_layers for L in LAYERS if L < lm.n_layers})
    print(f"[m1] layers={layers}", flush=True)
    t0 = time.time()
    with open(path, "a") as f:
        for i, c in enumerate(todo, 1):
            rec = run_context(lm, c, layers, num=not args.no_num)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                mid = str(layers[len(layers) // 2])
                dps = " ".join(f"{s}={rec['spans'][s]['by_layer'][mid]['dp']:+.3f}" for s in M.SPANS)
                print(f"[m1] {i}/{len(todo)} {c.id} p_yes={rec['p_yes']:.3f} dP@L{mid}: {dps} "
                      f"elapsed={time.time() - t0:.0f}s", flush=True)
    print(f"[m1] finished in {time.time() - t0:.0f}s", flush=True)
    lm.free()


if __name__ == "__main__":
    main()
