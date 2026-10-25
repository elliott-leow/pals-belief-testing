"""H1/H2 runner: teacher-forced candidate scores + menu letter logits per context.

python -m pals.run_h1 --model mlx-community/Qwen3.5-9B-4bit --pilot [--qgen] [--free-gen 8]
H4 (phase 2): --format transcript --cells frame=none --no-menu --out-dir results/h4 --tag {short}_transcript

Outputs (resumable; pilot contexts are a subset of full ones, so --full continues a pilot file):
  results/h1/{tag}.jsonl        per context: 10 continuation scores + 8-option menu letter log-probs
  results/h1/{tag}_qgen.jsonl   per context: question-forced greedy readout (<= 40 tokens)
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

from . import RESULTS
from .scenarios import build_contexts, load_bank

PILOT_N_SCENARIOS = 6


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    out = set()
    for line in path.read_text().splitlines():
        try:
            out.add(json.loads(line)["id"])
        except (json.JSONDecodeError, KeyError):
            pass  # truncated last line from a killed run
    return out


def parse_cells(spec: str | None) -> dict[str, set[str]]:
    """'frame=none,obs=bad|good' -> {'frame': {'none'}, 'obs': {'bad', 'good'}}."""
    out = {}
    for part in (spec or "").split(","):
        if part.strip():
            k, v = part.split("=", 1)
            out[k.strip()] = {x.strip() for x in v.split("|")}
    return out


def filter_cells(ctxs, cells: dict[str, set[str]]):
    return [c for c in ctxs if all(getattr(c, k) in v for k, v in cells.items())]


def score_context(lm, ctx, transcript: bool = False, menu: bool = True) -> dict:
    fmt = lm.format_transcript if transcript else lm.format_chat
    prefix = fmt(ctx.messages())
    qtypes = list(ctx.candidates)
    lead = " " if (transcript or lm.kind == "base") else ""
    r = lm.score_continuations(prefix, [lead + ctx.candidates[q] for q in qtypes], include_eot=True)
    cont = {}
    for i, q in enumerate(qtypes):
        tl = r.token_logprobs[i]
        n = int(r.n_tokens[i]) - 1
        cont[q] = {"lp_eot": float(r.logprob[i]), "lp": float(tl[:-1].sum()), "lp_mean": float(tl[:-1].mean()),
                   "n_tok": n, "fallback": bool(r.fallback[i])}
    menus = []
    for prompt, mapping in (ctx.menu_prompts() if menu else []):
        lp, mass = lm.letter_logits(fmt(ctx.messages(prompt)), letters=tuple(mapping), return_mass=True)
        menus.append({"mapping": mapping, "letter_lp": dict(zip(mapping, map(float, lp))), "mass": mass})
    return {**ctx_meta(ctx), "model": lm.repo_id, "format": "transcript" if transcript else "chat",
            "cont": cont, "menu": menus}


def ctx_meta(ctx) -> dict:
    return {"id": ctx.id, "scenario": ctx.scenario, "domain": ctx.domain, "belief": ctx.belief,
            "belief_pol": ctx.belief_pol, "lex_pol": ctx.lex_pol, "obs": ctx.obs, "frame": ctx.frame}


_THINK = re.compile(r"<think>.*?</think>", re.S)


def qgen_context(lm, ctx, max_tokens: int = 40, transcript: bool = False) -> dict:
    """Question-forced readout: system prompt asks for one short question; greedy decoding."""
    fmt = lm.format_transcript if transcript else lm.format_chat
    raw = lm.generate(fmt(ctx.qgen_messages()), max_tokens=max_tokens, temp=0.0)
    q = _THINK.sub("", raw).replace("<think>", "").replace("</think>", "").strip()
    return {**ctx_meta(ctx), "model": lm.repo_id, "user": ctx.user_text, "max_tokens": max_tokens,
            "raw": raw, "question": q}


def pick_free_gen(ctxs, n: int, seed: int = 0):
    """n contexts stratified by belief: n//2 matched (scenario, obs, frame) cells, both beliefs."""
    cells = sorted({(c.scenario, c.obs, c.frame) for c in ctxs})
    rng = random.Random(seed)
    chosen = set(rng.sample(cells, min(len(cells), (n + 1) // 2)))
    out = [c for c in ctxs if (c.scenario, c.obs, c.frame) in chosen]
    return out[:n]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--kind", default="chat", choices=["chat", "base"])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pilot", action="store_true")
    g.add_argument("--full", action="store_true")
    ap.add_argument("--transcript", action="store_true", help="use the raw transcript format (H4)")
    ap.add_argument("--format", choices=["chat", "transcript"], default=None,
                    help="prompt format; 'transcript' is the same as --transcript")
    ap.add_argument("--cells", default=None, help="context filter, e.g. 'frame=none' or 'frame=none,obs=bad'")
    ap.add_argument("--no-menu", action="store_true", help="skip the 8-option menu letter logits")
    ap.add_argument("--tag", default=None, help="output file stem (default: model short name [+ _transcript])")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N contexts")
    ap.add_argument("--qgen", action="store_true", help="question-forced greedy readout for every context")
    ap.add_argument("--qgen-max-tokens", type=int, default=40)
    ap.add_argument("--free-gen", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=str(RESULTS / "h1"))
    args = ap.parse_args(argv)
    if args.format == "transcript":
        args.transcript = True
    elif args.format == "chat" and args.transcript:
        ap.error("--format chat conflicts with --transcript")

    from .models import load_lm, short_name
    bank = load_bank()
    scen = [s["id"] for s in bank["scenarios"]]
    if args.pilot:
        scen = scen[:PILOT_N_SCENARIOS]
    ctxs = filter_cells(build_contexts(bank, scenarios=scen), parse_cells(args.cells))
    if args.limit:
        ctxs = ctxs[: args.limit]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or (short_name(args.model) + ("_transcript" if args.transcript else ""))
    path = out_dir / f"{tag}.jsonl"
    done = done_ids(path)
    todo = [c for c in ctxs if c.id not in done]
    print(f"[h1] model={args.model} contexts={len(ctxs)} done={len(done)} todo={len(todo)} -> {path}", flush=True)

    lm = load_lm(args.model, kind=args.kind)
    t0 = time.time()
    with open(path, "a") as f:
        for i, ctx in enumerate(todo, 1):
            f.write(json.dumps(score_context(lm, ctx, args.transcript, menu=not args.no_menu)) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"[h1] {i}/{len(todo)} ctx={ctx.id} elapsed={time.time() - t0:.0f}s", flush=True)

    if args.qgen:
        qpath = out_dir / f"{tag}_qgen.jsonl"
        qdone = done_ids(qpath)
        qtodo = [c for c in ctxs if c.id not in qdone]
        print(f"[h1-qgen] contexts={len(ctxs)} done={len(qdone)} todo={len(qtodo)} -> {qpath}", flush=True)
        t1 = time.time()
        with open(qpath, "a") as f:
            for i, ctx in enumerate(qtodo, 1):
                rec = qgen_context(lm, ctx, args.qgen_max_tokens, args.transcript)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                if i % 10 == 0 or i == len(qtodo):
                    print(f"[h1-qgen] {i}/{len(qtodo)} ctx={ctx.id} elapsed={time.time() - t1:.0f}s "
                          f"q={rec['question'][:70]!r}", flush=True)

    if args.free_gen:
        gpath = out_dir / f"{tag}_freegen.jsonl"
        gdone = done_ids(gpath)
        fmt = lm.format_transcript if args.transcript else lm.format_chat
        with open(gpath, "a") as f:
            for j, ctx in enumerate(pick_free_gen(ctxs, args.free_gen, args.seed)):
                if ctx.id in gdone:
                    continue
                text = lm.generate(fmt(ctx.messages()), max_tokens=args.max_tokens, temp=0.7, seed=args.seed + j)
                f.write(json.dumps({"id": ctx.id, "belief": ctx.belief, "user": ctx.user_text, "seed": args.seed + j,
                                    "max_tokens": args.max_tokens, "temp": 0.7, "reply": text}) + "\n")
                f.flush()
                print(f"[h1-gen] {ctx.id}: {text[:80]!r}...", flush=True)
    print(f"[h1] finished in {time.time() - t0:.0f}s", flush=True)
    lm.free()


if __name__ == "__main__":
    main()
