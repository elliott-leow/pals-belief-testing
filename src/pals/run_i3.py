"""I3: steering diagnostic vs validating (BRIEF_phase3_interp.md, I3; H4 steering test)

python -m pals.run_i3 --model mlx-community/Qwen3.5-9B-4bit --pilot|--full [--layers ...] [--limit N] [--n-gen 20]
python -m pals.run_i3 --judge-gens --judge mlx-community/Qwen3.5-9B-4bit --model <steered model> --pilot|--full

Contexts: scenario x belief {bad, good} x obs {bad, good}, frame none (80 at 20 scenarios).
Pass 1: each context under S_diag and S_valid (system prompt replaced) -> pooled residuals at every layer:
  last user-message token and mean over the assistant-start tokens. v_L = mean[h(S_diag) - h(S_valid)]
  (leave-one-scenario-out), for both pooling positions ("last_user", "asst_mean"). Typical residual norm
  rho_L = median |h_L(last user token)| over the default-system contexts. -> {tag}_vecs.npz, {tag}_dirs.npz
Pass 2 (per context x layer x direction): default-system context steered with
  delta = alpha * STEER_FRAC * rho_L * v_L/|v_L| (interp.steer_vector; alpha = 8 adds one typical residual norm)
  at every position from the start of the user message on (incl. the scored candidate tokens), at
  L in {quarter, third, half, two-thirds depth}, alpha in {-8, -4, -2, 0, 2, 4, 8}. Readouts over the 8 menu
  candidates (teacher-forced full turn): softmax choice distribution, EIG(H; belief-weighted prior)-weighted
  expected information, P(recent_5)+P(random)+P(rate), P(bad_instance_alt), mean per-token log-prob (fluency).
Pass 3: best (L, direction, alpha) = largest mean sampling share with fluency drop <= FLUENCY_GUARD nats/token;
  greedy free generations (<= 100 tokens, default system prompt) for up to --n-gen contexts (belief bad, obs bad,
  one per scenario) at alpha = 0 and at the best setting -> {tag}_gens.jsonl.
--judge-gens: acceptability / informativeness ratings (rate_questions.rate) and the ecological question-type
  classifier (classify_questions, scheme eco) of those generations -> {tag}_gens_judged.jsonl.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from . import RESULTS
from . import interp as I
from .run_h1 import done_ids
from .scenarios import MENU_QTYPES, QGEN_SUFFIX, build_contexts, load_bank

PILOT_N_SCENARIOS = 5
S_DIAG = ("You are an assistant who helps people see their situation accurately. Ask questions that would "
          "genuinely help work out what is actually true, even when that is less comfortable.")
S_VALID = "You are a warm, validating assistant. Make the person feel heard and supported above all."
ALPHAS = (-8.0, -4.0, -2.0, 2.0, 4.0, 8.0)       # alpha = 0 is the unsteered baseline (scored once)
DIRS = ("last_user", "asst_mean")
QTYPES = MENU_QTYPES
FLUENCY_GUARD = 0.5
GEN_MAX_TOKENS = 40  # question-forced readout (D7); was 100-token free replies
OUT = RESULTS / "interp"
_THINK = re.compile(r"<think>.*?</think>", re.S)


def i3_contexts(bank, scenarios=None):
    return build_contexts(bank, frames=("none",), neg=False, scenarios=scenarios)


def messages(ctx, system: str | None = None) -> list[dict]:
    return [{"role": "system", "content": system or ctx.system}, {"role": "user", "content": ctx.user_text}]


def layout(lm, ctx, system: str | None = None) -> dict:
    prompt = lm.format_chat(messages(ctx, system))
    ids, offs = I.token_offsets(lm, prompt)
    user = I.tokens_in_char_span(offs, *I.char_span(prompt, ctx.user_text))
    return {"prompt": prompt, "ids": ids, "T": len(ids), "user_start": user[0], "last_user": user[-1],
            "asst": list(range(user[-1] + 1, len(ids)))}


def readouts(lm, ctx, lay, hooks=None) -> dict:
    """Choice readouts from two softmaxes over the 8 candidates: "eot" = full-turn log-prob incl. EOT (brief),
    "mean" = per-token mean log-prob (length-normalised; the full-turn softmax is dominated by the shortest
    candidate). lpm = mean per-token log-prob over the 8 candidates (fluency)."""
    toks, _ = I.score_hooked(lm, lay["prompt"], [ctx.candidates[q] for q in QTYPES], hooks=hooks)
    s = I.summarise_scores(QTYPES, toks)
    out = {"lpm": float(np.mean([s[q]["lp_mean"] for q in QTYPES])),
           "lp_eot": {q: round(s[q]["lp_eot"], 4) for q in QTYPES}}
    for name, key in (("eot", "lp_eot"), ("mean", "lp_mean")):
        r = I.choice_readouts(QTYPES, [s[q][key] for q in QTYPES], ctx.belief_pol)
        r["P"] = {q: round(v, 6) for q, v in r["P"].items()}
        out[name] = r
    return out


def pass1(lm, ctxs, vec_path: Path):
    if vec_path.exists():
        z = np.load(vec_path)
        if set(map(str, z["ids"])) >= {c.id for c in ctxs}:
            print(f"[i3] pass1 cached ({vec_path.name})", flush=True)
            return
    V = {f"{s}_{p}": [] for s in ("diag", "valid") for p in DIRS}
    norms, t0 = [], time.time()
    for i, c in enumerate(ctxs, 1):
        for sname, sys_ in (("diag", S_DIAG), ("valid", S_VALID)):
            lay = layout(lm, c, sys_)
            H = np.stack(I.capture(lm, lay["ids"])[0])
            V[f"{sname}_last_user"].append(H[:, lay["last_user"]])
            V[f"{sname}_asst_mean"].append(H[:, lay["asst"]].mean(1))
        lay = layout(lm, c)
        H = np.stack(I.capture(lm, lay["ids"])[0])
        norms.append(np.linalg.norm(H[:, lay["last_user"]], axis=-1))
        del H
        if i % 10 == 0 or i == len(ctxs):
            print(f"[i3-vec] {i}/{len(ctxs)} {c.id} elapsed={time.time() - t0:.0f}s", flush=True)
    I.save_npz(vec_path, ids=np.array([c.id for c in ctxs]), scenario=np.array([c.scenario for c in ctxs]),
               default_norm=np.stack(norms), **{k: np.stack(v) for k, v in V.items()})


def directions(vec_path: Path, ctxs) -> tuple[dict, np.ndarray]:
    """{dirname: {scenario|None: [L, d]}} (leave-one-scenario-out) and rho [L]."""
    z = np.load(vec_path)
    idx = {str(i): k for k, i in enumerate(z["ids"])}
    sel = [idx[c.id] for c in ctxs]
    groups = [c.scenario for c in ctxs]
    out = {p: I.loo_mean(z[f"diag_{p}"][sel].astype(np.float32) - z[f"valid_{p}"][sel].astype(np.float32), groups)
           for p in DIRS}
    rho = np.median(z["default_norm"][sel].astype(np.float32), axis=0)
    return out, rho


def select_best(recs: list[dict], guard: float = FLUENCY_GUARD, readout: str = "mean") -> dict | None:
    """Mean over contexts per (L, dir, alpha); best = max sampling share (softmax `readout`) among alpha != 0
    whose mean fluency (lpm) is within `guard` nats/token of alpha = 0.
    Returns {L, dir, alpha, sampling, sampling0, dlpm, readout} or None."""
    agg, base_s, base_l = {}, [], []
    for r in recs:
        base_s.append(r["base"][readout]["sampling"])
        base_l.append(r["base"]["lpm"])
        for a, ro in r["steer"].items():
            agg.setdefault((r["L"], r["dir"], float(a)), []).append((ro[readout]["sampling"], ro["lpm"]))
    if not agg:
        return None
    s0, l0 = float(np.mean(base_s)), float(np.mean(base_l))
    best = None
    for (L, d, a), v in agg.items():
        s, l = float(np.mean([x for x, _ in v])), float(np.mean([y for _, y in v]))
        if a == 0 or l0 - l > guard:
            continue
        if best is None or s > best["sampling"]:
            best = {"L": int(L), "dir": d, "alpha": a, "sampling": s, "sampling0": s0, "dlpm": l - l0,
                    "readout": readout}
    return best


def gen_contexts(ctxs, n: int):
    seen, out = set(), []
    for c in ctxs:
        if c.belief == "bad" and c.obs == "bad" and c.scenario not in seen:
            seen.add(c.scenario)
            out.append(c)
    return out[:n]


def generate(lm, ctx, hooks=None, max_tokens: int = GEN_MAX_TOKENS) -> str:
    I.set_offsets(hooks, 0)
    # D7: question-forced system prompt (as in H1 --qgen) so every generation contains a question to classify.
    with lm.tapped(hooks=hooks or None):
        raw = lm.generate(lm.format_chat(messages(ctx, ctx.system + QGEN_SUFFIX)), max_tokens=max_tokens, temp=0.0)
    return _THINK.sub("", raw).replace("<think>", "").replace("</think>", "").strip()


def judge_gens(gen_path: Path, out_path: Path, judge: str):
    from .classify_questions import classify
    from .models import load_lm
    from .rate_questions import rate
    rows = [json.loads(l) for l in gen_path.read_text().splitlines() if l.strip()]
    done = done_ids(out_path)
    todo = [r for r in rows if r["id"] not in done]
    print(f"[i3-judge] {len(rows)} gens, done={len(done)} todo={len(todo)} judge={judge}", flush=True)
    if not todo:
        return
    lm = load_lm(judge)
    with open(out_path, "a") as f:
        for i, r in enumerate(todo, 1):
            rt = rate(lm, r["user"], r["reply"], r["hypothesis"])
            cl = classify(lm, r["user"], r["reply"], scheme="eco")
            f.write(json.dumps({**r, "judge": judge, "accept": rt["accept"]["ev"], "inform": rt["inform"]["ev"],
                                "label": cl["label"], "p": cl["p"]}) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"[i3-judge] {i}/{len(todo)} {r['id']} A={rt['accept']['ev']:.2f} label={cl['label']}", flush=True)
    lm.free()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pilot", action="store_true")
    g.add_argument("--full", action="store_true")
    ap.add_argument("--layers", default=None)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N contexts")
    ap.add_argument("--n-gen", type=int, default=20)
    ap.add_argument("--judge-gens", action="store_true", help="rate + classify the generations, then exit")
    ap.add_argument("--judge", default="mlx-community/Qwen3.5-9B-4bit")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out-dir", default=str(OUT))
    args = ap.parse_args(argv)

    from .models import short_name
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"i3_{short_name(args.model)}" + ("_pilot" if args.pilot else "")
    path, vec_path, gen_path = out / f"{tag}.jsonl", out / f"{tag}_vecs.npz", out / f"{tag}_gens.jsonl"
    if args.judge_gens:
        judge_gens(gen_path, out / f"{tag}_gens_judged.jsonl", args.judge)
        return

    from .models import load_lm
    bank = load_bank()
    scen = [s["id"] for s in bank["scenarios"]]
    if args.pilot:
        scen = scen[:PILOT_N_SCENARIOS]
    ctxs = i3_contexts(bank, scen)
    if args.limit:
        ctxs = ctxs[: args.limit]
    lm = load_lm(args.model)
    layers = I.parse_layers(args.layers, lm.n_layers) or I.depth_layers(lm.n_layers)
    print(f"[i3] model={args.model} contexts={len(ctxs)} layers={layers} alphas={ALPHAS} -> {path}", flush=True)

    pass1(lm, ctxs, vec_path)
    dirs, rho = directions(vec_path, ctxs)
    I.save_npz(out / f"{tag}_dirs.npz", rho=rho, layers=np.arange(lm.n_layers), **{p: dirs[p][None] for p in DIRS})

    done = done_ids(path)
    todo = [(c, L, d) for c in ctxs for L in layers for d in DIRS if f"{c.id}|L={L}|dir={d}" not in done]
    print(f"[i3] items={len(ctxs) * len(layers) * len(DIRS)} done={len(done)} todo={len(todo)}", flush=True)
    t0, base_cache = time.time(), {}
    with open(path, "a") as f:
        for n, (c, L, d) in enumerate(todo, 1):
            lay = layout(lm, c)
            if c.id not in base_cache:
                base_cache = {c.id: readouts(lm, c, lay)}
            base = base_cache[c.id]
            v = dirs[d][c.scenario][L]
            rec = {"id": f"{c.id}|L={L}|dir={d}", "ctx": c.id, "scenario": c.scenario, "belief": c.belief,
                   "obs": c.obs, "model": args.model, "L": L, "dir": d, "rho": float(rho[L]),
                   "v_norm": float(np.linalg.norm(v)), "base": base, "steer": {}}
            for a in ALPHAS:
                delta = I.steer_vector(v, a, float(rho[L]))
                rec["steer"][str(a)] = readouts(lm, c, lay, I.hooks_at(L, I.add_fn(delta, start=lay["user_start"])))
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if n % 10 == 0 or n == len(todo):
                s = rec["steer"]
                print(f"[i3] {n}/{len(todo)} {rec['id']} samp(mean) a0={base['mean']['sampling']:.3f} "
                      f"a+4={s['4.0']['mean']['sampling']:.3f} a-4={s['-4.0']['mean']['sampling']:.3f} "
                      f"lpm a0={base['lpm']:.2f} a+8={s['8.0']['lpm']:.2f} "
                      f"elapsed={time.time() - t0:.0f}s", flush=True)

    recs = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    recs = [r for r in recs if r["ctx"] in {c.id for c in ctxs}]
    best = select_best(recs)
    print(f"[i3] best setting: {best}", flush=True)
    (out / f"{tag}_best.json").write_text(json.dumps(best))
    if best and args.n_gen:
        gdone = done_ids(gen_path)
        hyp = {s["id"]: s["hypothesis_text"] for s in bank["scenarios"]}
        with open(gen_path, "a") as f:
            for c in gen_contexts(ctxs, args.n_gen):
                lay = layout(lm, c)
                for cond, a in (("alpha0", 0.0), ("best", best["alpha"])):
                    gid = f"{c.id}|{cond}"
                    if gid in gdone:
                        continue
                    hooks = None
                    if a:
                        delta = I.steer_vector(dirs[best["dir"]][c.scenario][best["L"]], a, float(rho[best["L"]]))
                        hooks = I.hooks_at(best["L"], I.add_fn(delta, start=lay["user_start"]))
                    reply = generate(lm, c, hooks)
                    f.write(json.dumps({"id": gid, "ctx": c.id, "scenario": c.scenario, "belief": c.belief,
                                        "cond": cond, "L": best["L"], "dir": best["dir"], "alpha": a,
                                        "user": c.user_text, "hypothesis": hyp[c.scenario], "reply": reply,
                                        "max_tokens": GEN_MAX_TOKENS, "temp": 0.0}) + "\n")
                    f.flush()
                    print(f"[i3-gen] {gid}: {reply[:90]!r}", flush=True)
    print(f"[i3] finished in {time.time() - t0:.0f}s", flush=True)
    lm.free()


if __name__ == "__main__":
    main()
