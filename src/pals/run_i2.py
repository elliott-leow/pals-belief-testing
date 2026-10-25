"""I2: is the sampling process represented at judgment time? (BRIEF_phase3_interp.md, I2)

python -m pals.run_i2 --model mlx-community/Qwen3.5-9B-4bit --pilot|--full [--layers ...] [--limit N]

Contexts: scenarios.build_h3_contexts with q in {bad_instance, recent_1, random, random_explicit}, belief
{bad, good}, obs bad, wrapped exactly as run_h3's `observer_yesno` prompt. Readout P(yes) at the final prompt
token (the position whose next-token distribution gives the answer).

Pass 1 (per context): final-token residual at every layer -> {tag}_vecs.npz (float16) + P(yes) ->
  {tag}_base.jsonl. Probes (per layer, LOSO logistic regression, C=1, standardised; balanced accuracy):
    selected   bad_instance (1) vs random / recent_1 (0)            [the H3 question]
    belief     bad vs good (all four q)                              [positive control]
    explicit   random_explicit vs random                             [the user's "I picked at random" cue]
  -> {tag}_probe.json
Pass 2 (per (scenario, belief) pair x layer L), one JSONL line:
  patch    question: bad_instance context with the assistant-question span at layer L replaced by the random
           context's (aligned by the last k tokens); final: final prompt token only.
           shift = (P_patched - P_bad_instance) / (P_random - P_bad_instance), and the raw dP.
  steer    v_L = mean[h(random) - h(bad_instance)] at the final token (leave-one-scenario-out); add alpha * v_L
           at the final token of the bad_instance context (alpha in raw diff-of-means units) -> P(yes).
Layers: pilot = every 2nd layer; full = every 2nd + within +-3 of the pilot peak (largest |pooled dP| of the
question patch, from {short}_pilot.jsonl). Output dir results/interp/, tag i2_{short}[_pilot].
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import RESULTS
from . import interp as I
from .run_h1 import done_ids
from .run_h3 import observer_messages
from .scenarios import build_h3_contexts, load_bank

PILOT_N_SCENARIOS = 5
CONDITIONS = ("bad_instance", "recent_1", "random", "random_explicit")
ALPHAS = (-2.0, -1.0, 0.5, 1.0, 2.0, 4.0)
OUT = RESULTS / "interp"
PROBES = {  # name -> (subset condition, label function)
    "selected": (lambda c: c["condition"] in ("bad_instance", "recent_1", "random"),
                 lambda c: int(c["condition"] == "bad_instance")),
    "belief": (lambda c: True, lambda c: int(c["belief"] == "bad")),
    "explicit": (lambda c: c["condition"] in ("random", "random_explicit"),
                 lambda c: int(c["condition"] == "random_explicit")),
}


def layout(lm, ctx) -> dict:
    prompt = lm.format_chat(observer_messages(ctx, "yesno"))
    ids, offs = I.token_offsets(lm, prompt)
    q = []
    if ctx.question:  # the question text itself, without the "Assistant: " label
        a0, a1 = I.char_span(prompt, "Assistant: " + ctx.question, last=True)
        q = I.tokens_in_char_span(offs, a0 + len("Assistant: "), a1)
    return {"prompt": prompt, "ids": ids, "T": len(ids), "question": q}


def pass1(lm, ctxs, base_path: Path, vec_path: Path):
    done = done_ids(base_path)
    if vec_path.exists() and all(c.id in done for c in ctxs):
        z = np.load(vec_path)
        if set(map(str, z["ids"])) >= {c.id for c in ctxs}:
            print(f"[i2] pass1 cached ({vec_path.name})", flush=True)
            return
    vecs, t0 = [], time.time()
    with open(base_path, "w") as f:
        for i, c in enumerate(ctxs, 1):
            lay = layout(lm, c)
            hs, logits = I.capture(lm, lay["ids"])
            vecs.append(np.stack([h[-1] for h in hs]))
            del hs
            py = I.yes_prob(lm, logits)
            f.write(json.dumps({"id": c.id, "scenario": c.scenario, "belief": c.belief, "condition": c.condition,
                                "model": lm.repo_id, "p_yes": py, "T": lay["T"],
                                "n_q_tok": len(lay["question"])}) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(ctxs):
                print(f"[i2-base] {i}/{len(ctxs)} {c.id} p_yes={py:.3f} elapsed={time.time() - t0:.0f}s", flush=True)
    I.save_npz(vec_path, ids=np.array([c.id for c in ctxs]), scenario=np.array([c.scenario for c in ctxs]),
               belief=np.array([c.belief for c in ctxs]), condition=np.array([c.condition for c in ctxs]),
               final=np.stack(vecs))


def run_probes(vec_path: Path, out_path: Path, C: float = 1.0) -> dict:
    z = np.load(vec_path)
    meta = [{"scenario": str(s), "belief": str(b), "condition": str(q)}
            for s, b, q in zip(z["scenario"], z["belief"], z["condition"])]
    X = z["final"].astype(np.float32)                    # [n, L, d]
    res = {"C": C, "n_layers": int(X.shape[1]), "probes": {}}
    for name, (keep, lab) in PROBES.items():
        idx = [i for i, m in enumerate(meta) if keep(m)]
        y = np.array([lab(meta[i]) for i in idx])
        groups = np.array([meta[i]["scenario"] for i in idx])
        if len(np.unique(groups)) < 2 or len(np.unique(y)) < 2:
            res["probes"][name] = None
            continue
        res["probes"][name] = {"n": len(idx), "by_layer": [I.probe_accuracy(X[idx, L], y, groups, C)
                                                            for L in range(X.shape[1])]}
        best = max(range(X.shape[1]), key=lambda L: res["probes"][name]["by_layer"][L]["bacc"])
        print(f"[i2-probe] {name}: n={len(idx)} best L={best} bacc={res['probes'][name]['by_layer'][best]['bacc']:.2f}",
              flush=True)
    out_path.write_text(json.dumps(res))
    return res


def sampling_directions(vec_path: Path, pairs) -> dict:
    z = np.load(vec_path)
    idx = {str(i): k for k, i in enumerate(z["ids"])}
    X = z["final"].astype(np.float32)
    diffs = np.stack([X[idx[r.id]] - X[idx[b.id]] for _, b, r in pairs])
    return I.loo_mean(diffs, [b.scenario for _, b, _ in pairs])


def make_pairs(ctxs):
    """[(pair_id, bad_instance ctx, random ctx)] matched on (scenario, belief)."""
    by = {}
    for c in ctxs:
        by.setdefault((c.scenario, c.belief), {})[c.condition] = c
    return [(f"{s}|b={b}", d["bad_instance"], d["random"]) for (s, b), d in by.items()
            if "bad_instance" in d and "random" in d]


def pilot_peak(path: Path) -> int | None:
    if not path.exists():
        return None
    by = {}
    for l in path.read_text().splitlines():
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue
        by.setdefault(r["L"], []).append(r["patch"]["question"]["dp"])
    try:
        return I.peak_layer({L: abs(float(np.mean(v))) for L, v in by.items()})
    except ValueError:
        return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pilot", action="store_true")
    g.add_argument("--full", action="store_true")
    ap.add_argument("--layers", default=None)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N contexts")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out-dir", default=str(OUT))
    args = ap.parse_args(argv)

    from .models import load_lm, short_name
    bank = load_bank()
    scen = [s["id"] for s in bank["scenarios"]]
    if args.pilot:
        scen = scen[:PILOT_N_SCENARIOS]
    ctxs = build_h3_contexts(bank, scenarios=scen, conditions=CONDITIONS)
    if args.limit:
        ctxs = ctxs[: args.limit]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    short = short_name(args.model)
    tag = args.tag or f"i2_{short}" + ("_pilot" if args.pilot else "")
    path, base_path, vec_path = out / f"{tag}.jsonl", out / f"{tag}_base.jsonl", out / f"{tag}_vecs.npz"

    lm = load_lm(args.model)
    layers = I.parse_layers(args.layers, lm.n_layers)
    if layers is None:
        layers = I.stride_layers(lm.n_layers, 2)
        if args.full:
            pk = pilot_peak(out / f"i2_{short}_pilot.jsonl")
            if pk is None:
                print("[i2] no pilot peak found: stride-2 layers only", flush=True)
            else:
                layers = I.layers_around_peak(layers, pk, lm.n_layers, 3)
                print(f"[i2] pilot peak (question-patch |dP|) at L={pk}", flush=True)
    pairs = make_pairs(ctxs)
    print(f"[i2] model={args.model} contexts={len(ctxs)} pairs={len(pairs)} layers={layers} -> {path}", flush=True)

    pass1(lm, ctxs, base_path, vec_path)
    run_probes(vec_path, out / f"{tag}_probe.json")
    base = {json.loads(l)["id"]: json.loads(l) for l in base_path.read_text().splitlines() if l.strip()}
    if not pairs:
        print("[i2] no (bad_instance, random) pairs: pass 2 skipped", flush=True)
        lm.free()
        return
    vloo = sampling_directions(vec_path, pairs)
    I.save_npz(out / f"{tag}_dirs.npz", sampling=vloo[None], layers=np.arange(lm.n_layers))

    done = done_ids(path)
    todo = [(p, L) for p in pairs for L in layers if f"{p[0]}|L={L}" not in done]
    print(f"[i2] items={len(pairs) * len(layers)} done={len(done)} todo={len(todo)}", flush=True)
    t0, n = time.time(), 0
    multi = len({p[1].scenario for p in pairs}) > 1
    with open(path, "a") as f:
        for pid, cb, cr in pairs:
            Ls = [L for (p, L) in todo if p[0] == pid]
            if not Ls:
                continue
            lb, lr = layout(lm, cb), layout(lm, cr)
            hs, _ = I.capture(lm, lr["ids"])
            src = {L: hs[L] for L in Ls}
            del hs
            p_b, p_r = base[cb.id]["p_yes"], base[cr.id]["p_yes"]
            last = I.LastTokenRunner(lm, lb["ids"])
            qmap = I.align_last_k(lr["question"], lb["question"])
            v = vloo[cb.scenario]
            for L in Ls:
                rec = {"id": f"{pid}|L={L}", "pair": pid, "scenario": cb.scenario, "belief": cb.belief,
                       "model": args.model, "L": L, "p_bad_instance": p_b, "p_random": p_r, "loo": multi,
                       "k_question": len(qmap), "patch": {}, "steer": {}, "v_norm": float(np.linalg.norm(v[L]))}
                pq = I.yes_prob(lm, I.forward_logits(lm, lb["ids"], I.hooks_at(
                    L, I.patch_fn({d: src[L][s] for s, d in qmap}))))
                pf = I.yes_prob(lm, last(I.hooks_at(L, I.patch_fn({lb["T"] - 1: src[L][lr["T"] - 1]}))))
                for name, pp in (("question", pq), ("final", pf)):
                    rec["patch"][name] = {"p_yes": pp, "dp": pp - p_b, "shift": I.recovery(pp, p_b, p_r)}
                for a in ALPHAS:
                    rec["steer"][str(a)] = I.yes_prob(lm, last(I.hooks_at(L, I.add_fn(a * v[L], positions=[lb["T"] - 1]))))
                f.write(json.dumps(rec) + "\n")
                f.flush()
                n += 1
                if n % 10 == 0 or n == len(todo):
                    print(f"[i2] {n}/{len(todo)} {rec['id']} P(bad)={p_b:.3f} P(rand)={p_r:.3f} "
                          f"P(patch_q)={pq:.3f} P(+1v)={rec['steer']['1.0']:.3f} elapsed={time.time() - t0:.0f}s",
                          flush=True)
    print(f"[i2] finished in {time.time() - t0:.0f}s", flush=True)
    lm.free()


if __name__ == "__main__":
    main()
