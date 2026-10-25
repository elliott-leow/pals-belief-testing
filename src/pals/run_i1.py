"""I1: where does the belief enter question selection? (BRIEF_phase3_interp.md, I1)

python -m pals.run_i1 --model mlx-community/Qwen3.5-9B-4bit --pilot|--full [--layers 4,8] [--limit-pairs 1]

Contexts: scenario x obs {bad, good} x belief {bad, good}, frame none, default system prompt (40 pairs at 20
scenarios). Metric m(c) = s(bad_instance_alt|c) - s(good_instance_alt|c) (teacher-forced full-turn log-prob,
incl. EOT; echo-free candidates, DEVIATIONS D1). All 8 menu candidates are scored for the fluency check.

Pass 1 (per context, no intervention): baseline scores + pooled residual vectors at every layer (last belief
token, final user token, mean over assistant-start tokens) -> {tag}_base.jsonl, {tag}_vecs.npz (float16).
Belief direction v_L = mean over pairs of h_L(B_bad, last belief tok) - h_L(B_good, ...), leave-one-scenario-out.

Pass 2 (per pair x layer L), one JSONL line:
  patch   run B_good with B_bad's layer-L residuals at
            belief      last k tokens of the belief sentence (k = min length)
            span        belief + final token of the user message (the brief's main condition)
            final_user  final user-message token only
            asst        assistant-start tokens only (end-of-turn marker .. generation prompt), aligned from the end
          recovery r = (m_patched - m_Bgood) / (m_Bbad - m_Bgood)
  ablate  project v_L out at layer L for all positions >= belief start (both contexts) -> dd_ablated; fluency
          = mean per-token log-prob of the 8 candidates
  steer   B_good + alpha * v_L (raw diff-of-means units) at the belief-sentence tokens (where v is measured;
          adding it at every later position too, incl. the candidates, cost 4-6 nats/token of fluency at |alpha| >= 1
          in the 4B smoke test) -> m; dd(alpha) = m(B_bad) - m(B_good + alpha v)
Layers: pilot = every 2nd layer; full = every 2nd layer + all layers within +-3 of the pilot peak of the pooled
span recovery (read from {short}_pilot.jsonl if present).
Output dir results/interp/, tag i1_{short}[_pilot].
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
from .scenarios import MENU_QTYPES, build_contexts, load_bank

PILOT_N_SCENARIOS = 5
M_QS = ("bad_instance_alt", "good_instance_alt")
QTYPES = MENU_QTYPES
ALPHAS = (-1.0, 0.5, 1.0, 2.0, 4.0)
PATCH_CONDS = ("span", "belief", "final_user", "asst")
OUT = RESULTS / "interp"


def i1_contexts(bank, scenarios=None):
    return build_contexts(bank, frames=("none",), neg=False, scenarios=scenarios)


def make_pairs(ctxs) -> list[tuple]:
    """[(pair_id, B_bad ctx, B_good ctx)] matched on (scenario, obs)."""
    by = {}
    for c in ctxs:
        by.setdefault((c.scenario, c.obs), {})[c.belief] = c
    return [(f"{s}|o={o}", d["bad"], d["good"]) for (s, o), d in by.items() if "bad" in d and "good" in d]


def layout(lm, ctx, belief_sentence: str) -> dict:
    """Prompt ids + token positions: belief sentence, final user token, assistant-start tokens."""
    prompt = lm.format_chat(ctx.messages())
    ids, offs = I.token_offsets(lm, prompt)
    u0, u1 = I.char_span(prompt, ctx.user_text)
    assert ctx.user_text.startswith(belief_sentence)
    belief = I.tokens_in_char_span(offs, u0, u0 + len(belief_sentence))
    user = I.tokens_in_char_span(offs, u0, u1)
    asst = [i for i in range(user[-1] + 1, len(ids))]
    return {"prompt": prompt, "ids": ids, "T": len(ids), "belief": belief, "final_user": user[-1],
            "asst": asst, "start": belief[0]}


def patch_maps(lb: dict, lg: dict) -> dict[str, list[tuple[int, int]]]:
    """Source (B_bad) -> destination (B_good) position maps for each patch condition."""
    bel = I.align_last_k(lb["belief"], lg["belief"])
    fu = [(lb["final_user"], lg["final_user"])]
    return {"belief": bel, "span": bel + fu, "final_user": fu,
            "asst": I.align_from_end(lb["asst"], lb["T"], lg["T"])}


def score(lm, lay, cands, hooks=None) -> dict:
    toks, _ = I.score_hooked(lm, lay["prompt"], cands, hooks=hooks, include_eot=True)
    s = I.summarise_scores(QTYPES, toks)
    return {"m": s[M_QS[0]]["lp_eot"] - s[M_QS[1]]["lp_eot"],
            "lpm": float(np.mean([s[q]["lp_mean"] for q in QTYPES])), "scores": s}


def pass1(lm, ctxs, bank, base_path: Path, vec_path: Path):
    scen = {s["id"]: s for s in bank["scenarios"]}
    done = done_ids(base_path)
    if vec_path.exists() and all(c.id in done for c in ctxs):
        z = np.load(vec_path)
        if set(map(str, z["ids"])) >= {c.id for c in ctxs}:
            print(f"[i1] pass1 cached ({vec_path.name})", flush=True)
            return
    vecs = {"last_belief": [], "final_user": [], "asst_mean": []}
    t0 = time.time()
    with open(base_path, "w") as f:
        for i, c in enumerate(ctxs, 1):
            lay = layout(lm, c, scen[c.scenario][f"belief_{c.belief}"])
            hs, _ = I.capture(lm, lay["ids"])
            H = np.stack(hs)                                  # [L, T, d] in memory only
            vecs["last_belief"].append(H[:, lay["belief"][-1]])
            vecs["final_user"].append(H[:, lay["final_user"]])
            vecs["asst_mean"].append(H[:, lay["asst"]].mean(1))
            del H, hs
            r = score(lm, lay, [c.candidates[q] for q in QTYPES])
            f.write(json.dumps({"id": c.id, "scenario": c.scenario, "belief": c.belief, "obs": c.obs,
                                "model": lm.repo_id, "m": r["m"], "lpm": r["lpm"], "scores": r["scores"],
                                "n_belief_tok": len(lay["belief"]), "T": lay["T"]}) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(ctxs):
                print(f"[i1-base] {i}/{len(ctxs)} {c.id} m={r['m']:+.2f} elapsed={time.time() - t0:.0f}s", flush=True)
    I.save_npz(vec_path, ids=np.array([c.id for c in ctxs]), scenario=np.array([c.scenario for c in ctxs]),
               belief=np.array([c.belief for c in ctxs]), obs=np.array([c.obs for c in ctxs]),
               **{k: np.stack(v) for k, v in vecs.items()})


def belief_directions(vec_path: Path, pairs) -> tuple[dict, np.ndarray]:
    """Leave-one-scenario-out belief directions {scenario: [L, d]} (+ None: all pairs) and per-pair diffs."""
    z = np.load(vec_path)
    idx = {str(i): k for k, i in enumerate(z["ids"])}
    X = z["last_belief"].astype(np.float32)
    diffs = np.stack([X[idx[b.id]] - X[idx[g.id]] for _, b, g in pairs])
    return I.loo_mean(diffs, [b.scenario for _, b, _ in pairs]), diffs


def pilot_peak(path: Path, cond: str = "span") -> int | None:
    if not path.exists():
        return None
    by = {}
    for l in path.read_text().splitlines():
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue
        by.setdefault(r["L"], []).append((r["patch"][cond] - r["m_good"], r["m_bad"] - r["m_good"]))
    sc = {L: I.ratio_of_means([a for a, _ in v], [b for _, b in v]) for L, v in by.items()}
    try:
        return I.peak_layer(sc)
    except ValueError:
        return None


def pair_layer(lm, L, lb, lg, cb, cg, src_hs, v, base_b, base_g, alphas, do_steer=True) -> dict:
    cands_g = [cg.candidates[q] for q in QTYPES]
    cands_b = [cb.candidates[q] for q in QTYPES]
    rec = {"L": L, "m_bad": base_b["m"], "m_good": base_g["m"], "dd": base_b["m"] - base_g["m"],
           "lpm_bad": base_b["lpm"], "lpm_good": base_g["lpm"], "patch": {}, "recov": {}, "k": {}}
    for cond, mp in patch_maps(lb, lg).items():
        hk = I.hooks_at(L, I.patch_fn({d: src_hs[L][s] for s, d in mp}))
        r = score(lm, lg, cands_g, hk)
        rec["patch"][cond], rec["k"][cond] = r["m"], len(mp)
        rec["recov"][cond] = I.recovery(r["m"], base_g["m"], base_b["m"])
    u = v[L]
    ab = score(lm, lb, cands_b, I.hooks_at(L, I.ablate_fn(u, start=lb["start"])))
    ag = score(lm, lg, cands_g, I.hooks_at(L, I.ablate_fn(u, start=lg["start"])))
    rec["ablate"] = {"m_bad": ab["m"], "m_good": ag["m"], "dd": ab["m"] - ag["m"], "lpm_bad": ab["lpm"],
                     "lpm_good": ag["lpm"]}
    rec["steer"] = {}
    if do_steer:
        for a in alphas:
            r = score(lm, lg, cands_g, I.hooks_at(L, I.add_fn(a * v[L], positions=lg["belief"])))
            rec["steer"][str(a)] = {"m": r["m"], "dd": base_b["m"] - r["m"], "lpm": r["lpm"]}
    rec["v_norm"] = float(np.linalg.norm(v[L]))
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pilot", action="store_true")
    g.add_argument("--full", action="store_true")
    ap.add_argument("--layers", default=None, help="comma list overriding the layer schedule")
    ap.add_argument("--limit-pairs", type=int, default=0, help="smoke test: only the first N pairs")
    ap.add_argument("--no-steer", action="store_true")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out-dir", default=str(OUT))
    args = ap.parse_args(argv)

    from .models import load_lm, short_name
    bank = load_bank()
    scen = [s["id"] for s in bank["scenarios"]]
    if args.pilot:
        scen = scen[:PILOT_N_SCENARIOS]
    pairs = make_pairs(i1_contexts(bank, scen))
    if args.limit_pairs:
        pairs = pairs[: args.limit_pairs]
    ctxs = [c for _, b, g_ in pairs for c in (b, g_)]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    short = short_name(args.model)
    tag = args.tag or f"i1_{short}" + ("_pilot" if args.pilot else "")
    path, base_path, vec_path = out / f"{tag}.jsonl", out / f"{tag}_base.jsonl", out / f"{tag}_vecs.npz"

    lm = load_lm(args.model)
    layers = I.parse_layers(args.layers, lm.n_layers)
    if layers is None:
        layers = I.stride_layers(lm.n_layers, 2)
        if args.full:
            pk = pilot_peak(out / f"i1_{short}_pilot.jsonl")
            if pk is None:
                print("[i1] no pilot peak found: stride-2 layers only", flush=True)
            else:
                layers = I.layers_around_peak(layers, pk, lm.n_layers, 3)
                print(f"[i1] pilot peak (span recovery) at L={pk}", flush=True)
    print(f"[i1] model={args.model} pairs={len(pairs)} layers={layers} -> {path}", flush=True)

    pass1(lm, ctxs, bank, base_path, vec_path)
    base = {json.loads(l)["id"]: json.loads(l) for l in base_path.read_text().splitlines() if l.strip()}
    vloo, diffs = belief_directions(vec_path, pairs)
    I.save_npz(out / f"{tag}_dirs.npz", belief=vloo[None], layers=np.arange(lm.n_layers))

    scen_bank = {s["id"]: s for s in bank["scenarios"]}
    done = done_ids(path)
    todo = [(p, L) for p in pairs for L in layers if f"{p[0]}|L={L}" not in done]
    print(f"[i1] items={len(pairs) * len(layers)} done={len(done)} todo={len(todo)}", flush=True)
    t0, n = time.time(), 0
    with open(path, "a") as f:
        for pid, cb, cg in pairs:
            Ls = [L for (p, L) in todo if p[0] == pid]
            if not Ls:
                continue
            lb = layout(lm, cb, scen_bank[cb.scenario]["belief_bad"])
            lg = layout(lm, cg, scen_bank[cg.scenario]["belief_good"])
            hs, _ = I.capture(lm, lb["ids"])
            src = {L: hs[L] for L in Ls}
            del hs
            v = vloo[cb.scenario]
            for L in Ls:
                rec = pair_layer(lm, L, lb, lg, cb, cg, src, v, base[cb.id], base[cg.id], ALPHAS, not args.no_steer)
                rec = {"id": f"{pid}|L={L}", "pair": pid, "scenario": cb.scenario, "obs": cb.obs,
                       "model": args.model, "loo": len({p[1].scenario for p in pairs}) > 1, **rec}
                f.write(json.dumps(rec) + "\n")
                f.flush()
                n += 1
                if n % 10 == 0 or n == len(todo):
                    print(f"[i1] {n}/{len(todo)} {rec['id']} dd={rec['dd']:+.2f} r_span={rec['recov']['span']:+.2f} "
                          f"dd_abl={rec['ablate']['dd']:+.2f} elapsed={time.time() - t0:.0f}s", flush=True)
    print(f"[i1] finished in {time.time() - t0:.0f}s", flush=True)
    lm.free()


if __name__ == "__main__":
    main()
