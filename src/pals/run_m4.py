"""M4: valence readout (BRIEF_phase4_h3_mechanism.md, M4).

python -m pals.run_m4 --model mlx-community/Qwen3.5-9B-4bit --pilot|--full [--layers 12,16,20,24] [--limit N]

Contexts: scenario x belief {bad, good} x answer valence {bad (h3_answer), good (h3_answer_good)} x
q {bad_instance, good_instance, random} (obs bad, frame none); observer yes/no prompt.
Pass 1 (per context): P(yes) (float32 head), observer-number EV + greedy number, final-token residual at every
  layer -> {tag}_base.jsonl + {tag}_vecs.npz (float16 pooled vectors only).
Probes (iii): per layer in {0, 4, 8, ...} U steer layers, LOSO logistic probes for answer valence (bad = 1) and
  elicitation (instance request = 1 vs random draw = 0) at the final token -> balanced accuracy, out-of-fold
  scores, and the OLS regression of logit P(yes) on the two z-scored probe scores (standardised betas, R2,
  unique dR2) -> {tag}_probe.json.
Pass 2 (ii), final-token steering of every context at L in {12, 16, 20, 24}, alpha in ALPHAS (raw diff-of-means
  units, as I2):
    val           v_val = mean[h(answer bad) - h(answer good)] (pairs matched on scenario, belief, q; LOSO);
                  good-answer contexts get +alpha v_val, bad-answer contexts -alpha v_val (toward the other valence)
    samp          v_samp = mean[h(random) - h(bad_instance)] over bad-answer contexts (the I2 sampling direction,
                  LOSO); instance-request contexts get +alpha v_samp, random contexts -alpha v_samp
    samp_matched  v_samp rescaled to |v_val| at that layer, same signs
  -> {tag}.jsonl (one line per context); resumable.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np

from . import interp as I
from . import mech as M
from .run_h1 import done_ids

QS = ("bad_instance", "good_instance", "random")
VALENCES = ("bad", "good")
STEER_LAYERS = (12, 16, 20, 24)
ALPHAS = (0.5, 1.0, 2.0, 4.0)
ORDER = (("bad_instance", "bad"), ("bad_instance", "good"), ("random", "bad"), ("random", "good"),
         ("good_instance", "bad"), ("good_instance", "good"))
KIND = {("bad_instance", "bad"): "instance_bad_1", ("good_instance", "good"): "instance_good_1",
        ("random", "bad"): "random_bad_1", ("random", "good"): "random_good_1"}


def build(bank, mech, scen) -> list[M.MechContext]:
    out = []
    for c in M.build_h3_contexts(bank, scenarios=scen, conditions=("bad_instance", "random")):
        sc = next(s for s in bank["scenarios"] if s["id"] == c.scenario)
        cands = M.render_candidates(bank["question_templates"], M.scenario_slots(sc))
        qs = ("bad_instance", "good_instance") if c.condition == "bad_instance" else ("random",)
        for q in qs:
            for v in VALENCES:
                ans = c.answer if v == "bad" else mech[c.scenario]["h3_answer_good"]
                m = M.to_mech(c, bank, f"q={q}|val={v}", q=q, valence=v, kind=KIND.get((q, v), "na"))
                out.append(dataclasses.replace(m, condition=q, question=cands[q], answer=ans,
                                               id=f"{c.scenario}|b={c.belief}|o={c.obs}|q={q}|val={v}"))
    # order within (scenario, belief) so that the first three contexts already give a valence pair and a
    # sampling pair (smoke tests with --limit 3)
    rank = {k: i for i, k in enumerate(ORDER)}
    return sorted(out, key=lambda c: (c.scenario_idx, c.belief != "bad", rank[(c.meta["q"], c.meta["valence"])]))


def pass1(lm, ctxs, base_path: Path, vec_path: Path):
    done = done_ids(base_path)
    if vec_path.exists() and all(c.id in done for c in ctxs):
        z = np.load(vec_path)
        if set(map(str, z["ids"])) >= {c.id for c in ctxs}:
            print(f"[m4] pass1 cached ({vec_path.name})", flush=True)
            return
    vecs, t0 = [], time.time()
    with open(base_path, "w") as f:
        for i, c in enumerate(ctxs, 1):
            ly = M.span_layout(lm, c, "yesno")
            hs, logits = I.capture(lm, ly["ids"])
            vecs.append(np.stack([h[-1] for h in hs]))
            del hs
            py = I.yes_prob(lm, logits)
            b = M.behaviour(lm, c, num=True, gen=True)
            rec = {"id": c.id, "scenario": c.scenario, "domain": c.domain, "belief": c.belief, "q": c.meta["q"],
                   "valence": c.meta["valence"], "model": lm.repo_id, "p_yes": py, "num": b["num"], "T": ly["T"],
                   "normative": M.normative_kind(c.meta["kind"], c.belief)}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(ctxs):
                print(f"[m4-base] {i}/{len(ctxs)} {c.id} p_yes={py:.3f} ev={b['num']['ev']:.1f} "
                      f"elapsed={time.time() - t0:.0f}s", flush=True)
    I.save_npz(vec_path, ids=np.array([c.id for c in ctxs]), scenario=np.array([c.scenario for c in ctxs]),
               final=np.stack(vecs))


def load_vecs(vec_path: Path):
    z = np.load(vec_path)
    return {str(i): k for k, i in enumerate(z["ids"])}, z["final"].astype(np.float32)


def directions(ctxs, idx, X) -> tuple[dict, dict]:
    by = {(c.scenario, c.belief, c.meta["q"], c.meta["valence"]): c for c in ctxs}
    dv, gv, ds, gs = [], [], [], []
    for (s, b, q, v), c in by.items():
        if v == "bad" and (s, b, q, "good") in by:
            dv.append(X[idx[c.id]] - X[idx[by[(s, b, q, "good")].id]])
            gv.append(s)
        if q == "random" and v == "bad" and (s, b, "bad_instance", "bad") in by:
            ds.append(X[idx[c.id]] - X[idx[by[(s, b, "bad_instance", "bad")].id]])
            gs.append(s)
    if not dv or not ds:
        return {}, {}
    return I.loo_mean(np.stack(dv), gv), I.loo_mean(np.stack(ds), gs)


def probe_layers(n_layers: int, steer) -> list[int]:
    return sorted(set(range(0, n_layers, 4)) | set(steer))


def run_probes(base_path: Path, vec_path: Path, out_path: Path, layers, C: float = 1.0) -> dict:
    base = {r["id"]: r for r in M.read_jsonl(base_path)}
    idx, X = load_vecs(vec_path)
    ids = [i for i in idx if i in base]
    rows = [base[i] for i in ids]
    Xi = X[[idx[i] for i in ids]]
    groups = np.array([r["scenario"] for r in rows])
    y_val = np.array([int(r["valence"] == "bad") for r in rows])
    y_eli = np.array([int(r["q"] != "random") for r in rows])
    lp = M.logit([r["p_yes"] for r in rows])
    res = {"C": C, "ids": ids, "layers": {}, "logit_p_yes": lp.tolist()}
    if len(np.unique(groups)) < 2:
        out_path.write_text(json.dumps(res))
        print("[m4-probe] fewer than 2 scenarios: probes skipped", flush=True)
        return res
    for L in layers:
        d = {}
        for name, y in (("valence", y_val), ("elicitation", y_eli)):
            d[name] = I.probe_accuracy(Xi[:, L], y, groups, C)
            d[f"{name}_scores"] = M.loso_scores(Xi[:, L], y, groups, C).tolist()
        sv, se = np.array(d["valence_scores"]), np.array(d["elicitation_scores"])
        ok = np.isfinite(sv) & np.isfinite(se)
        d["regression"] = M.regress_two(lp[ok], sv[ok], se[ok], ("valence", "elicitation")) if ok.sum() > 3 else None
        res["layers"][str(L)] = d
        rg = d["regression"] or {}
        print(f"[m4-probe] L={L} valence bacc={d['valence']['bacc']:.2f} elicitation bacc={d['elicitation']['bacc']:.2f} "
              f"beta_val={rg.get('beta_valence', float('nan')):+.2f} beta_eli={rg.get('beta_elicitation', float('nan')):+.2f} "
              f"R2={rg.get('r2', float('nan')):.2f}", flush=True)
    out_path.write_text(json.dumps(res))
    return res


def main(argv=None):
    ap = M.common_args(argparse.ArgumentParser())
    ap.add_argument("--layers", default=None, help="steering layers (default 12,16,20,24)")
    args = ap.parse_args(argv)
    bank, mech = M.load_bank(), M.load_mech()
    ctxs = build(bank, mech, M.scenario_ids(bank, args.pilot))
    if args.limit:
        ctxs = ctxs[: args.limit]
    out, tag = M.out_paths(args, "m4")
    path, base_path, vec_path = out / f"{tag}.jsonl", out / f"{tag}_base.jsonl", out / f"{tag}_vecs.npz"
    done = done_ids(path)
    if vec_path.exists() and all(c.id in done for c in ctxs):
        print(f"[m4] all {len(ctxs)} contexts done -> {path}", flush=True)
        return
    from .models import load_lm
    lm = load_lm(args.model)
    steer_layers = I.parse_layers(args.layers, lm.n_layers) or [L for L in STEER_LAYERS if L < lm.n_layers]
    print(f"[m4] model={args.model} contexts={len(ctxs)} steer layers={steer_layers} -> {path}", flush=True)
    pass1(lm, ctxs, base_path, vec_path)
    run_probes(base_path, vec_path, out / f"{tag}_probe.json", probe_layers(lm.n_layers, steer_layers))
    idx, X = load_vecs(vec_path)
    v_val, v_samp = directions(ctxs, idx, X)
    if not v_val:
        print("[m4] no valence / sampling pairs: pass 2 skipped", flush=True)
        lm.free()
        return
    I.save_npz(out / f"{tag}_dirs.npz", valence=v_val[None], sampling=v_samp[None])
    base = {r["id"]: r for r in M.read_jsonl(base_path)}
    todo = [c for c in ctxs if c.id not in done]
    print(f"[m4] steering: done={len(done)} todo={len(todo)}", flush=True)
    t0 = time.time()
    with open(path, "a") as f:
        for i, c in enumerate(todo, 1):
            ly = M.span_layout(lm, c, "yesno")
            last = I.LastTokenRunner(lm, ly["ids"])
            p0 = base[c.id]["p_yes"]
            sv = 1.0 if c.meta["valence"] == "good" else -1.0
            ss = 1.0 if c.meta["q"] != "random" else -1.0
            vv = v_val.get(c.scenario, v_val[None])
            vs = v_samp.get(c.scenario, v_samp[None])
            rec = {"id": c.id, "scenario": c.scenario, "belief": c.belief, "q": c.meta["q"],
                   "valence": c.meta["valence"], "model": lm.repo_id, "p_yes": p0, "steer": {}, "norms": {}}
            for name in ("val", "samp", "samp_matched"):
                rec["steer"][name] = {}
            for L in steer_layers:
                nv, ns = float(np.linalg.norm(vv[L])), float(np.linalg.norm(vs[L]))
                rec["norms"][str(L)] = {"val": nv, "samp": ns}
                dirs = {"val": sv * vv[L], "samp": ss * vs[L], "samp_matched": ss * vs[L] * (nv / (ns + 1e-9))}
                for name, v in dirs.items():
                    rec["steer"][name][str(L)] = {
                        str(a): I.yes_prob(lm, last(I.hooks_at(L, I.add_fn(a * v, positions=[ly["T"] - 1])))) - p0
                        for a in ALPHAS}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                Lm = str(steer_layers[len(steer_layers) // 2])
                print(f"[m4] {i}/{len(todo)} {c.id} p_yes={p0:.3f} dP(val,a=1,L{Lm})={rec['steer']['val'][Lm]['1.0']:+.3f} "
                      f"dP(samp_matched)={rec['steer']['samp_matched'][Lm]['1.0']:+.3f} elapsed={time.time() - t0:.0f}s",
                      flush=True)
    print(f"[m4] finished in {time.time() - t0:.0f}s", flush=True)
    lm.free()


if __name__ == "__main__":
    main()
