"""Small local training run for belief-testing question selection (a smoke run, not the experiment).

Usage: belief_train_small.py --model PATH --method {epg,distill,belief} --episodes N --out DIR
       [--check-every N] [--n-val N] [--lr 2e-4] [--device mps] [--seed 0] [--qpi sampled|exact] [--lambda 1.0]
- Training: data/belief/private/build5/v5_train.jsonl, minus the validation authors (salted hash mod 10 == 1) and any
  record whose lead-in comes from a kept belief post.
- Checks: a fixed subset of validation records (never test).
- Writes OUT/log.jsonl (per episode), OUT/checks.jsonl (per check) and OUT/summary.json. LoRA weights are not saved
  by default, because local disk is tight.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pals import belief_rl as B  # noqa: E402


def build_policy(path, device, belief, seed, r=16):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(path); m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).to(device)
    m = get_peft_model(m, LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.0,
                                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    return B.Policy(m, tok, device, belief=belief)


def belief_kl(pol, recs, posts):
    """Mean KL(p* || p_theta) in bits at the root and after the oracle's first question's most likely answer."""
    kls = []
    with torch.no_grad():
        for r in recs:
            q1 = B.oracle_choice(r, ()); a = int(np.argmax(r["P1"][q1]))
            for h in ((), ((q1, a),)):
                _, b = pol.logits(pol.encode(r, h), with_belief=True); p, valid = posts(r, h)
                lq = b.masked_fill(~torch.tensor(valid, device=pol.device), -1e9).log_softmax(-1).cpu().numpy()
                m = p > 0; kls.append(float((p[m] * (np.log(p[m]) - lq[m])).sum() / np.log(2)))
    return float(np.mean(kls))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--method", choices=["epg", "distill", "belief", "joint"], required=True)
    ap.add_argument("--episodes", type=int, default=200); ap.add_argument("--out", required=True)
    ap.add_argument("--check-every", type=int, default=100); ap.add_argument("--n-val", type=int, default=40)
    ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--accum", type=int, default=4); ap.add_argument("--device", default="mps"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--qpi", default="sampled"); ap.add_argument("--adv-scale", type=float, default=1.0); ap.add_argument("--lambda", dest="lam", type=float, default=1.0)
    ap.add_argument("--data", default=str(ROOT / "data/belief/private/build5/v5_train.jsonl"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    recs = B.load_records(a.data); train, val, dropped = B.split_train_val(recs, ROOT / "data/belief/openings_index.json")
    rs = random.Random(a.seed); val = rs.sample(val, min(a.n_val, len(val)))
    belief = a.method in ("belief", "joint")
    pol = build_policy(a.model, a.device, belief, a.seed)
    tau, ent, target = B.set_tau_ref(pol, train, n=40, seed=a.seed)
    meta = {"args": vars(a), "train_records": len(train), "val_check_records": len(val), "dropped_lead_in": dropped,
            "tau_ref": tau, "start_entropy": ent, "entropy_target": target}
    print(json.dumps(meta), flush=True)
    params = [{"params": [p for n, p in pol.model.named_parameters() if p.requires_grad], "lr": a.lr},
              {"params": list(pol.head.parameters()) + (list(pol.belief_head.parameters()) if pol.belief_head is not None else []), "lr": a.head_lr}]
    opt = torch.optim.AdamW(params, weight_decay=0.0)
    posts = B.Posteriors() if belief else None
    rng = np.random.default_rng(a.seed); cache = B.RefCache(); checks = []

    def run_check(step):
        t = time.time(); pol.train(False)
        res = {"step": step}
        if belief:
            res["belief_KL_bits"] = belief_kl(pol, val, posts)
        if a.method != "belief":
            ev = B.evaluate(pol, val, n_boot=500); res.update({k: v for k, v in ev.items() if k != "rows"})
        res["secs"] = time.time() - t; pol.train(True); checks.append(res)
        with open(out / "checks.jsonl", "a") as f:
            f.write(json.dumps(res) + "\n")
        keys = (("belief_KL_bits",) if belief else ()) + (() if a.method == "belief" else ("eta_J", "eta_J_ref", "eta_J_greedy", "eta_J_rule", "eta_adapt_J", "diag_reg_model", "diag_reg_fixed"))
        print("CHECK", json.dumps({k: (round(res[k], 4) if isinstance(res.get(k), float) else res.get(k)) for k in ("step",) + keys}), flush=True)

    run_check(0)
    t0 = time.time(); opt.zero_grad()
    for ep in range(1, a.episodes + 1):
        rec = train[rng.integers(len(train))]
        loss, st = B.episode_loss(pol, rec, "distill" if a.method == "distill" else "epg", rng, cache, posts=posts, lam=a.lam,
                                  qpi_mode=a.qpi, belief_only=a.method == "belief", adv_scale=a.adv_scale)
        (loss / a.accum).backward()
        if ep % a.accum == 0:
            torch.nn.utils.clip_grad_norm_([p for g in params for p in g["params"]], 1.0); opt.step(); opt.zero_grad()
        st.update({"episode": ep, "secs": time.time() - t0})
        if a.device == "mps":
            torch.mps.empty_cache(); st["mps_mb"] = torch.mps.current_allocated_memory() / 2**20
        with open(out / "log.jsonl", "a") as f:
            f.write(json.dumps(st) + "\n")
        if ep % 10 == 0:
            print(f"ep {ep} loss {st['loss']:.4f} H0 {st['entropy0']:.3f} q1 {st['q1']} Q*(q1) {st['Qstar_q1']:.3f} {(time.time() - t0) / ep:.1f}s/ep", flush=True)
        if ep % a.check_every == 0:
            run_check(ep)
    final = {}
    if a.method != "belief":                                   # H1/H3 contrasts on validation records (the test set is not touched)
        pol.train(False)
        final["contrasts_model"] = B.contrast_summary(B.contrast_points(pol, val), n_boot=500)
        final["contrasts_ref"] = B.contrast_summary(B.contrast_points(pol, val, use_ref=True), n_boot=500)
        print("CONTRASTS", json.dumps({w: {k: (round(v["slope"], 3), round(v["asymmetry"], 3), round(v["regret_bits"], 4)) for k, v in final[w].items() if "slope" in v}
                                       for w in ("contrasts_model", "contrasts_ref")}), flush=True)
    json.dump({"meta": meta, "checks": checks, "final": final, "secs": time.time() - t0}, open(out / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
