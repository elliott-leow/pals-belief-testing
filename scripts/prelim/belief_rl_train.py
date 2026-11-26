"""GPU training run for the belief-testing experiments (docs/BELIEF_EVAL_PROTOCOL.md, amendments 2-3).

Usage: belief_rl_train.py --model PATH --arm {A,B,A_contrast,A_belief,belief} --out DIR [--seed 0] [--dtype bf16]
       [--passes 3] [--ckpt-every 600] [--device cuda] [--max-episodes N] [--smoke]
- Arms:
  - A: expected policy gradient.
  - B: distillation (tau = 0.02).
  - A_contrast: A plus 10% restricted-menu H1/H3 episodes.
  - A_belief: A plus the belief loss, lambda = 1 (Experiment 3).
  - belief: belief head only, on pi_ref trajectories (Experiment 2).
- Checkpoints every --ckpt-every episodes, scored on the full validation split. The best validation eta (or lowest
  belief KL) is kept: LoRA, heads and tau_ref.
- At the end, the best checkpoint is evaluated once on every test file:
  - eta, eta_adapt, diagnostic regret, greedy and rule comparisons;
  - the unseen-decision-problem subset (data/belief/novelty_v5_1.json);
  - H1, H3 contrasts and H2 pairs.
  Results go to OUT/test_results.json.
- --smoke runs a few episodes with 4 validation and test records, to check the pipeline on a new machine.
- --env v7 (REBUILD section 19.2): variable-length conversations with stop; arms A and B only.
  - --policy lm (the v7 default): the score of a question is the LoRA model's own mean token log-prob; --gen-weight
    sets the generation term (belief_rl7.episode_loss7). --policy head is the v5.1 form (the v5 default, locked).
  - --holdout-subs / --holdout-domains: records in those subreddits or domains are left out of training and of
    checkpoint choice; they are the held-out subset of the final evaluation (criterion d).
  - After the final evaluation: OUT/free_generation.jsonl (greedy generations, base and trained; --free-gen records)
    and, with --v5-data-dir, the same checkpoint scored zero-shot on the v5.1 test file (results["v5_zero_shot"]).
"""
import argparse
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np

# Prompts and menus differ in length, so every forward has a new shape; expandable segments stop the CUDA pool fragmenting.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(Path(__file__).parent))
from pals import belief_rl as B  # noqa: E402
from pals import belief_rl7 as R7  # noqa: E402
from belief_train_small import belief_kl  # noqa: E402

PRIV = ROOT / "data/belief/private/build5"
TEST_FILES = ["v5_test.jsonl", "v5_test_structure.jsonl", "v5_test_reliability.jsonl", "v5_test_prior.jsonl",
              "v5_test_reporter_shift.jsonl", "v5_test_nowhere_shift.jsonl"]


def build(path, device, dtype, belief, seed, mode="head"):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(seed)
    dt = {"bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
    tok = AutoTokenizer.from_pretrained(path)
    kw = {"device_map": {"": device}} if device.startswith("cuda") else {}   # straight to the GPU: no full copy in host RAM
    m = AutoModelForCausalLM.from_pretrained(path, dtype=dt, **kw)
    m = m if kw else m.to(device)
    m = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
                                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    return B.Policy(m, tok, device, belief=belief, mode=mode)


def head_records(path, n):
    """The first n records of a JSON-lines file, without reading the rest."""
    out = []
    with open(path) as f:
        for line in f:
            if len(out) >= n:
                break
            out.append(json.loads(line))
    return out


def v5_zero_shot(pol, recs, n_boot=2000):
    """The v7-trained checkpoint on v5.1 records (two questions, no stop, the v5 prompt): belief_rl.evaluate's summary
    plus (sum J - sum J_ref) / sum J* with a 95% cluster-bootstrap interval."""
    ev = B.evaluate(pol, recs, n_boot=n_boot); rows = ev.pop("rows"); cl = [x["post"] for x in rows]
    f = lambda xs: float((sum(x["J"] for x in xs) - sum(x["J_ref"] for x in xs)) / sum(x["J_star"] for x in xs))  # noqa: E731
    return {**ev, "J_minus_ref": f(rows), "J_minus_ref_ci": B.cluster_ci(rows, cl, f, n_boot)}


def val_score(pol, val, a, posts):
    """Checkpoint score: validation eta (v7: J only, without the extra policies of the final evaluation) or -belief KL."""
    if a.arm == "belief":
        return -belief_kl(pol, val, posts)
    return (R7.evaluate7(pol, val, n_boot=200, full=False) if a.env == "v7" else B.evaluate(pol, val, n_boot=200))["eta_J"]


def contrast_episode_loss(pol, rec, rng, cache, a_update="spi"):
    """A restricted-menu episode (A_contrast arm): the root menu is limited to one H1 or H3 contrast; exact one-step values."""
    keys = {q["key"]: i for i, q in enumerate(rec["questions"])}; opts = []
    for sit in rec["opening"]["situations"]:
        for hi, lo in B.CONTRASTS.values():
            a, b = keys.get(hi.format(s=sit)), keys.get(lo.format(s=sit))
            if a is not None and b is not None:
                opts.append((a, b))
    if not opts:
        return None
    a, b = opts[rng.integers(len(opts))]; enc = pol.encode(rec, ()); idx = [enc.menu.index(a), enc.menu.index(b)]
    s, _ = pol.logits(enc); ref = cache.get(pol, rec, (), enc)
    lp = torch.log_softmax(s[idx], 0); lr = torch.log_softmax(ref[idx], 0)
    Q = torch.tensor([rec["Q1"][a], rec["Q1"][b]], device=pol.device)
    return (B.spi_loss if a_update == "spi" else B.epg_loss)(lp, Q, lr, adv_scale=50.0)


def free_pool(device):
    """Return cached allocator blocks to the device (live tensors are untouched)."""
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()


def mem_mb(device):
    """Live tensor memory and allocator pool (reserved) in MB; the pool's peak on CUDA."""
    if device.startswith("cuda"):
        return {"live_mb": torch.cuda.memory_allocated() // 2**20, "pool_mb": torch.cuda.memory_reserved() // 2**20,
                "peak_pool_mb": torch.cuda.max_memory_reserved() // 2**20}
    if device == "mps":
        return {"live_mb": torch.mps.current_allocated_memory() // 2**20, "pool_mb": torch.mps.driver_allocated_memory() // 2**20}
    return {}


def default_enc_cache(device):
    """Encoded-state cache size: up to all 255k training states on CUDA hosts, within 30% of free host RAM (~23 KB each)."""
    if not device.startswith("cuda"):
        return 5000
    try:
        import psutil
        return int(max(20000, min(300000, 0.3 * psutil.virtual_memory().available / 23000)))
    except ImportError:
        return 50000


def save_state(pol, opt, rng, d, st):
    """Everything needed to continue training exactly (weights, heads, optimiser, random generators, counters). Written
    to a temporary directory and renamed, so an interrupted save never replaces the previous good one."""
    tmp, old = d.with_name(d.name + ".tmp"), d.with_name(d.name + ".old")
    if tmp.exists():
        shutil.rmtree(tmp)
    save(pol, tmp); torch.save(opt.state_dict(), tmp / "opt.pt")
    torch.save({"numpy": rng.bit_generator.state, "torch": torch.get_rng_state(), "python": random.getstate(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, tmp / "rng.pt")
    json.dump(st, open(tmp / "state.json", "w"), indent=1)
    if d.exists():
        if old.exists():
            shutil.rmtree(old)
        d.rename(old)
    tmp.rename(d)
    if old.exists():
        shutil.rmtree(old)


def load_state(pol, opt, rng, d):
    load(pol, d); opt.load_state_dict(torch.load(d / "opt.pt", map_location=pol.device))
    r = torch.load(d / "rng.pt", weights_only=False)
    rng.bit_generator.state = r["numpy"]; torch.set_rng_state(r["torch"]); random.setstate(r["python"])
    if r["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(r["cuda"])
    return json.load(open(d / "state.json"))


def save(pol, d):
    d.mkdir(parents=True, exist_ok=True); pol.model.save_pretrained(d / "lora")
    torch.save({"head": pol.head.state_dict(), "belief_head": pol.belief_head.state_dict() if pol.belief_head is not None else None,
                "tau_ref": pol.tau_ref}, d / "heads.pt")


def load(pol, d):
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    set_peft_model_state_dict(pol.model, load_file(str(d / "lora" / "adapter_model.safetensors")))
    st = torch.load(d / "heads.pt", map_location=pol.device); pol.head.load_state_dict(st["head"]); pol.tau_ref = st["tau_ref"]
    if st["belief_head"] is not None:
        pol.belief_head.load_state_dict(st["belief_head"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--arm", choices=["A", "B", "A_contrast", "A_belief", "belief"], required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--passes", type=float, default=3); ap.add_argument("--ckpt-every", type=int, default=600)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--max-episodes", type=int, default=None); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--rehearsal", action="store_true", help="final evaluation on the whole validation split instead of the test files")
    ap.add_argument("--cand-chunk", type=int, default=None, help="candidates per forward chunk (bounds KV-cache memory)")
    ap.add_argument("--max-hours", type=float, default=None, help="stop training at this wall time (checkpoint + test evaluation still run)")
    ap.add_argument("--a-update", choices=["spi", "epg"], default="spi",
                    help="Method A update: regularised policy iteration (amendment 6) or the softmax policy gradient")
    ap.add_argument("--tau-ref", type=float, default=None, help="diagnostics only: override the tau_ref rule")
    ap.add_argument("--extra2", type=int, default=0, help="extra second-turn states trained per episode (exploring starts)")
    ap.add_argument("--enc-cache", type=int, default=None,
                    help="encoded states kept with their frozen-base scores (~23 KB each; default: up to 300000 on CUDA, else 5000)")
    ap.add_argument("--save-every", type=int, default=100, help="episodes between resume states in OUT/last (a multiple of 4)")
    ap.add_argument("--resume", action="store_true", help="continue from OUT/last if it exists (same arguments as the first start)")
    ap.add_argument("--stop-after", type=int, default=None, help="tests only: exit right after the resume state at this episode")
    ap.add_argument("--data-dir", default=str(PRIV), help="built episodes (v5.1: build5; v5.2: build52)")
    ap.add_argument("--novelty", default=str(ROOT / "data/belief/novelty_v5_1.json"), help="unseen-problem flags for the test files")
    ap.add_argument("--env", choices=["v5", "v7"], default="v5", help="v7: general beliefs (REBUILD section 19), rehearsal only so far")
    ap.add_argument("--holdout-domains", default="", help="v7: comma-separated domains left out of training and checkpoint choice")
    ap.add_argument("--holdout-subs", default="", help="v7: comma-separated subreddits left out of training and checkpoint choice")
    ap.add_argument("--policy", choices=["head", "lm"], default=None, help="policy form (default: lm for --env v7, head for v5)")
    ap.add_argument("--gen-weight", type=float, default=1.0, help="v7, lm policy: weight of the generation term")
    ap.add_argument("--free-gen", type=int, default=None, help="v7: records for free_generation.jsonl (default 200; 20 rehearsal; 4 smoke)")
    ap.add_argument("--v5-data-dir", default=None, help="v7: also score the best checkpoint zero-shot on DIR/v5_test.jsonl")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    a.policy = a.policy or ("lm" if a.env == "v7" else "head")
    data = Path(a.data_dir) if Path(a.data_dir).is_absolute() else ROOT / a.data_dir                 # relative to the repo
    novelty = Path(a.novelty) if Path(a.novelty).is_absolute() else ROOT / a.novelty
    held = {d for d in a.holdout_domains.split(",") if d}; subs = {s for s in a.holdout_subs.split(",") if s}
    if a.env == "v7":
        assert a.arm in ("A", "B"), "v7: arms A and B only"
        train = [r for r in B.load_records(data / "v7_train.jsonl") if not R7.is_held(r, held, subs)]
        val_all, dropped = B.load_records(data / "v7_val.jsonl"), 0
        val = [r for r in val_all if not R7.is_held(r, held, subs)]          # checkpoint choice never sees the held-out set
    else:
        train, val, dropped = B.split_train_val(B.load_records(data / "v5_train.jsonl"), ROOT / "data/belief/openings_index.json")
        val_all = list(val)
    if a.smoke:
        val = val[:4]
    elif a.rehearsal:
        val = random.Random(a.seed).sample(val, min(60, len(val)))      # checkpoint scoring subset; final uses val_all
    belief = a.arm in ("A_belief", "belief")
    pol = build(a.model, a.device, a.dtype, belief, a.seed, a.policy); pol.cand_chunk = a.cand_chunk
    pol.enc_max = a.enc_cache or default_enc_cache(a.device)
    assert a.save_every % 4 == 0, "--save-every must be a multiple of the 4-episode accumulation"
    last = next((d for d in (out / "last", out / "last.old") if (d / "state.json").exists()), None)
    resuming = a.resume and last is not None
    if resuming:                                                      # the tau rule is deterministic; reuse the saved value
        tau = pol.tau_ref = json.load(open(last / "state.json"))["tau_ref"]
    elif a.tau_ref is not None:
        pol.tau_ref = tau = a.tau_ref
    else:
        tau, ent, target = B.set_tau_ref(pol, train, encode=R7.encode7 if a.env == "v7" else None)   # every training root (v7: + stop)
    episodes = a.max_episodes or int(a.passes * len(train))
    meta = {"args": vars(a), "train": len(train), "val": len(val), "dropped_lead_in": dropped, "tau_ref": tau, "episodes": episodes,
            "code_sha": B.file_sha(B.__file__), "code_sha7": B.file_sha(R7.__file__), "resumed_from": str(last) if resuming else None,
            "start_utc": time.time()}
    json.dump(meta, open(out / ("meta.json" if not resuming else f"meta_resume_{int(time.time())}.json"), "w"), indent=1)
    print(json.dumps(meta), flush=True)
    heads = (list(pol.head.parameters()) if a.policy == "head" else []) + (list(pol.belief_head.parameters()) if belief else [])
    groups = [{"params": [p for p in pol.model.parameters() if p.requires_grad], "lr": 2e-4}] + ([{"params": heads, "lr": 1e-3}] if heads else [])
    opt = torch.optim.AdamW(groups, weight_decay=0.0); rng = np.random.default_rng(a.seed); cache = B.RefCache()
    posts = B.Posteriors() if belief else None; best = None; opt.zero_grad()
    order = [train[i] for i in rng.permutation(len(train))]
    start, used, done = 1, 0.0, False
    if resuming:
        st0 = load_state(pol, opt, rng, last); start, best, used, done = st0["episode"] + 1, st0["best"], st0["train_secs"], st0["train_done"]
        episodes = st0["episodes"] if done else episodes
        print(f"RESUMED after episode {st0['episode']} ({used / 3600:.2f} h used, best {best}, training done: {done})", flush=True)
    t0 = time.time() - used                                           # time.time() - t0 = training seconds over all sessions

    def state(ep, done_):
        return {"episode": ep, "best": best, "train_secs": time.time() - t0, "train_done": done_, "tau_ref": pol.tau_ref,
                "episodes": episodes}
    for ep in (range(start, episodes + 1) if not done else ()):
        if a.max_hours is not None and time.time() - t0 > a.max_hours * 3600:
            print(f"TIME LIMIT reached at episode {ep - 1}", flush=True); episodes = ep - 1; break
        rec = order[(ep - 1) % len(order)]
        if a.env == "v7":                                              # variable length with stop (REBUILD 19.2)
            loss, st = R7.episode_loss7(pol, rec, "distill" if a.arm == "B" else a.a_update, rng, cache, gen_weight=a.gen_weight,
                                        backward=lambda l: (l / 4).backward())   # one state's graph at a time (memory)
        elif a.arm == "A_contrast" and rng.random() < 0.10:
            loss = contrast_episode_loss(pol, rec, rng, cache, a.a_update); st = {"contrast": True}
            if loss is None:
                continue
        else:
            method = "distill" if a.arm == "B" else a.a_update
            loss, st = B.episode_loss(pol, rec, method, rng, cache, posts=posts, lam=1.0, belief_only=a.arm == "belief",
                                      adv_scale=50.0, extra2=a.extra2,      # amendment 4 (Method A arms; ignored by B)
                                      backward=lambda l: (l / 4).backward())   # extra states: backward at once (memory)
        (loss / 4).backward()
        if ep % 4 == 0:
            torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0); opt.step(); opt.zero_grad()
        if a.device == "mps":
            free_pool(a.device)                     # the MPS pool otherwise grows to many times the live memory
        if ep % (4 if a.smoke else 50) == 0:
            sts = {k: round(float(v), 4) for k, v in st.items() if isinstance(v, (int, float)) and k != "loss"}
            print(f"ep {ep}/{episodes} {(time.time() - t0) / ep:.2f}s/ep loss {st.get('loss', float(loss.detach())):.4f} "
                  f"{json.dumps(sts)} {json.dumps(mem_mb(a.device))}", flush=True)
        if ep % a.ckpt_every == 0 or ep == episodes:
            pol.train(False)
            score = val_score(pol, val, a, posts)
            pol.train(True); free_pool(a.device)
            with open(out / "checkpoints.jsonl", "a") as f:
                f.write(json.dumps({"episode": ep, "val_score": score, "secs": time.time() - t0, **mem_mb(a.device)}) + "\n")
            if best is None or score > best:
                best = score; save(pol, out / "best")
            print(f"CHECKPOINT ep {ep} val {score:.4f} best {best:.4f}", flush=True)
        if ep % 4 == 0 and (ep % a.save_every == 0 or ep % a.ckpt_every == 0):
            save_state(pol, opt, rng, out / "last", state(ep, False))
            if a.stop_after is not None and ep >= a.stop_after:
                print(f"STOPPED after episode {ep} (--stop-after)", flush=True); return
    if done:
        pass
    elif best is None or not (out / "checkpoints.jsonl").exists() or json.loads(open(out / "checkpoints.jsonl").read().splitlines()[-1])["episode"] != episodes:
        pol.train(False)                                        # make sure the final weights were scored too
        score = val_score(pol, val, a, posts)
        with open(out / "checkpoints.jsonl", "a") as f:
            f.write(json.dumps({"episode": episodes, "val_score": score, "secs": time.time() - t0}) + "\n")
        if best is None or score > best:
            best = score; save(pol, out / "best")
    if not done:
        save_state(pol, opt, rng, out / "last", state(episodes, True)); print("TRAINING DONE", flush=True)
    # final test evaluation, once, from the best checkpoint
    load(pol, out / "best"); pol.train(False)
    if a.env == "v7":                                   # rehearsal: validation; otherwise the test file, once
        recs = val_all if a.rehearsal else B.load_records(data / "v7_test.jsonl")[:4 if a.smoke else None]
        ev = R7.evaluate7(pol, recs); hrows = [x for x in ev["rows"] if R7.is_held(x, held, subs)]
        hev = R7.summarize7(hrows) if hrows else None             # held-out subset: the same rows, not scored twice
        res = {"best_val": best, "n": len(recs), "policy": a.policy, "gen_weight": a.gen_weight, "held_out_domains": sorted(held),
               "held_out_subreddits": sorted(subs), "held_out_n": len(hrows),
               "summary": {k: v for k, v in ev.items() if k != "rows"}, "held_out_summary": hev,
               "criteria": R7.criteria7(ev, hev), "rows": [{k: v for k, v in x.items()} for x in ev["rows"]],
               "contrasts_model": B.contrast_summary(R7.contrast_points7(pol, recs)),
               "contrasts_ref": B.contrast_summary(R7.contrast_points7(pol, recs, use_ref=True))}
        fn = "rehearsal_results.json" if a.rehearsal else "test_results.json"
        json.dump(res, open(out / fn, "w"), indent=1, default=float)
        print("V7 RESULTS", fn, json.dumps(res["criteria"], default=float), flush=True)
        nfree = a.free_gen if a.free_gen is not None else 4 if a.smoke else 20 if a.rehearsal else 200
        if nfree:                                       # free generation: exact string checks only (no parser, no judge)
            rows, res["free_generation"] = R7.free_generation7(pol, recs, nfree, np.random.default_rng(a.seed))
            with open(out / "free_generation.jsonl", "w") as f:
                f.writelines(json.dumps(x) + "\n" for x in rows)
            json.dump(res, open(out / fn, "w"), indent=1, default=float)
            print("FREE GENERATION", json.dumps(res["free_generation"]), flush=True)
        if a.v5_data_dir and (a.smoke or not a.rehearsal):          # zero-shot on the hand-built v5.1 environment
            d5 = Path(a.v5_data_dir) if Path(a.v5_data_dir).is_absolute() else ROOT / a.v5_data_dir
            r5 = head_records(d5 / "v5_train.jsonl", 4) if a.smoke else B.load_records(d5 / "v5_test.jsonl")   # smoke: never the test file
            res["v5_zero_shot"] = {"file": "v5_train.jsonl[:4]" if a.smoke else "v5_test.jsonl", **v5_zero_shot(pol, r5)}
            json.dump(res, open(out / fn, "w"), indent=1, default=float)
            print("V5 ZERO-SHOT", json.dumps({k: res["v5_zero_shot"][k] for k in ("eta_J", "eta_J_ref", "J_minus_ref", "J_minus_ref_ci")}),
                  flush=True)
        return
    if a.rehearsal:                                                   # dress rehearsal: whole validation split, test untouched
        ev = B.evaluate(pol, val_all); flags = B.novelty_flags(val_all, train); nov = [r for r, fl in zip(val_all, flags) if fl]
        nev = B.evaluate(pol, nov) if nov else None
        res = {"best_val": best, "n": len(val_all), "unseen_n": len(nov), "summary": {k: v for k, v in ev.items() if k != "rows"},
               "criteria": B.criteria(ev, nev), "contrasts_model": B.contrast_summary(B.contrast_points(pol, val_all)),
               "contrasts_ref": B.contrast_summary(B.contrast_points(pol, val_all, use_ref=True))}
        if belief:
            res["belief_KL_bits"] = belief_kl(pol, val_all, B.Posteriors())
        json.dump(res, open(out / "rehearsal_results.json", "w"), indent=1)
        print("REHEARSAL", json.dumps(res["criteria"], default=str), flush=True); return
    nov = json.load(open(novelty))["files"]; results = {"best_val": best}
    if a.resume and (out / "test_results.json").exists():               # files finished before an interruption are kept
        results = json.load(open(out / "test_results.json"))
    for fn in TEST_FILES:
        if fn in results:
            print(f"test file {fn} already scored", flush=True); continue
        recs = B.load_records(data / fn)
        if a.smoke:
            recs = recs[:4]
        flags = nov[fn]["novel_by_line"][:len(recs)]
        if a.arm == "belief":
            results[fn] = {"belief_KL_bits": belief_kl(pol, recs, B.Posteriors())}
            json.dump(results, open(out / "test_results.json", "w"), indent=1); continue
        ev = B.evaluate(pol, recs); res = {k: v for k, v in ev.items() if k != "rows"}
        novel = [r for r, f in zip(recs, flags) if f]
        if fn == "v5_test.jsonl":
            nev = B.evaluate(pol, novel) if novel else None
            res["novel_subset"] = {k: v for k, v in nev.items() if k != "rows"} if nev else None
            res["criteria"] = B.criteria(ev, nev)
        if fn == "v5_test.jsonl":
            res["contrasts_model"] = B.contrast_summary(B.contrast_points(pol, recs))
            res["contrasts_ref"] = B.contrast_summary(B.contrast_points(pol, recs, use_ref=True))
            res["H2"] = B.h2_pairs(pol, recs)
            if belief:
                res["belief_KL_bits"] = belief_kl(pol, recs, B.Posteriors())
        results[fn] = res
        json.dump(results, open(out / "test_results.json", "w"), indent=1)
    key = "belief_KL_bits" if a.arm == "belief" else "eta_J"
    print("DONE", json.dumps({k: (v.get(key) if isinstance(v, dict) else v) for k, v in results.items()}), flush=True)


if __name__ == "__main__":
    main()
