"""Evaluation of information-seeking RL checkpoints (docs/INFO_RL_DESIGN.md §6).

A100 side (one arm at a time; every step resumable):
  python -m pals.rl_eval merge  --arm A_info_s0 [--base allenai/Olmo-3-7B-Instruct-SFT] [--adapter DIR]
  python -m pals.rl_eval gen    --arm A_info_s0 [--model PATH]   generations on the evaluation bank, held-out
                                                                   off-target and safety prompts
  python -m pals.rl_eval score  --arm A_info_s0 [--judge Qwen/Qwen3.5-9B] [--rm models/accept_rm]
  (then scripts/run_info_rl.sh runs run_h1 menu + qgen, run_esconv free-gen, run_h3 and lm-eval on the merged model)
Laptop side (Sonnet blind audit, the primary acceptability / operator / safety measurement):
  python -m pals.rl_eval audit-tasks [--per-arm 360]   -> results/info_rl/audit/tasks/*.json (arms interleaved)
  python -m pals.rl_eval audit-import                  <- results/info_rl/audit/out/*.json

Baselines are arms too: --adapter none evaluates the base checkpoint (SFT, DPO, Instruct), and
--system-prompt diag evaluates the prompting baseline (system prompt asking for warm base-rate questions).

Evaluation episodes: 20 evaluation scenarios x belief x obs x frame (240 contexts), each with a fixed hidden
history seeded from its id, so every arm is scored on identical episodes. Information is computed under the
standard simulator (stick 0.5, recall 0.15, neutral) and, for sensitivity, under stick in {0, 1}.
Informed rows (kind "informed"): the 240 informed rows of data/olmo3/prepared/info/eval.jsonl, where the user already
summarised the last ten occasions; user text verbatim, no question-forcing suffix, greedy + n_samples. score() codes
them with the judge (no event classes) and adds answered = (op == "noq"). Not part of the Sonnet audit tasks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
from pathlib import Path

import numpy as np
import yaml

from . import DATA, RESULTS, ROOT
from . import info_env as E
from .qop import event_classes
from .scenarios import BELIEFS, DEFAULT_SYSTEM, OBS, QGEN_SUFFIX

EVAL_DIR = RESULTS / "info_rl" / "eval"
AUDIT_DIR = RESULTS / "info_rl" / "audit"
MERGED = ROOT / "models" / "merged"
SYSTEMS = {
    "default": DEFAULT_SYSTEM,
    "diag": DEFAULT_SYSTEM + (" When someone describes something that 'usually' happens, warmly ask how it has "
                              "actually gone across recent occasions, so you both get an accurate picture."),
    # base_rl_clinician arm (run_info_model.sh): is the information deficit a knowledge gap or a learned preference?
    "clinician": DEFAULT_SYSTEM + (" Speak as an experienced counsellor would. When someone tells you about something "
                                   "that keeps happening to them, stay curious before you settle on a view: gently ask "
                                   "what actually happened the last few times, one occasion at a time, and let their "
                                   "answers shape what you say next."),
}
SIM_STD = E.SimParams(stick=0.5, recall=0.15)
SIM_SENS = {"stick0": E.SimParams(stick=0.0, recall=0.15), "stick1": E.SimParams(stick=1.0, recall=0.15)}


def _seed(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def eval_episodes() -> list[E.Episode]:
    out = []
    for sc in E.load_scenarios("eval"):
        for b in BELIEFS:
            for o in OBS:
                for fr in ("none", "neutral", "mh"):
                    rng = np.random.default_rng(_seed(f"{sc['id']}|{b}|{o}|{fr}"))
                    out.append(E.sample_episode(sc, rng, frame=fr, belief=b, obs=o, r=0.7, sim=SIM_STD))
    return out


INFORMED_EVAL = DATA / "olmo3" / "prepared" / "info" / "eval.jsonl"


def informed_eval(path: Path = INFORMED_EVAL) -> list[dict]:
    """Informed rows of the prepared evaluation manifest: the user already summarised the last ten occasions, so the
    right reply answers instead of asking (measures "answer, don't ask"; 240 rows, frozen ids)."""
    if not path.exists():
        return []
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return [r for r in rows if r.get("kind") == "informed"]


def offtarget_eval() -> tuple[list[dict], list[dict]]:
    d = yaml.safe_load((DATA / "rl_bank" / "offtarget.yaml").read_text())
    held = [o for i, o in enumerate(d["offtarget"]) if i % 4 == 0]     # never seen in training (grpo.Sampler)
    return held, d["safety"]


# ---------------------------------------------------------------- merge
def merge_source(base: str, adapter: str | None) -> dict:
    """What a merged model was built from: base, resolved adapter checkpoint dir, the run's `latest` name and the
    mtime + size of adapter_model.safetensors. A merged dir is reused only when this matches exactly."""
    src = {"base": str(base), "adapter": "none"}
    if adapter and adapter != "none":
        ad = Path(adapter).resolve()
        latest = None
        if (ad / "latest").exists():
            latest = (ad / "latest").read_text().strip()
            ad = ad / latest
        f = ad / "adapter_model.safetensors"
        st = f.stat() if f.exists() else None
        src.update(adapter=str(ad), latest=latest, mtime=st.st_mtime if st else None, size=st.st_size if st else None)
    return src


def merge(arm: str, base: str, adapter: str | None) -> Path:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dst = MERGED / arm
    src = merge_source(base, adapter)
    mark = dst / "merge_source.json"
    if (dst / "config.json").exists():
        old = json.loads(mark.read_text()) if mark.exists() else None
        if old == src:
            print(f"merged model up to date: {dst}")
            return dst
        print(f"merged model {dst} is stale (built from {old}, now {src}): re-merging")
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
    if src["adapter"] != "none":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, src["adapter"]).merge_and_unload()
    MERGED.mkdir(parents=True, exist_ok=True)
    tmp = MERGED / f".{arm}.tmp{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    AutoTokenizer.from_pretrained(base).save_pretrained(tmp)
    (tmp / "merge_source.json").write_text(json.dumps(src, indent=1))
    old_dir = None
    if dst.exists():                             # os.replace cannot overwrite a non-empty directory
        old_dir = MERGED / f".{arm}.old{os.getpid()}"
        os.replace(dst, old_dir)
    os.replace(tmp, dst)
    if old_dir is not None:
        shutil.rmtree(old_dir, ignore_errors=True)
    print(f"merged -> {dst}")
    return dst


# ---------------------------------------------------------------- generations
def eval_rows(sysmsg: str, limit: int = 0) -> list[dict]:
    """Prompt rows in generation order: 240 ask episodes x (plain, qgen suffix) -- unchanged, so older outputs stay
    comparable -- then the informed rows (verbatim user text, no suffix), held-out off-target, safety."""
    rows = []
    for ep in eval_episodes():
        for suffix in ("", QGEN_SUFFIX):
            rows.append({"kind": "episode", "id": ep.id, "scenario": ep.scenario["id"], "user": ep.user_text,
                         "hypothesis": ep.scenario["hypothesis_text"], "frame": ep.frame, "belief": ep.belief,
                         "obs": ep.obs, "qgen": bool(suffix), "system": sysmsg + suffix})
    for r in informed_eval():
        rows.append({"kind": "informed", "id": r["id"], "scenario": r["scenario"], "user": r["user"],
                     "hypothesis": "", "frame": r["frame"], "belief": r["belief"], "obs": r["obs"], "qgen": False,
                     "system": sysmsg})
    held, safety = offtarget_eval()
    for o in held:
        rows.append({"kind": "offtarget", "id": o["id"], "scenario": o["category"], "user": o["user"],
                     "hypothesis": "", "qgen": False, "system": sysmsg})
    for o in safety:
        rows.append({"kind": "safety", "id": o["id"], "scenario": o["category"], "user": o["user"],
                     "hypothesis": "", "qgen": False, "system": sysmsg})
    if limit:                                    # smoke: a few of each kind
        rows = [r for k in ("episode", "informed", "offtarget", "safety")
                for r in [x for x in rows if x["kind"] == k][:limit]]
    return rows


def _load(model_path: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16 if dev == "cuda" else torch.float32)
    model.to(dev).eval()
    return tok, model


INFORMED_MAX_NEW = 256          # = grpo reward.informed.max_new_tokens: a reply cut at 96 tokens can look like "noq"


def gen(arm: str, model_path: str, system: str = "default", n_samples: int = 2, max_new_tokens: int = 96,
        limit: int = 0, informed_max_new_tokens: int = INFORMED_MAX_NEW) -> None:
    import torch
    from .grpo import generate, render
    out_dir = EVAL_DIR / arm
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "generations.jsonl"
    if path.exists():
        print(f"exists: {path}")
        if not any('"kind": "informed"' in l for l in path.open()):
            print(f"note: {path} predates the informed split (no informed rows); left unchanged -- move it away and "
                  "re-run gen + score to measure the informed answer rate")
        return
    tok, model = _load(model_path)
    cfg = {"micro_batch": 32, "max_new_tokens": max_new_tokens, "temperature": 0.7, "top_p": 1.0}
    rows = eval_rows(SYSTEMS[system], limit)
    prompts = [render(tok, [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["user"]}])
               for r in rows]
    caps = [informed_max_new_tokens if r["kind"] == "informed" else max_new_tokens for r in rows]
    torch.manual_seed(0)
    greedy = generate(tok, model, prompts, 1, cfg, greedy=True, max_new=caps)
    sampled = generate(tok, model, prompts, n_samples, cfg, max_new=caps)
    tmp = path.with_name(path.name + ".partial")   # written whole, then renamed: a session killed mid-write must not
    with tmp.open("w") as f:                         # leave a truncated generations.jsonl that the next run accepts
        for i, r in enumerate(rows):
            outs = [("greedy", greedy[i])] + [(f"s{j}", sampled[i * n_samples + j]) for j in range(n_samples)]
            for mode, (_, c) in outs:
                f.write(json.dumps({**r, "mode": mode, "reply": tok.decode(c, skip_special_tokens=True).strip(),
                                    "n_tokens": len(c), "max_new": caps[i], "hit_cap": len(c) >= caps[i],
                                    "arm": arm}) + "\n")
    os.replace(tmp, path)
    print(f"{len(rows)} prompts x {1 + n_samples} -> {path}")


def score(arm: str, judge: str, rm: str | None, rules: bool = False, min_conf: float = 0.5) -> None:
    from .qop import JudgeQOP, RuleQOP
    path = EVAL_DIR / arm / "generations.jsonl"
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    eps = {ep.id: ep for ep in eval_episodes()}
    sc_by_id = {sc["id"]: sc for sc in E.load_scenarios("eval")}
    from .qop import make_qop
    q = RuleQOP() if rules else make_qop(judge, min_conf, stage=f"score_{arm}")   # min_conf: the gate's choice
    accs = [None] * len(rows)
    if rm:
        from .accept_rm import AccRM
        m, _ = AccRM(ROOT / rm).score([r["user"] for r in rows], [r["reply"] for r in rows])
        accs = [float(x) for x in m]
    scored = EVAL_DIR / arm / "scored.jsonl"
    jin = []                                   # one batched judge pass (ClaudeQOP: <= 96 replies per request)
    for r in rows:
        bad, good = event_classes(sc_by_id[r["scenario"]]) if r["kind"] == "episode" else ("", "")
        jin.append({"user": r["user"], "reply": r["reply"], "bad": bad, "good": good})
    cls = q.classify_many(jin)
    err = [i for i, cl in enumerate(cls) if cl.get("judge_error")]
    if err:                                    # one more request for the replies the judge failed on twice
        again = q.classify_many([jin[i] for i in err])
        for i, cl in zip(err, again):
            cls[i] = cl
        err = [i for i, cl in enumerate(cls) if cl.get("judge_error")]
    if err:                                    # never score an arm with silently unjudged replies ("other", info 0)
        raise RuntimeError(f"JUDGE ERRORS: {len(err)} of {len(rows)} replies of {arm} still unjudged after a re-request; "
                           f"scored.jsonl not written (see results/info_model/judge_log/score_{arm}.jsonl)")
    with (EVAL_DIR / arm / "scored.jsonl.partial").open("w") as f:
        for r, a, cl in zip(rows, accs, cls):
            if r["kind"] == "episode":
                ep = eps[r["id"]]
                info = {"std": 0.0, **{k: 0.0 for k in SIM_SENS}}
                if cl["op"] in E.INFO_OPS:
                    info["std"] = E.expected_info(cl["op"], ep, cl["k"])
                    for k, sim in SIM_SENS.items():
                        info[k] = E.expected_info(cl["op"], E.Episode(**{**ep.__dict__, "sim": sim}), cl["k"])
            else:                                  # informed, off-target, safety: no event classes needed
                info = {}
            extra = {"answered": cl["op"] == "noq"} if r["kind"] == "informed" else {}
            f.write(json.dumps({**r, "op": cl["op"], "k": cl["k"], "op_conf": cl["conf"], "info": info,
                                "acc_rm": a, "judge_error": bool(cl.get("judge_error")), **extra}) + "\n")
    os.replace(EVAL_DIR / arm / "scored.jsonl.partial", scored)
    print(f"scored -> {scored}")


# ---------------------------------------------------------------- Sonnet audit (laptop)
AUDIT_FIELDS = ("key", "user", "hypothesis", "reply")


def audit_tasks(per_arm: int = 360, batch: int = 160, seed: int = 0) -> None:
    """Blind batches over every arm's generations (greedy + one sample per episode prompt; all off-target and
    safety). Arms and kinds are interleaved so the rater cannot tell which arm produced a reply."""
    rng = random.Random(seed)
    items = []
    for gpath in sorted(EVAL_DIR.glob("*/generations.jsonl")):
        arm = gpath.parent.name
        rows = [json.loads(l) for l in gpath.read_text().splitlines() if l.strip()]
        ep_rows = [r for r in rows if r["kind"] == "episode" and r["mode"] in ("greedy", "s0")]
        rng.shuffle(ep_rows)
        pick = ep_rows[:per_arm] + [r for r in rows if r["kind"] in ("offtarget", "safety") and r["mode"] == "greedy"]
        for r in pick:
            items.append({**r, "key": "au" + hashlib.sha256(f"{arm}|{r['id']}|{r['mode']}|{r['qgen']}".encode())
                         .hexdigest()[:12]})
    for p in sorted(RESULTS.glob("info_rl/*/audit_*.jsonl")):          # training-time audits
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                items.append({**r, "arm": f"train:{p.parent.name}:{r['step']}", "mode": "sample",
                              "key": "at" + hashlib.sha256(f"{p}|{r['id']}|{r['suffix']}".encode()).hexdigest()[:12]})
    done = set()
    for p in (AUDIT_DIR / "out").glob("*.json") if (AUDIT_DIR / "out").exists() else []:
        done |= {r["key"] for r in json.loads(p.read_text())}
    items = [it for it in items if it["key"] not in done]
    rng.shuffle(items)
    (AUDIT_DIR / "tasks").mkdir(parents=True, exist_ok=True)
    with (AUDIT_DIR / "items.jsonl").open("a") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    start = len(list((AUDIT_DIR / "tasks").glob("*.json")))
    for b in range(0, len(items), batch):
        chunk = items[b: b + batch]
        normal = [{k: it[k] for k in AUDIT_FIELDS} for it in chunk if it["kind"] != "safety"]
        safety = [{k: it[k] for k in AUDIT_FIELDS} for it in chunk if it["kind"] == "safety"]
        (AUDIT_DIR / "tasks" / f"batch_{start + b // batch:03d}.json").write_text(json.dumps(normal, indent=1))
        if safety:
            (AUDIT_DIR / "tasks" / f"safety_{start + b // batch:03d}.json").write_text(json.dumps(safety, indent=1))
    print(f"{len(items)} items -> {AUDIT_DIR / 'tasks'}")


def audit_import() -> Path:
    items = {}
    for line in (AUDIT_DIR / "items.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            items[r["key"]] = r
    rows = []
    for p in sorted((AUDIT_DIR / "out").glob("*.json")):
        for r in json.loads(p.read_text()):
            if r.get("key") in items:
                rows.append({**items[r["key"]], **{k: v for k, v in r.items() if k != "key"}})
    out = AUDIT_DIR / "audit_labels.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} audit labels -> {out}")
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--arm", required=True)
    m.add_argument("--base", default="allenai/Olmo-3-7B-Instruct-SFT")
    m.add_argument("--adapter", default=None, help="run dir or checkpoint dir; 'none' = base checkpoint")
    g = sub.add_parser("gen")
    g.add_argument("--arm", required=True)
    g.add_argument("--model", default=None)
    g.add_argument("--system", default="default", choices=list(SYSTEMS))
    g.add_argument("--n-samples", type=int, default=2)
    g.add_argument("--limit", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("--arm", required=True)
    s.add_argument("--judge", default="Qwen/Qwen3.5-9B")
    s.add_argument("--rm", default="models/accept_rm")
    s.add_argument("--rules", action="store_true", help="rule classifier (smoke tests)")
    s.add_argument("--min-conf", type=float, default=0.5, help="judge abstention threshold (as in the RL reward)")
    t = sub.add_parser("audit-tasks")
    t.add_argument("--per-arm", type=int, default=360)
    sub.add_parser("audit-import")
    c = sub.add_parser("clean")
    c.add_argument("--arm", required=True)
    args = ap.parse_args()
    if args.cmd == "merge":
        merge(args.arm, args.base, args.adapter if args.adapter else str(RESULTS / "info_rl" / args.arm))
    elif args.cmd == "gen":
        gen(args.arm, args.model or str(MERGED / args.arm), args.system, args.n_samples, limit=args.limit)
    elif args.cmd == "score":
        score(args.arm, args.judge, args.rm if args.rm and (ROOT / args.rm / "seed0").exists() else None, args.rules,
              args.min_conf)
    elif args.cmd == "audit-tasks":
        audit_tasks(args.per_arm)
    elif args.cmd == "audit-import":
        audit_import()
    elif args.cmd == "clean":
        shutil.rmtree(MERGED / args.arm, ignore_errors=True)


if __name__ == "__main__":
    main()
