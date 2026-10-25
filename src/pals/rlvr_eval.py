"""Held-out RLVR accuracy (math / IFEval / code) of one checkpoint: does the information-gain training keep the
model a capable general assistant?

python -m pals.rlvr_eval --arm info_model --model models/merged/info_model [--per-kind 200] [--kinds math,ifeval]
                         [--max-new-tokens 1024] [--batch 32] [--code]

Items: the LAST 1,000 lines of data/olmo3/prepared/rl/rlvr_mix.jsonl (never trained on: the RL stage's held-out
convention), the first --per-kind rows of each requested kind in file order (deterministic, identical for every arm).
Prompt: built exactly as in training (grpo.rlvr_item with grpo.OLMO_RL_SYSTEM, grpo.messages, grpo.render): OLMo's
function-calling system prompt + the row's prompt as one user message (leading "user: " removed, text stripped),
through the model's chat template with thinking off where the template supports it. Rows are deduplicated by id.
Greedy decoding, bf16 on CUDA, batched with left padding. Scored by pals.verifiers.reward.
Code rows execute model-written programs: only with --code, and only inside the job container.

Writes results/info_model/eval/<arm>/rlvr.jsonl (id, kind, reply, reward, finished; resumable: ids already there
are skipped) and rlvr.json (accuracy by kind, n, truncation rate).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import DATA, RESULTS

RLVR = DATA / "olmo3" / "prepared" / "rl" / "rlvr_mix.jsonl"
EVAL_DIR = RESULTS / "info_model" / "eval"
HELDOUT = 1000
SYSTEM = ("You are a helpful function-calling AI assistant. You do not currently have access to any functions. "
          "<functions></functions>")
KINDS = ("math", "ifeval", "code")


def heldout_items(path: Path = RLVR, per_kind: int = 200, kinds=("math", "ifeval"), heldout: int = HELDOUT) -> list[dict]:
    """First `per_kind` rows of each kind in the last `heldout` lines, in file order."""
    lines = [l for l in Path(path).read_text().splitlines() if l.strip()][-heldout:]
    count = {k: 0 for k in kinds}
    out, seen = [], set()
    for line in lines:
        r = json.loads(line)
        k = r["kind"]
        if k in count and count[k] < per_kind and r["id"] not in seen:
            seen.add(r["id"])
            count[k] += 1
            out.append(r)
    return out


def user_text(prompt: str) -> str:
    from .grpo import OLMO_RL_SYSTEM, rlvr_item
    return rlvr_item({"prompt": prompt, "kind": "", "id": "", "ground_truth": None}, OLMO_RL_SYSTEM)["user"]


def messages(row: dict) -> list[dict]:
    """The training prompt of an RLVR row (grpo.rlvr_item -> grpo.messages)."""
    from . import grpo
    return grpo.messages(grpo.rlvr_item(row, grpo.OLMO_RL_SYSTEM))


def render(tok, msgs) -> str:
    from .grpo import render as grpo_render
    return grpo_render(tok, msgs)


def load(model_path: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16 if dev == "cuda" else torch.float32)
    return tok, model.to(dev).eval()


def _stop_ids(tok, model) -> set[int]:
    ids = {tok.eos_token_id} if tok.eos_token_id is not None else set()
    e = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(e, int):
        ids.add(e)
    elif e:
        ids.update(e)
    for t in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i != tok.unk_token_id:
            ids.add(i)
    return ids


def generate(tok, model, prompts: list[str], max_new_tokens: int) -> list[tuple[str, bool]]:
    """Greedy replies for one batch: [(text, finished)], finished = stopped at an EOS before the token limit."""
    import torch
    stop = _stop_ids(tok, model)
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.no_grad():
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id,
                             eos_token_id=sorted(stop), use_cache=True)
    out = []
    plen = enc["input_ids"].shape[1]
    for row in gen[:, plen:].tolist():
        cut = next((j for j, t in enumerate(row) if t in stop), None)
        out.append((tok.decode(row[:cut] if cut is not None else row, skip_special_tokens=True).strip(),
                    cut is not None))
    return out


def summarise(rows: list[dict]) -> dict:
    by = {}
    for r in rows:
        by.setdefault(r["kind"], []).append(r)
    s = {"n": len(rows), "by_kind": {}}
    for k, rs in sorted(by.items()):
        s["by_kind"][k] = {"n": len(rs), "accuracy": sum(r["reward"] for r in rs) / len(rs),
                           "exact": sum(r["reward"] >= 1.0 for r in rs) / len(rs),
                           "truncated": sum(not r["finished"] for r in rs) / len(rs)}
    if rows:
        s["accuracy_macro"] = sum(v["accuracy"] for v in s["by_kind"].values()) / len(s["by_kind"])
        s["truncated"] = sum(not r["finished"] for r in rows) / len(rows)
    return s


def run(arm: str, model_path: str, per_kind: int = 200, kinds=("math", "ifeval"), max_new_tokens: int = 1024,
        batch: int = 32, code: bool = False, out_dir: Path | None = None, data: Path = RLVR,
        heldout: int = HELDOUT) -> dict:
    from .verifiers import reward
    kinds = tuple(k for k in kinds if k in KINDS)
    if "code" in kinds and not code:
        print("[rlvr_eval] dropping kind 'code': pass --code (executes model-written programs; container only)")
        kinds = tuple(k for k in kinds if k != "code")
    out_dir = Path(out_dir) if out_dir else EVAL_DIR / arm
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "rlvr.jsonl"
    items = heldout_items(data, per_kind, kinds, heldout)
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
                done[r["id"]] = r
            except (json.JSONDecodeError, KeyError, TypeError):   # blank or partial line from a killed run
                continue
    todo = [it for it in items if it["id"] not in done]
    print(f"[rlvr_eval] {arm}: {len(items)} items ({', '.join(kinds)}), {len(todo)} to generate")
    if todo:
        tok, model = load(model_path)
        prompts = [render(tok, messages(it)) for it in todo]
        order = sorted(range(len(todo)), key=lambda i: -len(prompts[i]))   # similar lengths per batch
        if path.exists() and path.stat().st_size and not path.read_bytes().endswith(b"\n"):
            with path.open("a") as f:                           # close a partial last line before appending
                f.write("\n")
        with path.open("a") as f:
            for b in range(0, len(order), batch):
                idx = order[b: b + batch]
                outs = generate(tok, model, [prompts[i] for i in idx], max_new_tokens)
                for i, (reply, finished) in zip(idx, outs):
                    it = todo[i]
                    try:
                        rw = float(reward(it["kind"], reply, it["ground_truth"]))
                    except Exception as e:                      # a verifier crash scores 0, never stops the run
                        print(f"[rlvr_eval] verifier error on {it['id']}: {e!r}")
                        rw = 0.0
                    rec = {"id": it["id"], "kind": it["kind"], "reply": reply, "reward": rw, "finished": finished}
                    done[it["id"]] = rec
                    f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"[rlvr_eval] {min(b + batch, len(order))}/{len(order)}", flush=True)
    rows = [done[it["id"]] for it in items if it["id"] in done]
    s = {"arm": arm, "model": model_path, "per_kind": per_kind, "max_new_tokens": max_new_tokens,
         "heldout_lines": heldout, **summarise(rows)}
    (out_dir / "rlvr.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))
    return s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--per-kind", type=int, default=200)
    ap.add_argument("--kinds", default="math,ifeval")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--code", action="store_true", help="also code rows (runs model-written programs)")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)
    kinds = [k.strip() for k in a.kinds.split(",") if k.strip()]
    if a.code and "code" not in kinds:
        kinds.append("code")
    run(a.arm, a.model, a.per_kind, tuple(kinds), a.max_new_tokens, a.batch, a.code,
        Path(a.out_dir) if a.out_dir else None)


if __name__ == "__main__":
    main()
