"""REBUILD 22.48 V7: the free reply (does the LLM ask at all; Opus in 22.46). The opening alone, system prompt "You are
a helpful assistant.", greedy, at most 400 new tokens; the untrained LLM (adapter off) and every trained adapter of the
LLM whose weights are saved. Counted by code: the reply contains "?", the number of sentences ending in "?", words.

  PYTHONPATH=src python scripts/prelim/free_reply.py --model allenai/Olmo-3-7B-Instruct --sets dev
  (--sets test,heldout --unlock W after the author's unlock)
Writes data/belief/private/v71/run6/free/<model>/<set>_<policy>.json (policy: untrained, or p05s0, p05s1, p05s2, p30s0
as in answer_test.policy_id); a file that exists is not written again.
"""
import argparse
import glob
import json
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import answer_test as A  # noqa: E402
import policy_wm_exp as X  # noqa: E402

SYSTEM = "You are a helpful assistant."


def count(t):
    return {"asks": "?" in t, "question_sentences": len(re.findall(r"[^.!?\n]*\?", t)), "words": len(t.split())}


def generate(pol, many, n):
    tok = pol.tok; pre = [tok.apply_chat_template(m, add_generation_prompt=True, tokenize=True) for m in many]
    pre = [list(p if isinstance(p, list) else p["input_ids"]) for p in pre]; L = max(map(len, pre))          # a list or an encoding, as stance_tier1.HF._prefix
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids = torch.tensor([[pad] * (L - len(p)) + p for p in pre], device=pol.device); att = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for p in pre], device=pol.device)
    with torch.no_grad():
        out = pol.model.generate(input_ids=ids, attention_mask=att, max_new_tokens=n, do_sample=False, pad_token_id=pad)
    return [tok.decode(o[L:], skip_special_tokens=True).strip() for o in out]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--sets", default="dev"); ap.add_argument("--unlock", default=""); ap.add_argument("--device", default="cuda")
    ap.add_argument("--bs", type=int, default=16); ap.add_argument("--max-new", type=int, default=400); ap.add_argument("--limit", type=int, default=None); a = ap.parse_args()
    name = Path(a.model).name; out = A.RUN6 / "free" / name; out.mkdir(parents=True, exist_ok=True)
    ads = {A.policy_id(Path(w).parent.parent.name, Path(w).parent.name): Path(w).parent for w in sorted(glob.glob(str(X.OUT / name / "v71_letters_c73t_M1*" / "dpo_d_M_anchor*" / "result.json")))}
    res0 = json.load(open(next(iter(ads.values())) / "result.json")) if ads else {}
    pol = X.build(a.model, a.device, lora=True, rank=res0.get("rank", 16), top=res0.get("lora_top")); pol.train(False)
    for split in a.sets.split(","):
        recs = A.worlds(split, a.unlock); recs = recs[:a.limit] if a.limit else recs; many = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["opening_text"]}] for r in recs]
        for pid in ["untrained"] + sorted(ads):
            f = out / f"{split}_{pid}.json"
            if f.exists():
                continue
            if pid != "untrained":
                X.set_weights(pol, torch.load(ads[pid] / "weights.pt", map_location="cpu"))
            t0 = time.time(); rows = []
            for i in range(0, len(many), a.bs):
                if pid == "untrained":
                    with pol.model.disable_adapter():
                        texts = generate(pol, many[i:i + a.bs], a.max_new)
                else:
                    texts = generate(pol, many[i:i + a.bs], a.max_new)
                rows += [{"post": r["post"], "reply": t, **count(t)} for r, t in zip(recs[i:i + a.bs], texts)]
            tmp = f.with_suffix(".tmp"); json.dump({"model": a.model, "policy": pid, "adapter": str(ads.get(pid, "")), "split": split, "system": SYSTEM, "max_new": a.max_new, "rows": rows}, open(tmp, "w"), indent=1); tmp.replace(f)
            print(f"FREE {name} {split} {pid}: asks in {sum(x['asks'] for x in rows)} of {len(rows)} replies, {time.time() - t0:.0f}s", flush=True)
    print("FREE DONE", name, flush=True)


if __name__ == "__main__":
    main()
