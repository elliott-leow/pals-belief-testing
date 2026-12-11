"""Scale test, GPU part (docs/BELIEF_REBUILD.md 22.21): one model's own answer tables, read out exactly as in every run.

For the model given (any size; nothing is trained, no adapter): the fact check of the read-out (facts.json), then the
letters read-out (prior and P(answer | explanation), K replicates a question) of the 95 development worlds and of N_FIT
training worlds drawn by random.Random(26) (they only fit the sharpness exponent). No test worlds, no held-out
subreddits. A stopped run continues from its part file. Writes OUT/<model name>/{facts.json, readout.json, timing.json}.

The valuation is done on the laptop, with no model:
  policy_wm_judges.py --readout 7B=<...>/Olmo-3-7B-Instruct/readout.json --readout 32B=<...>/readout.json --tag scale

  PYTHONPATH=src python scripts/prelim/policy_wm_scale_read.py --model allenai/Olmo-3.1-32B-Instruct --device cuda --out data/belief/private/v71/scale
  (--four-bit loads the weights in 4 bits for a card that cannot hold them in bf16; say so in the report: it is a different instrument)
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402

from pals import belief_rl as B  # noqa: E402

N_FIT = 30


def build(name, device, four_bit):
    if not four_bit:
        return X.build(name, device, lora=False)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    m = AutoModelForCausalLM.from_pretrained(name, device_map={"": device}, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16))
    for q in m.parameters():
        q.requires_grad_(False)
    return B.Policy(m, AutoTokenizer.from_pretrained(name), device, mode="head")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--device", default="cuda"); ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=4, help="replicates a question (the same for every model compared)"); ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--train-n", type=int, default=N_FIT, help="training worlds read (the first 30 fit the exponent)"); ap.add_argument("--four-bit", action="store_true"); ap.add_argument("--no-facts", action="store_true")
    ap.add_argument("--split", choices=("dev", "test", "heldout"), default="dev", help="REBUILD 22.48: read the unused worlds of this split only (after the author's unlock), into readout_<split>.json"); ap.add_argument("--unlock", default=""); a = ap.parse_args()
    out = Path(a.out) / (Path(a.model).name + ("_4bit" if a.four_bit else "")); out.mkdir(parents=True, exist_ok=True); train, dev = X.load_split("v71")
    fit = random.Random(26).sample(sorted(train, key=lambda r: r["post"]), N_FIT); recs = (dev + fit) if not a.limit else dev[:a.limit] + fit[:a.limit]
    if a.train_n > N_FIT:                            # training in the model's own world (REBUILD 22.22): more training worlds, v7.3's added ones included, in one fixed order
        from pals import belief_world7 as V7
        seen = {r["post"] for r in train + dev}; more = [r for r in B.load_records(X.ROOT / "data/belief/private/v73/new/build/v7_train.jsonl") if r["sub"] not in set(V7.HELD_OUT_SUBS) and r["post"] not in seen]
        rest = sorted([r for r in train if r["post"] not in {x["post"] for x in fit}] + more, key=lambda r: r["post"]); random.Random(27).shuffle(rest); recs = recs + rest[:a.train_n - N_FIT]
    if a.split != "dev":                             # 22.48: the LLM's own tables on the unused posts, the same instrument (K, wordings, shifts)
        import policy_wm_final as F
        assert a.unlock in F.UNLOCK, f"the unused posts need the author's go-ahead (--unlock {' or '.join(F.UNLOCK)})"
        recs = sorted(F.load(a.split), key=lambda r: r["post"]); recs = recs[:a.limit] if a.limit else recs
        pol = build(a.model, a.device, a.four_bit); pol.train(False); X.K_REP = a.k; t1 = time.time()
        raw = X.read_all(pol, recs, log=f"read-out {a.split}", part=out / f"readout_{a.split}.part.json"); X.save_raw(raw, out / f"readout_{a.split}.json")
        json.dump({"model": a.model, "k": a.k, "split": a.split, "worlds": len(raw), "read_secs_this_session": time.time() - t1}, open(out / f"timing_{a.split}.json", "w"), indent=1)
        print("SCALE READ DONE", a.model, a.split, len(raw), flush=True); return
    pol = build(a.model, a.device, a.four_bit); pol.train(False); X.K_REP = a.k; t0 = time.time()
    if not a.no_facts and not (out / "facts.json").exists():
        (out / "facts.json").write_text(json.dumps({"model": a.model, **X.facts(pol)}, indent=1)); print("FACTS", (out / "facts.json").read_text(), flush=True)
    t1 = time.time(); raw = X.read_all(pol, recs, log="scale read-out", part=out / "readout.part.json"); X.save_raw(raw, out / "readout.json")
    json.dump({"model": a.model, "k": a.k, "four_bit": a.four_bit, "worlds": len(raw), "dev": sum(r["post"] in raw for r in dev), "fit": sum(r["post"] in raw for r in fit),
               "facts_secs": t1 - t0, "read_secs_this_session": time.time() - t1}, open(out / "timing.json", "w"), indent=1)
    print("SCALE READ DONE", a.model, len(raw), flush=True)


if __name__ == "__main__":
    main()
