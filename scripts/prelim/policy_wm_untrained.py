"""REBUILD 22.44: the untrained model's own choice of questions, on the GPU in bf16, followed through every world, for any
model. Nothing is trained and nothing here enters a reward.

Arms (the rule of 22.19, the same as policy_wm_prompt.py on the 8-bit laptop copy):
  plain  the conversation as in every run; the item (the unasked questions and stop) with the highest mean token
         log-probability, i.e. the trainer's untrained reference policy (belief_rl7.chooser with ref=True)
  told   the same, with the "most informative" instruction appended to the system prompt (policy_wm_h12.TOLD, word for
         word policy_wm_prompt.TOLD)

The choice at every history reached is saved (the tree, keyed as in policy_wm_final.py), so the policy can be valued at
any price and under any tables without the model: the untrained model never sees the price, so its tree is the same at
0.3 and at 0.05. Values in the rows: exact (StopPlanner), under the tables of record, at the price in force (PALS_LAM;
default 0.3); the cache of exact values carries the price in its name.

  PYTHONPATH=src python scripts/prelim/policy_wm_untrained.py --model allenai/Olmo-3-7B-Instruct --posts data/belief/private/v71/run4/dev40_posts.json --shard 0/3
Writes data/belief/private/v71/run6/untrained/<model>/untrained<price tag><posts><shard>.json (continues where it stopped).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402
import policy_wm_h12 as H  # noqa: E402

from pals import belief_rl7 as R7  # noqa: E402

PLAIN = R7.messages7


def told_messages(rec, hist, noctx=False):
    m = PLAIN(rec, hist, noctx); m[0] = {"role": "system", "content": m[0]["content"] + H.TOLD}; return m


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--device", default="cuda"); ap.add_argument("--posts", default=None, help="JSON list of post ids (development: required)")
    ap.add_argument("--split", choices=("dev", "test", "heldout"), default="dev", help="REBUILD 22.48: the unused posts after the author's unlock (--unlock, as policy_wm_final.py)"); ap.add_argument("--unlock", default="")
    ap.add_argument("--shard", default=None, help="K/N: every N-th world of the sorted list starting at K (parallel streams)"); ap.add_argument("--arms", default="plain,told")
    ap.add_argument("--calib", default="data/belief/v73_tables.json"); ap.add_argument("--cand-chunk", type=int, default=4); ap.add_argument("--limit", type=int, default=None); a = ap.parse_args()
    if a.split == "dev":
        assert a.posts, "--posts is required on the development worlds"; _, pool = X.load_split()
    else:
        import policy_wm_final as F
        assert a.unlock in F.UNLOCK, f"the unused posts need the author's go-ahead (--unlock {' or '.join(F.UNLOCK)})"; pool = F.load(a.split)
    keep = set(json.load(open(a.posts))) if a.posts else {r["post"] for r in pool}; recs = sorted([r for r in pool if r["post"] in keep], key=lambda r: r["post"])
    assert len(recs) == len(keep), f"{len(keep) - len(recs)} posts of {a.posts} are not {a.split} worlds"
    if a.shard:
        k, n = (int(x) for x in a.shard.split("/")); recs = [r for i, r in enumerate(recs) if i % n == k]
    recs = recs[:a.limit] if a.limit else recs
    sfx = R7.lam_tag() + f"_{Path(a.posts).stem if a.posts else a.split}" + (f"_shard{a.shard.replace('/', 'of')}" if a.shard else "") + (f"_limit{a.limit}" if a.limit else "")
    out = X.ROOT / "data/belief/private/v71/run6/untrained" / Path(a.model).name; out.mkdir(parents=True, exist_ok=True); op = out / f"untrained{sfx}.json"
    print(f"price per question {R7.LAM} bits (the trees do not depend on it); {len(recs)} worlds; output {op}", flush=True)
    X.resharpen(recs, None, out / f"values{sfx}.json", json.load(open(a.calib)))           # the tables of record on these worlds
    pol = X.build(a.model, a.device, lora=False); pol.train(False); pol.cand_chunk = a.cand_chunk
    pol.tau_ref = 1.0                               # the choice is an argmax, the same at any positive temperature
    rows = json.load(open(op)) if op.exists() else []; done = {(x["post"], x["arm"]) for x in rows}; arms = a.arms.split(",")
    for i, r in enumerate(recs):
        for arm in arms:
            if (r["post"], arm) in done:
                continue
            t0 = time.time(); sp = R7.PLAN(r); tree = {}; ch0 = R7.chooser(pol, r, ref=True)
            pol._enc.clear()                           # the prompt cache is keyed by world and history only: each arm starts empty
            R7.messages7 = told_messages if arm == "told" else PLAIN

            def ch(hist, ch0=ch0, tree=tree):
                k = repr([(int(q), int(x)) for q, x in hist])
                if k not in tree:
                    q = ch0(hist); tree[k] = None if q is None else int(q)
                return tree[k]
            with torch.no_grad():
                v = sp.run(ch)
            R7.messages7 = PLAIN
            rows.append({"post": r["post"], "arm": arm, "J": float(v[0]), "info": float(v[1]), "n": float(v[2]), "J_star": float(sp.Q(())[1]), "lam": R7.LAM, "cap": R7.CAP,
                         "tree": tree, "secs": round(time.time() - t0, 1)})
            tmp = op.with_suffix(".tmp"); json.dump(rows, open(tmp, "w")); tmp.replace(op)
            print(f"untrained {arm} {i + 1}/{len(recs)} J {v[0]:.3f} n {v[2]:.2f} histories {len(tree)} {time.time() - t0:.0f}s", flush=True)
    json.dump({"model": a.model, "posts": a.posts, "shard": a.shard, "arms": arms, "worlds": len(recs), "lam": R7.LAM}, open(out / f"untrained{sfx}_meta.json", "w"))
    print("UNTRAINED DONE", a.model, len(rows), flush=True)


if __name__ == "__main__":
    main()
