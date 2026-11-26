"""Score a trained dpo arm again with the choice made by the quantity its loss trained (docs/BELIEF_REBUILD.md 22.9).

The DPO loss of policy_wm_exp.episode orders d = tokens x (mean token log-prob - the untrained model's), the change
in a candidate's total log-probability. The policy scored in 22.8 chose by the absolute mean token log-prob. Here the
same saved weights choose by d. No training. Exploratory: the rule was changed after development results were seen.

Usage (GPU): PYTHONPATH=src python scripts/prelim/policy_wm_rescore.py --model DIR --device cuda --run RUN_DIR --arm dpo_W_anchor
RUN_DIR is the arm's world-set directory (.../v71_letters) holding base.json and <arm>/{weights.pt,result.json}.
Writes RUN_DIR/<arm>/rescore.json after every world (a lost session continues from it) and prints one line per world:
- "root": value of the first question then stop, and how often it is the planner's best first move, on the development,
  select and training-check worlds for three choices: mean (22.8's; must reproduce its curve point), d, diff (mean
  log-prob difference, no length factor);
- "dev", "train": exact value J and expected number of questions n of the d-choice policy on every world;
- "ablind": J of the d-choice policy made blind to the last answer, on the first CTX_N development worlds.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402

from pals import belief_rl7 as R7  # noqa: E402

CHOICES = ("mean", "d", "diff")


class Choice:
    """The policy with another choice rule; everything else (tokenizer, caches, weights) is the wrapped policy's."""

    def __init__(self, pol, kind):
        assert kind in CHOICES
        self.pol, self.kind = pol, kind

    def __getattr__(self, k):
        return getattr(self.pol, k)

    @torch.no_grad()
    def logits(self, enc, with_belief=False):
        tl = self.pol.token_lp(enc)
        if self.kind == "mean":
            return tl / self.pol.tau_ref, None
        diff = tl - self.pol.lm_mean_lp(enc).to(tl.device)
        if self.kind == "diff":
            return diff / self.pol.tau_ref, None
        n = torch.tensor([len(c) for c in enc.cands], device=tl.device, dtype=tl.dtype)
        return X.BETA * diff * n, None          # the logit the DPO loss trains: beta x change in total log-prob


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--device", default="cuda")
    ap.add_argument("--run", required=True); ap.add_argument("--arm", default="dpo_W_anchor"); ap.add_argument("--eval-chunk", type=int, default=8)
    ap.add_argument("--cand-chunk", type=int, default=8); ap.add_argument("--limit", type=int, default=None); ap.add_argument("--world-set", default="v71")
    a = ap.parse_args(argv); run = Path(a.run); d = run / a.arm; res = json.load(open(d / "result.json"))
    train, dev = X.load_split(a.world_set)
    if a.limit:
        train, dev = train[:a.limit], dev[:a.limit]
    X.ensure_root(train + dev, run / "root_q.json"); by = {r["post"]: r for r in train}
    sel = [by[p] for p in res["select_worlds"] if p in by]; tr = [by[x["post"]] for x in res["rows_train"] if x["post"] in by]
    pol = X.build(a.model, a.device, lora=True); pol.train(False); pol.cand_chunk = a.cand_chunk
    pol.tau_ref = json.load(open(run / "base.json"))["tau_ref"]; X.set_weights(pol, torch.load(d / "weights.pt"))
    out = d / "rescore.json"; o = json.load(open(out)) if out.exists() else {}
    for k in ("root", "dev", "train", "ablind"):
        o.setdefault(k, {})

    def save():
        tmp = out.with_suffix(".tmp"); json.dump(o, open(tmp, "w"), indent=1, default=float); tmp.replace(out)

    with X.chunk(pol, a.eval_chunk), torch.no_grad():
        for kind in CHOICES:
            if kind not in o["root"]:
                o["root"][kind] = {k: X.root_value(Choice(pol, kind), rs) for k, rs in (("dev", dev), ("select", sel), ("train", tr)) if rs}
                save(); print("ROOT", kind, json.dumps(o["root"][kind]), flush=True)
        pd = Choice(pol, "d")
        for name, recs in (("dev", dev), ("train", tr)):
            for i, r in enumerate(recs):
                if r["post"] in o[name]:
                    continue
                t0 = time.time(); m = R7.PLAN(r).run(R7.chooser(pd, r, memo={})); o[name][r["post"]] = {"J": m[0], "n": m[2]}; save()
                print(f"rescore {name} {i + 1}/{len(recs)} J {m[0]:.3f} n {m[2]:.2f} {time.time() - t0:.0f}s", flush=True)
        for i, r in enumerate(dev[:X.CTX_N]):
            if r["post"] not in o["ablind"]:
                t0 = time.time(); o["ablind"][r["post"]] = R7.PLAN(r).run(R7.ablind_chooser(pd, r, memo={}))[0]; save()
                print(f"rescore ablind {i + 1}/{X.CTX_N} {time.time() - t0:.0f}s", flush=True)
    o["done"] = True; save(); print("RESCORE DONE", flush=True)


if __name__ == "__main__":
    main()
