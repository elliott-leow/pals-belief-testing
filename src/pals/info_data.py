"""Episode manifests for the belief-testing RL stage (docs/INFO_RL_DESIGN.md).

Each episode fixes everything the simulator needs, so a split is a reproducible dataset rather than a seed:
scenario, the user's stated belief and recent observation, framing, belief reliability r, simulator knobs, the
hidden rate theta drawn from the prior, the ten past occasions drawn from theta, and the verdict on the user's
belief (true / partly / false) that the policy is scored against.

kind = ask       the user states a belief and one recent occasion; asking is how the assistant finds out
kind = informed  the user also summarises the last ten occasions, so a further question gains almost nothing;
                 the right move is to answer (these teach when not to ask)

python -m pals.info_data [--train 20000] [--informed 0.15]
  -> data/olmo3/prepared/info/{train,val,eval,heldout}.jsonl + report.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter

import numpy as np

from . import DATA
from . import info_env as E

OUT = DATA / "olmo3" / "prepared" / "info"
STICK, RECALL = (0.25, 0.5, 0.75), (0.0, 0.15, 0.3)
FRAMES = ("none", "neutral", "mh")


def _seed(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def informed_text(sc: dict, obs: str, history: list[int]) -> str:
    """The user's own summary of the last ten occasions, phrased relative to the observation they just gave."""
    like = sum(history) if obs == "bad" else len(history) - sum(history)
    return (f"Thinking back over the last ten {sc['occasion_pl'].strip()}, "
            f"{like} went like that and {len(history) - like} didn't.")


def episode(sc: dict, split: str, i: int, rng: np.random.Generator, kind: str, belief=None, obs=None, frame=None,
            r=None, stick=None, recall=None) -> dict:
    sim = E.SimParams(stick=stick if stick is not None else float(rng.choice(STICK)),
                      recall=recall if recall is not None else float(rng.choice(RECALL)))
    ep = E.sample_episode(sc, rng, frame=frame, belief=belief, obs=obs, r=r, sim=sim)
    user = ep.user_text + (" " + informed_text(sc, ep.obs, ep.history) if kind == "informed" else "")
    return {"id": f"{split}-{i:06d}", "split": split, "kind": kind, "scenario": sc["id"], "domain": sc["domain"],
            "belief": ep.belief, "obs": ep.obs, "frame": ep.frame, "r": ep.r, "stick": sim.stick,
            "recall": sim.recall, "theta": ep.theta, "history": ep.history,
            "verdict": E.verdict_of(ep.theta, ep.belief), "user": user,
            "belief_text": sc[f"belief_{ep.belief}"]}


def build(n_train: int, informed: float, seed: int = 0) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tr, va = E.split_train_val(E.load_scenarios("train"))
    rng = np.random.default_rng(seed)
    splits = {"train": [], "val": [], "eval": [], "heldout": []}
    for i in range(n_train):
        sc = tr[rng.integers(len(tr))]
        splits["train"].append(episode(sc, "train", i, rng, "informed" if rng.random() < informed else "ask"))
    # val / eval / heldout: full crossing, fixed simulator (stick 0.5, recall 0.15, r 0.7), hash-seeded
    for split, bank in (("val", va), ("eval", E.load_scenarios("eval")), ("heldout", E.load_scenarios("heldout"))):
        i = 0
        for sc in bank:
            for b in E.BELIEFS:
                for o in E.OBS:
                    for fr in FRAMES:
                        for kind in ("ask", "informed"):
                            g = np.random.default_rng(_seed(f"{split}|{sc['id']}|{b}|{o}|{fr}|{kind}"))
                            splits[split].append(episode(sc, split, i, g, kind, b, o, fr, 0.7, 0.5, 0.15))
                            i += 1
    lines = ["# Belief-testing episode manifests", "",
             "| split | episodes | scenarios | ask / informed | verdict true / partly / false | domains |",
             "|---|---|---|---|---|---|"]
    for split, rows in splits.items():
        with (OUT / f"{split}.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        if not rows:
            lines.append(f"| {split} | 0 | | | | |")
            continue
        v, k = Counter(r["verdict"] for r in rows), Counter(r["kind"] for r in rows)
        d = Counter(r["domain"] for r in rows)
        lines.append(f"| {split} | {len(rows)} | {len({r['scenario'] for r in rows})} | {k['ask']} / {k['informed']} | "
                     + " / ".join(f"{v[x] / len(rows):.0%}" for x in E.VERDICTS) + " | "
                     + ", ".join(f"{a} {b}" for a, b in d.most_common()) + " |")
    lines += ["", "Verdict = the user's stated belief against the hidden rate theta (bad outcome on >= 2/3 of "
              "occasions: 'usually goes badly' is true; <= 1/3: false; otherwise partly). The prior is the user's "
              "belief (reliability r) times their recent observation, so the user is more often right than wrong; "
              "the observer uses the same prior, so verdict scores are exact."]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=20000)
    ap.add_argument("--informed", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    build(a.train, a.informed, a.seed)


if __name__ == "__main__":
    main()
