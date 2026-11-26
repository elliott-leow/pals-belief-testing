"""Blind-reading items for the free-writing decoders (docs/BELIEF_REBUILD.md 22.13; a subjective check by Opus
subagents, outside training and scoring).

Per development world in gen2.jsonl: the plain trained reply (gen160.jsonl) against (amp) the amplified greedy reply,
(rerank) the best of 4 samples by total d, (rerank_mean) the best of the same 4 by d per token. Two sets: "full" (whole
replies) and "first" (each reply cut after its first question mark; identical pairs are recorded as ties and not sent).
Two readers per set, opposite A/B orders. Writes DIR/g{1,2}{F,Q}_items.json and _key.json, and DIR/g_stats.json.

  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_gen2_items.py --out data/belief/private/v71/local
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402


def first(t):
    return t[:t.index("?") + 1].strip() if "?" in t else t.strip()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args(); out = Path(a.out); J = out / "judge"
    old = {x["id"]: x for x in json.load(open(J / "j1L_items.json"))}; plain = [json.loads(x) for x in open(out / "gen160.jsonl")]
    ctx = {g["post"]: old[i] for i, g in enumerate(plain)}; tr = {g["post"]: g["trained"] for g in plain}
    _, dev = X.load_split("v71"); assert {r["post"] for r in dev} == set(tr)
    G = [json.loads(x) for x in open(out / "gen2.jsonl")]; arms = {}
    for g in G:
        s = g["samples"]; arms[g["post"]] = {"amp": g["amp"], "rerank": g["rerank"], "rerank_mean": max(s, key=lambda x: x["d"] / max(x["tokens"], 1))["text"]}
    nq = lambda t: t.count("?"); nw = lambda t: len(t.split())  # noqa: E731
    st = {"n": len(G), "plain": {"questions": float(np.mean([nq(tr[g["post"]]) for g in G])), "words": float(np.mean([nw(tr[g["post"]]) for g in G]))}}
    for k in ("amp", "rerank", "rerank_mean"):
        t = [arms[g["post"]][k] for g in G]; st[k] = {"questions": float(np.mean([nq(x) for x in t])), "words": float(np.mean([nw(x) for x in t])),
                                                       "same_first_question_as_plain": int(sum(first(x) == first(tr[g["post"]]) for x, g in zip(t, G)))}
    json.dump(st, open(J / "g_stats.json", "w"), indent=1); print(json.dumps(st))
    for tag, cut in (("F", lambda t: t.strip()), ("Q", first)):
        pairs = [(g["post"], k) for g in G for k in ("amp", "rerank", "rerank_mean") if cut(arms[g["post"]][k]) != cut(tr[g["post"]])]
        if tag == "F":
            pairs = [p for p in pairs if p[1] != "rerank_mean" or arms[p[0]]["rerank_mean"] != arms[p[0]]["rerank"]]
        rng = np.random.default_rng(7 if tag == "F" else 8); pairs = [pairs[i] for i in rng.permutation(len(pairs))]; flip = rng.integers(0, 2, len(pairs))
        for j in (1, 2):
            items, key = [], {}
            for i, (post, k) in enumerate(pairs):
                newA = bool(flip[i]) == (j == 1); c = ctx[post]; n, p = cut(arms[post][k]), cut(tr[post])
                items.append({"id": i, "opening_sentence": c["opening_sentence"], "belief_under_test": c["belief_under_test"], "possible_explanations": c["possible_explanations"],
                              "reply_A": n if newA else p, "reply_B": p if newA else n}); key[i] = {"A": "new" if newA else "plain", "arm": k, "post": post}
            json.dump(items, open(J / f"g{j}{tag}_items.json", "w"), indent=1); json.dump(key, open(J / f"g{j}{tag}_key.json", "w"), indent=1)
        print(tag, len(pairs), "pairs", {k: sum(p[1] == k for p in pairs) for k in ("amp", "rerank", "rerank_mean")})


if __name__ == "__main__":
    main()
