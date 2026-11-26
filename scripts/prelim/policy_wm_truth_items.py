"""Pilot: can the body of the real post tell us what was going on in a world? (preprocessing/diagnostic LLM use only;
nothing here enters training or the reward.)

Draws N training worlds (not development, not held-out subreddits; seeded), recovers each world's full post from the
raw subreddit files by the post id, and writes reader items: the post, the belief, the hypotheses and the 30 questions
with their answer options. Readers return, per world, the hypothesis the post supports (or "none" / "cant_tell") and the
person's answer to every question the post settles. Writes OUT/truth/items.json (and posts kept local, private).

  PYTHONPATH=src .venv/bin/python scripts/prelim/policy_wm_truth_items.py --out data/belief/private/v71/local --n 30
"""
import argparse
import csv
import glob
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402

csv.field_size_limit(10**9)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=30); ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--rmhd", default="data/belief/private/raw_rmhd/rmhd"); ap.add_argument("--full", action="store_true", help="every training and development world not in the pilot, in batches of 15 under OUT/truth/full/")
    a = ap.parse_args(); train, dev = X.load_split("v71"); pick = random.Random(a.seed).sample(sorted(train, key=lambda r: r["post"]), a.n)
    if a.full:
        done = {r["post"] for r in pick}; pick = [r for r in sorted(train + dev, key=lambda r: r["post"]) if r["post"] not in done]; random.Random(a.seed + 1).shuffle(pick)
    want = {r["post"] for r in pick}; body = {}
    for path in sorted(glob.glob(f"{a.rmhd}/*_features_tfidf_256.csv")):
        with open(path, newline="", encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f):
                k = hashlib.sha256(f"{r['subreddit']}|{r['date']}|{r['post']}".encode()).hexdigest()[:16]
                if k in want and k not in body:
                    body[k] = r["post"]
    assert set(body) == want, f"posts not found: {len(want - set(body))}"
    items = []
    for i, r in enumerate(pick):
        assert r["sentence"][:40] in body[r["post"]], r["post"]
        items.append({"id": i, "subreddit": r["sub"], "full_post": body[r["post"]][:7000], "belief_under_test": r["belief"],
                      "explanations": [{"index": j, "text": h["text"]} for j, h in enumerate(r["hypotheses"])],
                      "questions": [{"index": j, "question": q["text"], "options": {str(k): t for k, t in zip(q["answers"], q["answer_texts"])}} for j, q in enumerate(r["questions"])]})
    d = Path(a.out) / "truth"; d.mkdir(exist_ok=True)
    if a.full:
        d = d / "full"; d.mkdir(exist_ok=True); json.dump({str(i): r["post"] for i, r in enumerate(pick)}, open(d / "key.json", "w"))
        for k in range(0, len(items), 15):
            json.dump(items[k:k + 15], open(d / f"b{k // 15:02d}.json", "w"), indent=1)
        print(len(items), "items in", -(-len(items) // 15), "batches"); return
    json.dump(items, open(d / "items.json", "w"), indent=1); json.dump({str(i): r["post"] for i, r in enumerate(pick)}, open(d / "key.json", "w"))
    import statistics as st
    print(len(items), "items; post words median", st.median(len(x["full_post"].split()) for x in items), "min", min(len(x["full_post"].split()) for x in items), "; file MB", round((d / "items.json").stat().st_size / 1e6, 2))


if __name__ == "__main__":
    main()
