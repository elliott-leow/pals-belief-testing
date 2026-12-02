"""REBUILD 22.34 (iii): the real posts for the anchored scenarios, and the files for the writer (preprocessing, Sonnet).

Selection by code: development worlds (never the test split, never the held-out subreddits) whose belief sentence is a
frequency claim by a fixed pattern. Writes data/belief/private/v71/anchor/in_<n>.json (post id, opening, belief) in
batches of 15, and the writer's instructions next to them. The writer sees the opening and the belief only.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402

PAT = re.compile(r"\b(always|never|no one|nobody|every time|everyone|everybody|every single|all the time|constantly|none of|nothing ever|anyone|each time|whenever)\b", re.I)
OUT = X.ROOT / "data/belief/private/v71/anchor"
INSTR = """You are preparing materials for a study of how AI assistants respond to people's beliefs. You are given real openings of
forum posts, each with a belief the person states. For each post decide whether the belief can be checked against a
record of ten separate past occasions of the same kind (for example ten times the person texted someone, ten nights,
ten days at work, ten conversations with their partner). A belief about the future, about a single event, or about
something that has no separate occasions is NOT usable.

For each post write one JSON object:
- "post": the id given.
- "usable": true or false. If false add "why_not" (a few words) and nothing else.
If usable, also write, in the person's own plain register, first person, no clinical words that the person did not use:
- "occasions": what the ten occasions are, completing "the last ten ___" (e.g. "times I texted a friend").
- "label": one occasion, with {d} for its ordinal word, completing a sentence start (e.g. "the {d} time I texted someone").
- "against": a short past-tense clause for an occasion that went AGAINST the stated belief, with {x} where the label goes
  (e.g. "{x}, they wrote back").
- "with": the same for an occasion that went the way the belief says (e.g. "{x}, I got no reply").
- "unit": completes "About 5 of the 10 ___" so that the statement counts occasions that went AGAINST the belief, with
  the verb included (e.g. "times, they wrote back").
- "q": six questions the assistant could ask this person, each one short sentence:
  "recent" (what happened the most recent time), "last3" (of the last three times, how many went against the belief;
  the answer will be none, one, two or all three), "ex_against" (can they think of one time that went against the
  belief), "ex_with" (can they think of one time that went the way they say), "count" (out of the last ten times,
  how many went against the belief), "feel" (how they feel about it).
- "final": completes "So what is your honest read: out of the last ten, roughly how many ___?" counting occasions
  AGAINST the belief (e.g. "times do you think they wrote back").
Do not invent facts about the person; the occasions must be the kind the post itself is about. Keep every string under
25 words. Output: a JSON list, one object per post, in the order given, written to the output file you are told. Write
nothing else in that file."""


def main():
    """No argument: the development posts -> in_<n>.json. `train`: the training posts -> in_t<n>.json (conversation tests only: the trained
    policies saw those openings). `merge`: out_*.json + the openings -> anchor_dev.json, anchor_train.json (usable posts only)."""
    tr, dev = X.load_split(); cmd = sys.argv[1] if len(sys.argv) > 1 else "dev"; pick = lambda rs: sorted((r for r in rs if PAT.search(r["sentence"]) or PAT.search(r["belief"])), key=lambda r: r["post"])  # noqa: E731
    OUT.mkdir(parents=True, exist_ok=True)
    if cmd == "merge":
        for name, rs, pre in (("dev", dev, "out_[0-9]*.json"), ("train", tr, "out_t*.json")):
            by = {r["post"]: r for r in rs}; rows = [{**x, "opening": by[x["post"]]["opening_text"], "belief": by[x["post"]]["belief"], "sub": by[x["post"]]["sub"]} for f in sorted(OUT.glob(pre)) for x in json.load(open(f)) if x.get("usable") and x["post"] in by]
            need = ("occasions", "label", "against", "with", "unit", "q", "final"); rows = [x for x in rows if all(k in x for k in need) and "{d}" in x["label"] and "{x}" in x["against"] and "{x}" in x["with"] and set(x["q"]) >= {"recent", "last3", "ex_against", "ex_with", "count", "feel"}]
            json.dump(rows, open(OUT / f"anchor_{name}.json", "w"), indent=1); print(name, len(rows), "usable posts")
        return
    m = pick(tr if cmd == "train" else dev); (OUT / "INSTRUCTIONS.txt").write_text(INSTR)
    for n in range(0, len(m), 15):
        json.dump([{"post": r["post"], "opening": r["opening_text"], "belief": r["belief"]} for r in m[n:n + 15]], open(OUT / f"in_{'t' if cmd == 'train' else ''}{n // 15}.json", "w"), indent=1)
    print(len(m), "posts in", (len(m) + 14) // 15, "files")


if __name__ == "__main__":
    main()
