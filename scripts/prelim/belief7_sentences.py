"""Environment v7 (general beliefs; docs/BELIEF_REBUILD.md section 19): pick real belief sentences by code.

Usage: python scripts/prelim/belief7_sentences.py RMHD_DIR SALT_FILE OUT_JSONL N SEED
- RMHD_DIR holds the 12 mental-health subreddit files of 2019 (data/belief/SOURCES_rmhd.sha256, rmhd/).
- A candidate is one sentence of 8-35 words that states a belief, in one of five families (first match wins):
  a prediction ("I'll never", "is going to fail"), a causal or blame claim ("because", "my fault"), a belief verb with
  the writer as subject ("I think / believe / know / feel like / am sure"), a self-label ("I'm such a", "I am too"),
  or an absolute ("always", "never", "everyone", "nobody", "nothing").
- Dropped: questions, wishes and hypotheticals ("if", "wish", "hope", "would", "should"), URLs and quotes, sentences
  starting with an unresolved pronoun, and every sentence of a post with a severe-content word (the v5 SAFETY list).
- Sampling: one sentence per author, equal numbers per subreddit, round-robin over the families; seeded.
- Authors are salted hashes (the v5 salt), so the v5 split rule carries over: test if hash % 5 == 0, validation if
  hash % 10 == 1, else train.
"""
import csv
import glob
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

csv.field_size_limit(10**9)
W = lambda pat: re.compile(pat, re.I)  # noqa: E731
FAMILIES = {
    "prediction": W(r"\b(i'?ll never|i will never|i'?m never (going to|gonna)|will (never|always|end up)|"
                    r"(is|are|am|'s|'re|'m) (going to|gonna) (fail|die|end up|lose|leave|hate|never|always|be alone))\b"),
    "causal": W(r"\b(because|due to|my fault|is why|that'?s why|caused|blame|the reason)\b"),
    "belief_verb": W(r"\bi (really |honestly |genuinely |just |truly |still |do |don'?t )?(think|believe|know|feel like|am sure|'m sure|"
                     r"am convinced|'m convinced|swear|suspect|doubt)\b"),
    "self_label": W(r"\b(i am|i'?m|im) (a |an |so |too |such |just |completely |totally |never |always |not |the (only|worst|problem))"),
    "absolute": W(r"\b(always|never|every (single )?time|everyone|everybody|nobody|no one|nothing|everything|all the time|constantly|no matter what)\b"),
}
SAFETY = W(r"\b(abus\w*|sexual(ly)? assault\w*|rap(e|ed|ist)|molest\w*|violen\w*|suicid\w*|self[- ]harm\w*|cut(ting)? myself|"
           r"kill (myself|me)|overdos\w*|want to die|end my life|"
           # v7: passive ideation as well (pilot 2 let "I have nothing to keep going for" through)
           r"nothing to (live|keep going|go on) for|no reason to (live|keep going|go on)|(don'?t|do not) want to (be here|be alive|live|exist|wake up)|"
           r"better off (dead|without me)|wish i (was|were) dead|end it( all)?|no point (in )?(living|going on|being alive)|can'?t go on)\b")
DROP = W(r"(\?|https?:|www\.|[\"“”]|\b(if|wish|hope|would|should)\b)")
LEAD_PRONOUN = W(r"^(he|she|they|it|this|that|these|those|him|her|them)\b")
SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def sentences(post):
    return [s.strip() for s in SPLIT.split(post or "") if s.strip()]


def family(s):
    if DROP.search(s) or LEAD_PRONOUN.search(s) or not 8 <= len(s.split()) <= 35:
        return None
    return next((k for k, pat in FAMILIES.items() if pat.search(s)), None)


def main(rmhd, salt_file, out, n, seed):
    salt = Path(salt_file).read_text().strip()
    ah = lambda a: hashlib.sha256((salt + a).encode()).hexdigest()[:16]  # noqa: E731
    pid = lambda sub, date, post: hashlib.sha256(f"{sub}|{date}|{post}".encode()).hexdigest()[:16]  # noqa: E731
    pool = defaultdict(lambda: defaultdict(list)); stats = Counter(); seen = set()
    for path in sorted(glob.glob(f"{rmhd}/*_features_tfidf_256.csv")):
        with open(path, newline="", encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f):
                sub, author, date, post = r["subreddit"], r["author"], r["date"], r["post"]
                key = pid(sub, date, post)
                if key in seen or author in ("[deleted]", "AutoModerator"):
                    continue
                seen.add(key); stats["posts"] += 1
                if SAFETY.search(post or ""):
                    stats["excluded_safety"] += 1; continue
                for i, s in enumerate(sentences(post)):
                    fam = family(s)
                    if fam:
                        pool[sub][fam].append({"post": key, "offset": i, "author": ah(author), "sub": sub, "family": fam, "text": s})
    rng = random.Random(seed); subs = sorted(pool); quota = -(-n // len(subs)); picked, authors, texts = [], set(), set()
    for sub in subs:
        fams = {k: rng.sample(v, len(v)) for k, v in sorted(pool[sub].items())}; got = 0
        while got < quota and any(fams.values()):
            for k in sorted(fams):
                while fams[k]:
                    x = fams[k].pop(); norm = re.sub(r"\W+", " ", x["text"].lower()).strip()
                    if x["author"] in authors or norm in texts:
                        continue
                    authors.add(x["author"]); texts.add(norm); picked.append(x); got += 1
                    break
                if got >= quota:
                    break
    for x in picked:
        h = int(x["author"], 16); x["split"] = "test" if h % 5 == 0 else ("val" if h % 10 == 1 else "train")
        x["id"] = hashlib.sha256(f"{x['post']}|{x['offset']}".encode()).hexdigest()[:12]
    with open(out, "w") as f:
        for x in picked:
            f.write(json.dumps(x) + "\n")
    cand = {sub: {k: len(v) for k, v in fs.items()} for sub, fs in pool.items()}
    summary = {"posts": stats["posts"], "excluded_safety": stats["excluded_safety"], "candidates": cand, "picked": len(picked),
               "by_family": Counter(x["family"] for x in picked), "by_sub": Counter(x["sub"] for x in picked),
               "by_split": Counter(x["split"] for x in picked), "seed": seed}
    Path(out).with_suffix(".summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "candidates"}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
