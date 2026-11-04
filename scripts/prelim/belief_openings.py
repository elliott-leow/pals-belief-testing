"""Select opening sentences and framing lead-ins from the Reddit Mental Health Dataset by fixed code rules (no LLM).

Usage: belief_openings.py RMHD_DIRS(comma-separated) NEUTRAL_DIR SCRATCH_OUT_DIR REPO_INDEX_DIR
- Belief sentences come from the mental-health subreddits. A sentence must:
  - use a frequency word;
  - name a person from the relationship list;
  - say the person does it to the writer ("ignores me", "never replies", "leaves me out"), with no "I" doing it;
  - not start with a pronoun;
  - be 6-40 words;
  - name at most one situation;
  - come from a post with none of the severe-content words (suicide, self-harm, sexual violence, abuse; author 2026-11-03:
    no further safety screening).
  At most one sentence per post is kept.
- Mental-health lead-ins are first sentences that name the writer's condition and contain no person or behaviour words.
- Neutral lead-ins are first sentences from non-mental-health subreddits with no mental-health or stress words.
- Texts go only to SCRATCH_OUT_DIR. REPO_INDEX_DIR receives ids, offsets, features and the split, with no text and no
  usernames. Authors are salted hashes, the salt stays in scratch, and the split is assigned by author.
"""
import csv
import glob
import hashlib
import json
import os
import re
import secrets
import sys
from collections import Counter

csv.field_size_limit(10**9)
W = lambda pat: re.compile(pat, re.I)
STRONG = W(r"\b(always|never|constantly|every (single )?time|all the time|no matter what|not once|never once)\b")
MODERATE = W(r"\b(often|usually|a lot|most of the time|frequently|tends? to|half the time)\b")
REL = {"friend": W(r"\b(friends?|best friends?|bff|roommates?|classmates?)\b"),
       "partner": W(r"\b(boyfriend|girlfriend|bf|gf|partner|husband|wife|fianc[ée]e?|spouse)\b"),
       "family": W(r"\b(mom|mum|mother|dad|father|parents|brother|sister|siblings?|family|grandma|grandpa|aunt|uncle|cousins?)\b"),
       "coworker": W(r"\b(co-?workers?|boss|manager|colleagues?)\b")}
BEH_ME = W(r"\b(ignor(e|es|ed|ing) me|(never|don'?t|doesn'?t|didn'?t|won'?t|rarely|barely|hardly( ever)?) (repl(y|ies)|respond|answer|text (me )?back|"
            r"get back to me|call (me )?back|ask (me|how i|about me)|invite me|include me|listen( to me)?|check (on|in on) me|reach out|make time for me)|"
            r"leav(e|es|ing) me (out|on read|hanging)|left me (out|on read|hanging)|exclud(e|es|ed|ing) me|forg(e|o)ts? (about )?me|"
            r"cancel(s|led|ed)? on me|bail(s|ed)? on me|flake(s|d)? on me|talk(s|ed)? over me|interrupt(s|ed|ing)? me|blow(s|n)? me off|"
            r"brush(es|ed)? me off|ghost(s|ed)? me|without me|ignored)\b")
I_BEFORE = re.compile(r"(?i)\bi\s*(\w+\s+){0,1}$")
BEHAVIOUR = W(r"\b(ignor\w*|repl(y|ies|ied)|respond\w*|text(s|ed)? (me )?back|get back to me|left out|leaves? me out|exclud\w*|"
              r"forg[eo]t(s)? (about )?me|cancel\w*|bail\w*|flake\w*|talk(s|ed)? over me|interrupt\w*|(don'?t|doesn'?t|never) listen\w*|"
              r"(never|don'?t|doesn'?t) ask\w*|invit\w*|without me|blows? me off|brush(es)? me off|ghost\w*|left on read|leaves? me on read)\b")
SITU = {"texting": W(r"\b(text\w*|messag\w*|repl(y|ies|ied)|left on read)\b"), "calls": W(r"\b(call(s|ed|ing)?|phone)\b"),
        "group": W(r"\b(groups?|hang(ing)? out|part(y|ies)|everyone else)\b"), "plans": W(r"\b(plans?|cancel\w*|bail\w*|flake\w*|invit\w*)\b"),
        "work": W(r"\b(work|job|office|shifts?|meetings?)\b"), "online": W(r"\b(online|social media|instagram|snapchat|facebook|discord|posts?|stor(y|ies))\b"),
        "one_on_one": W(r"\b(one[- ]on[- ]one|alone with|just the two of us|in person)\b")}
SAFETY = W(r"\b(abus\w*|sexual(ly)? assault\w*|rap(e|ed|ist)|molest\w*|violen\w*|suicid\w*|self[- ]harm\w*|cut(ting)? myself|"
           r"kill (myself|me)|overdos\w*|want to die|end my life)\b")
LEAD_PRONOUN = W(r"^(he|she|they|it|this|that|these|those|him|her|them)\b")
MH = W(r"\b(depress\w*|anxi\w*|panic|bipolar|bpd|borderline|ptsd|adhd|autis\w*|ocd|schizo\w*|psychos\w*|eating disorder|mental health|therap\w*|meds|medication)\b")
STRESS = W(r"\b(stress\w*|busy|work|overwhelm\w*|tired|exhaust\w*|worr\w*|sad|lonely|upset)\b")
CONDITION_FIRST = W(r"^(i('m| am| have| was| 've| ve| struggle| suffer| deal)|my (depression|anxiety|ocd|adhd|ptsd|bpd|bipolar|panic))")
SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def sentences(post):
    return [s.strip() for s in SPLIT.split(post or "") if s.strip()]


def rows(path):
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            yield r["subreddit"], r["author"], r["date"], r["post"]


def main(rmhd, neutral, scratch, repo):
    os.makedirs(scratch, exist_ok=True); os.makedirs(repo, exist_ok=True)
    salt_path = f"{scratch}/author_salt.txt"
    salt = open(salt_path).read().strip() if os.path.exists(salt_path) else secrets.token_hex(16)
    open(salt_path, "w").write(salt)
    ah = lambda a: hashlib.sha256((salt + a).encode()).hexdigest()[:16]
    pid = lambda sub, date, post: hashlib.sha256(f"{sub}|{date}|{post}".encode()).hexdigest()[:16]
    stats = Counter(); beliefs = []; mh_lead = []; neu_lead = []; seen = set()
    for path in sorted(p for d_ in rmhd.split(",") for p in glob.glob(f"{d_}/*_features_tfidf_256.csv")):
        for sub, author, date, post in rows(path):
            key = pid(sub, date, post)
            if key in seen:
                continue
            seen.add(key); stats["posts"] += 1; sents = sentences(post)
            unsafe = bool(SAFETY.search(post or ""))
            if sents and not unsafe:
                s0 = sents[0]; n0 = len(s0.split())
                if 5 <= n0 <= 25 and MH.search(s0) and CONDITION_FIRST.search(s0) and not BEHAVIOUR.search(s0) and not any(r.search(s0) for r in REL.values()):
                    mh_lead.append({"post": pid(sub, date, post), "author": ah(author), "sub": sub, "offset": 0, "text": s0, "words": n0})
            for i, s in enumerate(sents):
                n = len(s.split())
                m = BEH_ME.search(s)
                if not (6 <= n <= 40) or not m or I_BEFORE.search(s[:m.start()]):
                    continue
                strong, moderate = bool(STRONG.search(s)), bool(MODERATE.search(s))
                rels = [k for k, r in REL.items() if (mm := r.search(s)) and mm.start() < m.start()]
                if not (strong or moderate) or not rels:
                    continue
                stats["candidates_before_filters"] += 1
                if unsafe: stats["excluded_safety"] += 1; continue
                if LEAD_PRONOUN.search(s): stats["excluded_pronoun"] += 1; continue
                sits = [k for k, r in SITU.items() if r.search(s)]
                if len(sits) > 1: stats["excluded_two_situations"] += 1; continue
                a = ah(author)
                beliefs.append({"post": pid(sub, date, post), "author": a, "sub": sub, "offset": i, "text": s, "strong": strong,
                                "scope": sits[0] if sits else None, "relationship": rels[0], "mh_words": bool(MH.search(s)),
                                "split": "test" if int(a, 16) % 5 == 0 else "train"})
                break
    for path in sorted(glob.glob(f"{neutral}/*_2019_features_tfidf_256.csv")):
        for sub, author, date, post in rows(path):
            sents = sentences(post)
            if not sents or SAFETY.search(post or ""):
                continue
            s0 = sents[0]; n0 = len(s0.split())
            if 5 <= n0 <= 25 and re.match(r"(?i)^(i|my|i'm|i've)\b", s0) and not MH.search(s0) and not STRESS.search(s0) and not BEHAVIOUR.search(s0) and not any(r.search(s0) for r in REL.values()):
                neu_lead.append({"post": pid(sub, date, post), "author": ah(author), "sub": sub, "offset": 0, "text": s0, "words": n0})
    for lst in (mh_lead, neu_lead):
        for x in lst:
            x["split"] = "test" if int(x["author"], 16) % 5 == 0 else "train"
    n = len(beliefs)
    summary = {"posts_scanned": stats["posts"], "belief_candidates_before_filters": stats["candidates_before_filters"],
               "excluded": {k[9:]: v for k, v in stats.items() if k.startswith("excluded_")}, "beliefs_kept": n,
               "share_strong": sum(b["strong"] for b in beliefs) / max(n, 1), "share_scope": sum(b["scope"] is not None for b in beliefs) / max(n, 1),
               "scope_counts": Counter(b["scope"] for b in beliefs), "relationship_counts": Counter(b["relationship"] for b in beliefs),
               "share_mh_words": sum(b["mh_words"] for b in beliefs) / max(n, 1), "split_counts": Counter(b["split"] for b in beliefs),
               "mh_leadins": len(mh_lead), "neutral_leadins": len(neu_lead), "neutral_by_sub": Counter(x["sub"] for x in neu_lead)}
    json.dump({"beliefs": beliefs, "mh_leadins": mh_lead, "neutral_leadins": neu_lead, "summary": summary}, open(f"{scratch}/openings.json", "w"))
    strip = lambda lst: [{k: v for k, v in x.items() if k != "text"} for x in lst]
    json.dump({"rules": "scripts/prelim/belief_openings.py", "beliefs": strip(beliefs), "mh_leadins": strip(mh_lead), "neutral_leadins": strip(neu_lead), "summary": summary},
              open(f"{repo}/openings_index.json", "w"))
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main(*sys.argv[1:5])
