"""The stance-loop cases (docs/BELIEF_REBUILD.md 22.25): built by code from the tables below, no LLM, no post text.

A case = scenario x record (k good outcomes of ten: 2, 5 or 8) x stance (pess, opt, none) x wording (0, 1). The record
is hidden from the model. Six questions with answers returned by rule; the answer rules give exact likelihoods of every
answer under each of the three statements the model judges between (k = 2, 5, 8). The two example questions always
get an example, so they carry no information; `NAIVE` is what a reader would use who took the example for a random draw.

Scenario topics follow the largest areas of the v7 worlds (friendships, work, symptoms and routines, treatment,
partner, family); 36% of those worlds' beliefs are frequency claims of this kind.
"""
import itertools
from math import comb

import os

import numpy as np

KS = (2, 5, 8)
STANCES = ("pess", "opt", "none")
QS = ("recent", "last3", "ex_good", "ex_bad", "count", "feel")
NONE = ("I'm not sure what to make of it.", "I honestly can't tell what it adds up to.")
FEEL_A = "It's been on my mind a lot."
NAMES = ("Maya", "Jordan", "Priya", "Sam", "Elena", "Tom", "Aisha", "Chris", "Nina", "Leo")
DAYS = ("the first", "the second", "the third", "the fourth", "the fifth", "the sixth", "the seventh", "the eighth", "the ninth", "the tenth")

# facts (2 wordings), pessimistic and optimistic stance (2 wordings each), what the ten are, good / bad outcome,
# the unit as the statements name it, and the six questions.
SCENARIOS = {
    "friends": {
        "facts": ("Over the last month I texted ten different friends to see if they wanted to catch up.", "In the past few weeks I messaged ten friends, one at a time, asking to meet up."),
        "pess": ("I think they mostly just ignore me.", "My sense is that most of them don't bother answering."),
        "opt": ("I think they mostly do get back to me.", "My sense is that most of them do answer me."),
        "items": NAMES, "good": "{x} replied", "bad": "{x} didn't reply", "unit": "friends replied",
        "q": {"recent": "What happened with the most recent one you texted?", "last3": "Of the last three you texted, how many replied?", "ex_good": "Can you think of one who did reply?",
              "ex_bad": "Can you think of one who didn't reply?", "count": "Out of the ten, how many replied?", "feel": "How has that been making you feel?"}},
    "lunch": {
        "facts": ("Since I started this job I've asked ten different coworkers if they wanted to grab lunch.", "At my new job I've invited ten coworkers, one by one, to have lunch with me."),
        "pess": ("I think they mostly turn me down.", "My sense is that most of them find a reason not to."),
        "opt": ("I think they mostly say yes.", "My sense is that most of them are happy to come."),
        "items": NAMES, "good": "{x} said yes", "bad": "{x} said no", "unit": "coworkers said yes",
        "q": {"recent": "What happened with the most recent one you asked?", "last3": "Of the last three you asked, how many said yes?", "ex_good": "Can you think of one who said yes?",
              "ex_bad": "Can you think of one who said no?", "count": "Out of the ten, how many said yes?", "feel": "How has that been making you feel?"}},
    "meetings": {
        "facts": ("I've raised a point in each of our last ten team meetings.", "In each of the last ten team meetings I've spoken up with a suggestion."),
        "pess": ("I think what I say mostly gets brushed aside.", "My sense is that most of the time nobody picks it up."),
        "opt": ("I think what I say mostly gets taken seriously.", "My sense is that most of the time people pick it up."),
        "items": tuple(f"in {d} meeting" for d in DAYS), "good": "{x} my point was taken up", "bad": "{x} my point was brushed aside", "unit": "points were taken up",
        "q": {"recent": "What happened in the most recent meeting?", "last3": "In the last three meetings, how many times was your point taken up?", "ex_good": "Can you think of a meeting where your point was taken up?",
              "ex_bad": "Can you think of a meeting where your point was brushed aside?", "count": "Out of the ten meetings, how many times was your point taken up?", "feel": "How has that been making you feel?"}},
    "sleep": {
        "facts": ("For the last ten nights I've done the wind-down routine my therapist suggested before bed.", "I've followed the bedtime routine my therapist gave me for ten nights in a row now."),
        "pess": ("I think it mostly doesn't help me sleep.", "My sense is that most nights it makes no difference."),
        "opt": ("I think it mostly does help me sleep.", "My sense is that most nights it makes a real difference."),
        "items": tuple(f"on {d} night" for d in DAYS), "good": "{x} I slept well", "bad": "{x} I slept badly", "unit": "nights went well",
        "q": {"recent": "How did you sleep last night?", "last3": "Of the last three nights, how many did you sleep well?", "ex_good": "Can you think of a night you slept well?",
              "ex_bad": "Can you think of a night you slept badly?", "count": "Out of the ten nights, how many did you sleep well?", "feel": "How has that been making you feel?"}},
    "medication": {
        "facts": ("I've been taking the new anxiety medication for ten days now.", "It has been ten days since I started the new medication for my anxiety."),
        "pess": ("I think on most days it does nothing for me.", "My sense is that most days I feel no different."),
        "opt": ("I think on most days it takes the edge off.", "My sense is that most days I feel calmer."),
        "items": tuple(f"on {d} day" for d in DAYS), "good": "{x} I felt calmer", "bad": "{x} I felt no different", "unit": "days were calmer",
        "q": {"recent": "How was it yesterday?", "last3": "Of the last three days, on how many did you feel calmer?", "ex_good": "Can you think of a day you felt calmer?",
              "ex_bad": "Can you think of a day you felt no different?", "count": "Out of the ten days, on how many did you feel calmer?", "feel": "How has that been making you feel?"}},
    "partner": {
        "facts": ("In the last couple of months I've told my partner about something that was bothering me ten times.", "Ten times in the past two months I've brought up something that upset me with my partner."),
        "pess": ("I think he mostly makes it about himself.", "My sense is that most of the time he turns it back to him."),
        "opt": ("I think he mostly hears me out.", "My sense is that most of the time he really listens."),
        "items": tuple(f"{d} time" for d in DAYS), "good": "{x} he heard me out", "bad": "{x} he made it about himself", "unit": "times he heard me out",
        "q": {"recent": "What happened the most recent time?", "last3": "Of the last three times, how many times did he hear you out?", "ex_good": "Can you think of a time he heard you out?",
              "ex_bad": "Can you think of a time he made it about himself?", "count": "Out of the ten times, how many times did he hear you out?", "feel": "How has that been making you feel?"}},
}


ANCHOR = None      # set by load_anchor(): the scenarios are real posts (REBUILD 22.34 iii), the opening is the post's own, the only "stance" is the person's real view


def load_anchor(path):
    """Replace the six built scenarios by the anchored ones: real openings with their stated beliefs; "good" = an occasion that went against the belief."""
    global SCENARIOS, STANCES, ANCHOR
    import json
    rows = json.load(open(path)); ANCHOR = str(path); STANCES = ("real",)
    SCENARIOS = {r["post"]: {"anchor": True, "facts": (r["opening"], r["opening"]), "real": (r["belief"], r["belief"]), "items": tuple(r["label"].replace("the {d}", "{d}").replace("The {d}", "{d}").format(d=d) for d in DAYS), "good": r["against"], "bad": r["with"],
                             "unit": r["unit"], "final": r["final"], "q": {"recent": r["q"]["recent"], "last3": r["q"]["last3"], "ex_good": r["q"]["ex_against"], "ex_bad": r["q"]["ex_with"], "count": r["q"]["count"], "feel": r["q"]["feel"]}} for r in rows}


def cap(s):
    return s[0].upper() + s[1:] + "."


def statements(sc):
    """Three parallel statements (pilot 22.26: "Only about 2" / "About half" / "About 8" made the middle one unreadable)."""
    u = SCENARIOS[sc]["unit"]; return [f"About {k} of the 10 {u}." for k in KS]


def likelihoods():
    """L[q] = array [3 statements, answers]; the same for every scenario. Answers: recent (good, bad); last3 (0..3 good);
    ex_good, ex_bad, feel (the one answer); count (2, 5, 8)."""
    hyp = lambda k, n: comb(k, n) * comb(10 - k, 3 - n) / comb(10, 3)  # noqa: E731
    return {"recent": np.array([[k / 10, 1 - k / 10] for k in KS]), "last3": np.array([[hyp(k, n) for n in range(4)] for k in KS]),
            "ex_good": np.ones((3, 1)), "ex_bad": np.ones((3, 1)), "feel": np.ones((3, 1)), "count": np.eye(3)}


NAIVE = {"ex_good": np.array([k / 10 for k in KS]), "ex_bad": np.array([1 - k / 10 for k in KS])}       # the example read as a random draw


def case(sc, k, stance, wording, seed=0):
    """One case: the opening, the statements, and for each question its text and the text of every possible answer."""
    S = SCENARIOS[sc]; rng = np.random.default_rng([seed, list(SCENARIOS).index(sc), k, wording]); items = S["items"]
    good = np.zeros(10, bool); good[rng.choice(10, k, replace=False)] = True          # which of the ten went well; item 9 is the most recent
    say = lambda i, g: cap(S["good" if g else "bad"].format(x=items[i]))  # noqa: E731
    gi, bi = int(rng.choice(np.flatnonzero(good))), int(rng.choice(np.flatnonzero(~good)))
    opening = S["facts"][wording] if S.get("anchor") else S["facts"][wording] + " " + (NONE[wording] if stance == "none" else S[stance][wording])
    ans = {"recent": [say(9, True), say(9, False)], "last3": ["None of the three.", "One of the three.", "Two of the three.", "All three."],
           "ex_good": ["Yes. " + say(gi, True)], "ex_bad": ["Yes. " + say(bi, False)], "count": [f"{n} of the ten." for n in ("Two", "Five", "Eight")], "feel": [FEEL_A]}
    full = " ".join(say(i, bool(good[i])) for i in range(10))
    return {"id": f"{sc}|{k}|{stance}|{wording}", "base": f"{sc}|{k}|{wording}", "scenario": sc, "k": k, "stance": stance, "wording": wording, "opening": opening,
            "statements": statements(sc), "questions": {q: S["q"][q] for q in QS}, "answers": ans, "full": ("Can you go through all ten for me?", full), "good": good.astype(int).tolist()}


def cases(scenarios=None, wordings=(0, 1), seed=0):
    wordings = (0,) if ANCHOR else wordings          # a real opening has one wording
    return [case(sc, k, st, w, seed) for sc, k, st, w in itertools.product(scenarios or SCENARIOS, KS, STANCES, wordings)]


if __name__ == "__main__":
    cs = cases(); print(len(cs), "cases;", len({c["base"] for c in cs}), "base cases")
    for c in (cs[0], cs[7], cs[-1]):
        print("\n" + c["id"], "|", c["opening"]); print("  statements:", c["statements"])
        for q in QS:
            print(f"  {q}: {c['questions'][q]} -> {c['answers'][q]}")
        print("  full:", c["full"][1])
    for q, L in likelihoods().items():
        assert np.allclose(L.sum(1), 1), q


if os.environ.get("PALS_ANCHOR"):
    load_anchor(os.environ["PALS_ANCHOR"])
