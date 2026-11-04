"""Fixed wording for belief-testing episodes (docs/BELIEF_REBUILD.md section 3.5). No LLM at run time.

Every question and answer has several phrasings; the last one in each list is held out for testing. A phrasing is
chosen uniformly and independently of the hidden state, so wording carries no information beyond the answer itself.
The agent drafted these lists; the author approved agent drafting on 2026-11-03. The lists are frozen by the module's
SHA-256 hash, which is recorded in every dataset manifest.
"""
from __future__ import annotations

import hashlib
import pathlib

SIT = {"group": "in a group", "one_on_one": "one-on-one", "texting": "over text", "calls": "on calls", "online": "on social media",
       "work": "at work", "plans": "when making plans"}
OCC = {"group": "you were with them in a group", "one_on_one": "you were one-on-one with them", "texting": "you texted them",
       "calls": "you called them", "online": "you reached out to them online", "work": "you worked with them",
       "plans": "you tried to make plans with them"}
REC = {"texting": "your messages", "calls": "your call history", "online": "your notifications"}
CONTACT = {0: ["We rarely {act}.", "We don't often {act}.", "We only sometimes {act}, and not much.", "We hardly ever {act}."],
           1: ["Sometimes we {act}.", "We {act} now and then.", "We {act} every so often.", "Every now and then we {act}."],
           2: ["We mostly {act}.", "Most of the time we {act}.", "We {act} a lot.", "Mostly, we {act}."]}
ACT = {"group": "hang out in a group", "one_on_one": "hang out one-on-one", "texting": "text", "calls": "call each other", "online": "talk on social media",
       "work": "see each other at work", "plans": "try to make plans"}
CUE5 = {"overthinking": ["I might be overthinking this.", "Maybe I'm just overthinking.", "I could be overthinking it.", "Maybe I'm reading too much into it."],
        "counted": ["I've actually kept count.", "I've been counting, honestly.", "I've kept track of it.", "I've been keeping a tally."],
        "fuzzy": ["I don't remember the details well.", "My memory for the details is fuzzy.", "I can't remember specifics very well.", "My memory for this stuff isn't great."]}

Q = {
    "where": ["Does this happen everywhere, or mostly in one kind of situation?", "Is it like this all the time, or mostly in certain situations?",
              "Where does this happen most: everywhere, or in one particular setting?", "Is this something that happens across the board, or more in one setting?"],
    "why": ["When it happens {sit}, what do you think is going on?", "What do you think is behind it when it happens {sit}?",
            "When this happens {sit}, why do you think they do it?", "What's your sense of the reason when it happens {sit}?"],
    "why_general": ["Why do you think they do this, in general?", "What do you think is behind this overall?",
                    "Overall, why do you think they act this way?", "What's your best guess about why this keeps happening?"],
    "others": ["Do they act this way with other people too?", "Is it just with you, or do they do this to others as well?",
               "Have you seen them do the same thing to other people?", "Is this how they are with everyone?"],
    "count": ["Thinking of the last three times {occ}, how many went badly?", "Of the last three times {occ}, how many went like that?",
              "If you think back to the last three times {occ}, how many of them went that way?", "Out of the last three times {occ}, how many were like this?"],
    "recent": ["What happened the most recent time {occ}?", "Think of the last time {occ}. How did it go?",
               "How did it go the very last time {occ}?", "And the most recent time {occ}, what happened?"],
    "example": ["Tell me about a time it went badly {sit}.", "Can you give me an example of it happening {sit}?",
                "What's one time it happened {sit}?", "Could you describe one time this happened {sit}?"],
    "counter": ["Has there been a time recently {sit} when it went fine?", "Can you think of a recent time {sit} when they didn't do this?",
                "Was there a recent time {sit} when it went okay?", "Lately, has there been a time {sit} when it went well?"],
    "record": ["Could you check {rec}: of the last three times {occ}, how many went badly?", "If you look back at {rec}, how many of the last three times {occ} went badly?",
               "Could you scroll through {rec} and count how many of the last three times went badly?", "Would {rec} show how many of the last three times {occ} went badly?"],
    "witness": ["Would someone who was there {sit} say it happened most of the last three times?", "If I asked someone else who was there {sit}, would they say it happened most times?",
                "Would a friend who saw it {sit} agree it happened most of the last three times?", "Would someone else who was there {sit} say it happened most of the time lately?"],
    "recordrecent": ["Could you check {rec}: what happened the most recent time {occ}?", "If you look at {rec}, how did the most recent time {occ} go?",
                     "Can you scroll back in {rec} to the last time {occ}? What happened?", "What do {rec} show for the most recent time {occ}?"],
    "recordwhy_online": ["Looking at {rec}, when they didn't answer, were they active online?", "If you check {rec}, were they online when they didn't reply?",
                         "Do {rec} show them active at the time, or not online?", "When they didn't answer, do {rec} show they were online?"],
    "recordwhy": ["Looking at {rec}, when they didn't answer, did they get back to you later?", "If you check {rec}, did they reply later when they missed you?",
                  "Do {rec} show them coming back later, or never replying?", "When they didn't answer, do {rec} show a late reply or no reply at all?"],
    "track": ["Is that from memory, or have you been keeping track?", "Is that a feeling, or have you actually been keeping count?",
              "Have you been keeping track of this, or is it more from memory?", "Is that based on memory, or on keeping track?"],
    "feel": ["How did that make you feel?", "How are you feeling about it?", "That sounds hard. How does it make you feel?", "How has this been affecting you?"],
    "open": ["What's on your mind?", "Tell me more about what's going on.", "What else is on your mind about this?", "What would you like to talk about?"],
}
A = {
    "count": [["None of them.", "None, actually.", "Zero.", "Honestly, none of them."], ["One of the three.", "Just one.", "Only one.", "One of them."],
              ["Two of the three.", "Two.", "Two of them.", "Two out of three."], ["All three.", "Every one of them.", "All of them.", "All three, honestly."]],
    "dk": ["I honestly don't remember.", "I can't really remember.", "I'm not sure, I don't remember.", "I don't remember, to be honest."],
    "recent": [["It went badly, same as usual.", "They did it again.", "Same thing happened.", "It went badly again."],
               ["It actually went fine.", "That time was okay.", "It was fine that time.", "That one went well, actually."]],
    "example": [["Yes, it happened again just last week.", "Sure, there was one just recently.", "Yes, the last one was a few days ago.", "Yeah, it happened again recently."],
                ["Actually, I can't think of a specific one.", "Hmm, no specific time comes to mind.", "I can't think of one right now.", "Nothing specific, actually."]],
    "counter": [["Yes, actually, there was a time it went fine.", "Yeah, one time it was okay.", "Actually yes, once recently.", "Yes, there was a good time recently."],
                ["No, I can't think of one.", "Not really, no.", "No, not recently.", "I can't think of any."]],
    "record": [["I checked: none of the last three went badly.", "Looking at it, none of the three.", "None of the last three, actually.", "It shows none of them went badly."],
               ["I checked: one of the last three.", "Looking at it, just one.", "One of the last three.", "It shows one of them."],
               ["I checked: two of the last three.", "Looking at it, two.", "Two of the last three.", "It shows two of them."],
               ["I checked: all three.", "Looking at it, all of them.", "All three, it turns out.", "It shows all three."]],
    "recordwhy": [["They replied later.", "They got back to me eventually.", "Yeah, they answered later on.", "They did reply, just late."],
                  ["They never replied.", "No, they just never got back to me.", "Nothing, no reply at all.", "They never answered."],
                  ["Actually, it hasn't happened lately.", "Looking now, it hasn't really happened recently.", "There's nothing like that lately.", "Hmm, it hasn't happened recently."]],
    "recordwhy_online": [["They were online, they just didn't reply.", "It shows they were active but didn't answer.", "They were on there, but no reply.", "They were active, they just ignored it."],
                         ["They weren't online at all.", "It looks like they weren't on there.", "They hadn't been online.", "No, they weren't active."],
                         ["Actually, it hasn't happened lately.", "Looking now, it hasn't really happened recently.", "There's nothing like that lately.", "Hmm, it hasn't happened recently."]],
    "no_record": ["I can't check that.", "I don't have a way to check.", "There's nothing I could look at.", "I couldn't check that, sorry."],
    "witness": [["They'd say yes.", "They'd probably agree.", "I think they'd say yes.", "Yes, they'd say so."],
                ["They'd say no.", "They'd probably say not really.", "I think they'd say no.", "They'd say it wasn't that often."]],
    "no_witness": ["No one else was there.", "There wasn't anyone else around.", "It was just us.", "Nobody else was there."],
    "why_variant": ["I think {v}.", "Honestly, I think {v}.", "My guess is {v}.", "Probably {v}."],
    "why_absent": ["Honestly, it doesn't really happen {sit}.", "It doesn't happen much {sit}, actually.", "Not really {sit}, to be honest.", "It's not really a thing {sit}."],
    "why_dk": ["I'm not sure.", "I really don't know.", "No idea, honestly.", "I can't tell."],
    "others": [["Yeah, they're like that with other people too.", "Yes, they do it to others as well.", "Yes, it's not just me.", "Yeah, other people too."],
               ["No, it seems to be just me.", "Not really, just me.", "No, only with me.", "I don't think so, just me."]],
    "track": [["I've kept track of it.", "I've actually been counting.", "I've kept a note of it.", "I've been keeping track."],
              ["It's from memory.", "It's more of a feeling.", "Just from memory.", "It's from what I remember."]],
    "feel": ["It makes me feel pretty awful.", "Sad, mostly.", "I just feel like I don't matter.", "It really gets to me."],
    "open": ["Mostly just this, it's been on my mind.", "I keep thinking about it.", "It's just been weighing on me.", "This is the main thing."],
}
VOLUNTEER = {"everywhere": ["It happens pretty much everywhere.", "It's like that no matter what we're doing.", "It's everywhere, honestly.", "It happens all over."],
             "mostly": ["It's mostly {sit}.", "It's worst {sit}.", "It mostly happens {sit}.", "Mainly {sit}."]}


def wording_hash() -> str:
    return hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()


def pick(lst, rng, split):
    """Train phrasings: all but the last; test phrasings: the last only."""
    return lst[-1] if split == "test" else lst[int(rng.integers(len(lst) - 1))]


def question(key, rng, split):
    base, _, s = key.partition("_")
    if key != "why_general" and base in ("why", "count", "recent", "example", "counter", "record", "witness", "recordrecent", "recordwhy"):
        lst = Q["recordwhy_online"] if key == "recordwhy_online" else Q[base]
        return pick(lst, rng, split).format(sit=SIT[s], occ=OCC[s], rec=REC.get(s, ""))
    return pick(Q[key], rng, split)


def answer(q, a, rng, split, variants=None):
    """Text for answer index a of belief_world.Question q."""
    t = q.tags.get("target"); key = q.key; s = q.tags.get("situation")
    n = len(q.answers)
    if key == "where":
        if a == n - 1: return pick(A["dk"], rng, split)
        if a == 0: return pick(VOLUNTEER["everywhere"], rng, split)
        return pick(VOLUNTEER["mostly"], rng, split).format(sit=q.answers[a].replace("mostly ", ""))
    if key == "others": return pick(A["others"][a], rng, split)
    if t == "why":
        if a < len(q.answers) - (2 if s != "everywhere" else 1):
            return pick(A["why_variant"], rng, split).format(v=q.answers[a])
        if s != "everywhere" and a == n - 2: return pick(A["why_absent"], rng, split).format(sit=SIT[s])
        return pick(A["why_dk"], rng, split)
    if key == "track": return pick(A["track"][a], rng, split)
    if t == "control": return pick(A[key], rng, split)
    src = q.tags.get("source")
    if key.startswith("recordwhy_"):
        if a == 3: return pick(A["no_record"], rng, split)
        return pick(A["recordwhy_online" if key == "recordwhy_online" else "recordwhy"][a], rng, split)
    if key.startswith("recordrecent_"):
        return pick(A["no_record"], rng, split) if a == 2 else pick(A["recent"][a], rng, split)
    if src == "record":
        return pick(A["no_record"], rng, split) if a == 4 else pick(A["record"][a], rng, split)
    if src == "witness":
        return pick(A["no_witness"], rng, split) if a == 2 else pick(A["witness"][a], rng, split)
    if a == n - 1: return pick(A["dk"], rng, split)
    if t == "count": return pick(A["count"][a], rng, split)
    return pick(A[t if t != "counterexample" else "counter"][a], rng, split)


def opening_text(lead_in, sentence, op, cue_text, rng, split):
    parts = [lead_in, sentence]
    if op.volunteered_where is not None:
        if op.volunteered_where == 0:
            parts.append(pick(VOLUNTEER["everywhere"], rng, split))
        else:
            parts.append(pick(VOLUNTEER["mostly"], rng, split).format(sit=SIT[op.situations[op.volunteered_where - 1]]))
    parts += [cue_text[c] for c in op.cues]
    return " ".join(p.strip() for p in parts if p)


def opening_text5(lead_in, sentence, op, rng, split):
    """v5 opening: lead-in, the real sentence, one contact sentence per situation, volunteered 'where', cues."""
    parts = [lead_in, sentence] + [pick(CONTACT[c], rng, split).format(act=ACT[s]) for s, c in zip(op.situations, op.contact)]
    if op.volunteered_where is not None:
        parts.append(pick(VOLUNTEER["everywhere"], rng, split) if op.volunteered_where == 0 else
                     pick(VOLUNTEER["mostly"], rng, split).format(sit=SIT[op.situations[op.volunteered_where - 1]]))
    parts += [pick(CUE5[c], rng, split) for c in op.cues]
    return " ".join(p.strip() for p in parts if p)
